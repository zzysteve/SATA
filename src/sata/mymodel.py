import torch, os
from .mypath import RESULT_DIR
from sata.skel_pose_graph import rep_dim
from .utils.file_io import load_model_cfg

# my_gat_conv: a modified version of `torch_geometric.nn.conv.gat_conv` to enable edge masking
from sata.my_gat_conv import GATConv
from torch_geometric.nn import global_max_pool, global_mean_pool, GINConv, GINEConv, GPSConv, SAGPooling
from torch.nn import Linear, ReLU, Sequential, ModuleList, LayerNorm, BatchNorm1d, GELU
from sata.distribution import DiagonalGaussianDistribution
from torch.nn.init import xavier_uniform_, zeros_
from torch_geometric.utils import to_dense_batch

# VQ-VAE related imports
from vector_quantize_pytorch import ResidualVQ, VectorQuantize

from torch import nn

class TemporalAttentionPooling(torch.nn.Module):
    """
    Attention-weighted pooling over the temporal dimension.
    Learns the importance of each timestep, preserving more temporal information than simple max pooling.
    """
    def __init__(self, z_dim):
        super().__init__()
        # attention network: z_dim -> z_dim//4 -> 1
        self.attention = torch.nn.Sequential(
            torch.nn.Linear(z_dim, z_dim // 4),
            torch.nn.ReLU(),
            torch.nn.Linear(z_dim // 4, 1)
        )
    
    def forward(self, pool_z_x, seq_id):
        """
        Args:
            pool_z_x: [B*T, z_dim] encoder output features
            seq_id: [B*T] sequence index for each vector, in range [0, B-1]
        Returns:
            z: [B, z_dim] attention-weighted pooled representation per sequence
        """
        from torch_scatter import scatter_softmax, scatter_sum
        
        # compute attention scores
        attn_scores = self.attention(pool_z_x)  # [B*T, 1]
        
        # softmax within each sequence to get normalized attention weights
        attn_weights = scatter_softmax(attn_scores, seq_id, dim=0)  # [B*T, 1]
        
        # weighted sum: feature at each timestep * attention weight
        weighted_features = pool_z_x * attn_weights  # [B*T, z_dim]
        z = scatter_sum(weighted_features, seq_id, dim=0)  # [B, z_dim]
        
        return z

class TemporalTransformer(torch.nn.Module):
    """Temporal Transformer: LayerNorm → Self-Attention → Residual → LayerNorm → FFN → Residual"""
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1, ff_dim_multiplier=2, 
                 use_pos_encoding=True, pos_encoding_type="sinusoidal", max_seq_len=512):
        super(TemporalTransformer, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.use_pos_encoding = use_pos_encoding
        self.pos_encoding_type = pos_encoding_type
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads,
                                               dropout=dropout, batch_first=True)
        
        ff_hidden_dim = hidden_dim * ff_dim_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ff_hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        
        if self.use_pos_encoding:
            if pos_encoding_type == "learnable":
                self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)
                self.max_seq_len = max_seq_len
            elif pos_encoding_type == "sinusoidal":
                self.max_seq_len = None
            else:
                raise ValueError(f"Unknown pos_encoding_type: {pos_encoding_type}")
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.ffn:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def _get_sinusoidal_encoding(self, seq_len, d_model, device):
        """Generate sinusoidal position encoding -> [1, seq_len, d_model]"""
        position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * 
                            -(torch.log(torch.tensor(10000.0)) / d_model))
        pos_encoding = torch.zeros(seq_len, d_model, device=device)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)
    
    def forward(self, x):
        """x: [B*V, T, C] -> [B*V, T, C]"""
        BV, T, C = x.shape
        
        if self.use_pos_encoding:
            if self.pos_encoding_type == "learnable":
                if T > self.max_seq_len:
                    raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}")
                pos_enc = self.pos_embedding[:, :T, :]
            else:
                pos_enc = self._get_sinusoidal_encoding(T, C, x.device)
            x_with_pos = x + pos_enc
        else:
            x_with_pos = x
        
        x_norm = self.norm1(x_with_pos)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.dropout(attn_out)
        
        x_norm = self.norm2(x)
        ff_out = self.ffn(x_norm)
        x = x + self.dropout(ff_out)
        
        return x

class SinusoidalEncoder(nn.Module):
    def __init__(self, input_dim=6, output_dim=128):
        super().__init__()
        self.output_dim = output_dim
        self.proj = nn.Linear(input_dim, output_dim // 2)

    def forward(self, x):
        """x: [N, input_dim] -> [N, output_dim]"""
        x_proj = self.proj(x)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class NodeWiseMultiSourceFusion(nn.Module):
    """Multi-source fusion: Motion + Skeleton + Text using FiLM-style modulation"""
    def __init__(self, motion_dim, skel_dim, text_dim, hidden_dim=128):
        super().__init__()

        self.skeleton_projector = SinusoidalEncoder(input_dim=skel_dim, output_dim=hidden_dim)
        self.text_projector = nn.Linear(text_dim, hidden_dim)
        self.motion_projector = nn.Linear(motion_dim, hidden_dim)

        self.condition_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.style_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.1)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, motion_feat, skel_feat, text_feat):
        """All inputs: [N, dim] where N = B*T*V"""
        proj_skel = self.skeleton_projector(skel_feat)  # [N, hidden_dim]
        proj_text = self.text_projector(text_feat)      # [N, hidden_dim]
        proj_motion = self.motion_projector(motion_feat)  # [N, hidden_dim]

        residual = proj_motion
        cond_input = torch.cat([proj_skel, proj_text], dim=-1)  # [N, hidden_dim*2]
        condition = self.condition_fusion(cond_input)  # [N, hidden_dim]
        
        style = self.style_proj(condition)  # [N, hidden_dim*2]
        scale, shift = torch.chunk(style, 2, dim=-1)  # [N, hidden_dim], [N, hidden_dim]
        
        x = self.norm(proj_motion)
        x = x * (1 + scale) + shift
        
        gate = torch.sigmoid(self.gate_proj(condition))
        out = residual + x * gate
        
        return out

class GPSEncTemporal(torch.nn.Module):
    """GPS Encoder with interleaved Spatial-Temporal layers"""
    def __init__(self, rep_cfg, z_dim, enc_cfg):
        super(GPSEncTemporal, self).__init__()

        skel_dim = sum([rep_dim[k] for k in rep_cfg["skel"]])
        text_dim = 0 if 'tf' not in rep_cfg["skel"] else rep_dim['tf']
        skel_dim -= text_dim
        pose_dim = sum([rep_dim[k] for k in rep_cfg["pose"]])

        hidden_dim = enc_cfg.get("hidden_dim", 256)
        num_layers = enc_cfg.get("num_layers", 3)
        heads = enc_cfg.get("heads", 4)
        attn_type = enc_cfg.get("attn_type", "multihead")
        attn_kwargs = enc_cfg.get("attn_kwargs", {"dropout": 0.5})
        temporal_dropout = enc_cfg.get("temporal_dropout", 0.1)

        self.fusion_module = NodeWiseMultiSourceFusion(
            motion_dim=pose_dim, skel_dim=skel_dim, text_dim=text_dim, hidden_dim=hidden_dim
        )
        self.edge_proj = Linear(2, hidden_dim)

        self.spatial_convs = ModuleList()
        self.temporal_convs = ModuleList()
        
        for _ in range(num_layers):
            nn_module = Sequential(Linear(hidden_dim, hidden_dim), ReLU(), Linear(hidden_dim, hidden_dim))
            spatial_conv = GPSConv(hidden_dim, GINEConv(nn_module), heads=heads,
                                 attn_type=attn_type, attn_kwargs=attn_kwargs, norm="layer_norm")
            self.spatial_convs.append(spatial_conv)
            
            temporal_num_heads = enc_cfg.get("temporal_num_heads", 4)
            temporal_ff_dim_multiplier = enc_cfg.get("temporal_ff_dim_multiplier", 2)
            use_temporal_pos_encoding = enc_cfg.get("use_temporal_pos_encoding", True)
            pos_encoding_type = enc_cfg.get("pos_encoding_type", "sinusoidal")
            max_seq_len = enc_cfg.get("max_seq_len", 512)
            temporal_layer = TemporalTransformer(
                hidden_dim=hidden_dim, num_heads=temporal_num_heads, dropout=temporal_dropout,
                ff_dim_multiplier=temporal_ff_dim_multiplier, use_pos_encoding=use_temporal_pos_encoding,
                pos_encoding_type=pos_encoding_type, max_seq_len=max_seq_len
            )
            self.temporal_convs.append(temporal_layer)

        self.output_proj = Linear(hidden_dim, z_dim)
        self.rep_cfg = rep_cfg
        self._init_weights()
    
    def _init_weights(self):
        xavier_uniform_(self.edge_proj.weight)
        zeros_(self.edge_proj.bias)
        for conv in self.spatial_convs:
            for layer in conv.mlp:
                if isinstance(layer, Linear):
                    xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        zeros_(layer.bias)
        xavier_uniform_(self.output_proj.weight)
        zeros_(self.output_proj.bias)

    def forward(self, src_graph, consq_n):
        """
        Args:
            consq_n: Window size T for temporal grouping
        Returns:
            pool_z_x: [T*B, z_dim]
        """
        edge_index_bi = src_graph.edge_index_bidirection
        batch_id = src_graph.batch  # [T*B*V], range [0, T*B-1]
        
        x = self.fusion_module(
            motion_feat=src_graph.pose_x,
            skel_feat=src_graph.skel_x_no_text,
            text_feat=src_graph.text_feature
        )  # [T*B*V, hidden_dim]

        edge_attr = src_graph.edge_feature.float()  # [nE, 2]
        edge_attr_reverse = torch.stack([edge_attr[:, 1], edge_attr[:, 0]], dim=1)
        edge_attr_bi = torch.cat([edge_attr, edge_attr_reverse], dim=0)  # [2*nE, 2]
        edge_attr_bi = self.edge_proj(edge_attr_bi)  # [2*nE, hidden_dim]

        num_graphs = batch_id.max().item() + 1  # T*B
        
        # consq_n is the actual T value:
        # - Training: consq_n = 64 (fixed window), B = 32
        # - Evaluation: consq_n = 104 (full sequence), B = 1
        T = consq_n
        B = num_graphs // T
        assert num_graphs % T == 0, f"num_graphs ({num_graphs}) must be divisible by T ({T})"
        
        for spatial_conv, temporal_conv in zip(self.spatial_convs, self.temporal_convs):
            x = spatial_conv(x, edge_index_bi, batch_id, edge_attr=edge_attr_bi)  # [N_total, C]
            C = x.shape[-1]
            
            x_dense, mask = to_dense_batch(x, batch_id)  # [T*B, V_max, C]
            V_max = x_dense.shape[1]
            
            # Reshape: [T*B, V_max, C] -> [B*V_max, T, C]
            x_reshaped = x_dense.reshape(T, B, V_max, C).permute(1, 2, 0, 3).reshape(B * V_max, T, C)
            x_reshaped = temporal_conv(x_reshaped)  # [B*V_max, T, C]
            # Reshape back: [B*V_max, T, C] -> [T*B, V_max, C]
            x_dense = x_reshaped.reshape(B, V_max, T, C).permute(2, 0, 1, 3).reshape(T * B, V_max, C)
            x = x_dense[mask]  # [N_total, C]

        from torch_geometric.nn import global_max_pool
        pool_z_x = global_max_pool(x, batch_id)  # [T*B, hidden_dim]
        pool_z_x = self.output_proj(pool_z_x)  # [T*B, z_dim]
        return pool_z_x

class GPSDecTemporal(torch.nn.Module):
    """GPS Decoder with interleaved Spatial-Temporal layers"""
    def __init__(self, rep_cfg, z_dim, dec_cfg):
        super(GPSDecTemporal, self).__init__()

        skel_dim = sum([rep_dim[k] for k in rep_cfg["skel"]])
        text_dim = 0 if 'tf' not in rep_cfg["skel"] else rep_dim['tf']
        skel_dim -= text_dim
        out_dim = sum([rep_dim[k] for k in rep_cfg["out"]])

        hidden_dim = dec_cfg.get("hidden_dim", 256)
        num_layers = dec_cfg.get("num_layers", 3)
        heads = dec_cfg.get("heads", 4)
        attn_type = dec_cfg.get("attn_type", "multihead")
        attn_kwargs = dec_cfg.get("attn_kwargs", {"dropout": 0.5})
        temporal_dropout = dec_cfg.get("temporal_dropout", 0.1)

        self.fusion_module = NodeWiseMultiSourceFusion(
            motion_dim=z_dim, skel_dim=skel_dim, text_dim=text_dim, hidden_dim=hidden_dim
        )
        self.edge_proj = Linear(2, hidden_dim)

        self.spatial_deconvs = ModuleList()
        self.temporal_deconvs = ModuleList()
        
        for _ in range(num_layers):
            nn_module = Sequential(Linear(hidden_dim, hidden_dim), ReLU(), Linear(hidden_dim, hidden_dim))
            spatial_conv = GPSConv(hidden_dim, GINEConv(nn_module), heads=heads,
                                 attn_type=attn_type, attn_kwargs=attn_kwargs, norm="layer_norm")
            self.spatial_deconvs.append(spatial_conv)
            
            temporal_num_heads = dec_cfg.get("temporal_num_heads", 4)
            temporal_ff_dim_multiplier = dec_cfg.get("temporal_ff_dim_multiplier", 2)
            use_temporal_pos_encoding = dec_cfg.get("use_temporal_pos_encoding", True)
            pos_encoding_type = dec_cfg.get("pos_encoding_type", "sinusoidal")
            max_seq_len = dec_cfg.get("max_seq_len", 512)
            temporal_layer = TemporalTransformer(
                hidden_dim=hidden_dim, num_heads=temporal_num_heads, dropout=temporal_dropout,
                ff_dim_multiplier=temporal_ff_dim_multiplier, use_pos_encoding=use_temporal_pos_encoding,
                pos_encoding_type=pos_encoding_type, max_seq_len=max_seq_len
            )
            self.temporal_deconvs.append(temporal_layer)

        self.output_proj = Linear(hidden_dim, out_dim)
        self._init_weights()
    
    def _init_weights(self):
        xavier_uniform_(self.edge_proj.weight)
        zeros_(self.edge_proj.bias)
        for conv in self.spatial_deconvs:
            for layer in conv.mlp:
                if isinstance(layer, Linear):
                    xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        zeros_(layer.bias)
        xavier_uniform_(self.output_proj.weight)
        zeros_(self.output_proj.bias)

    def forward(self, src_z, tgt_graph, consq_n):
        """
        Args:
            src_z: [T*B, z_dim]
            consq_n: Window size T for temporal grouping
        Returns:
            dec_x: [N_total, out_dim]
        """
        edge_index_bi = tgt_graph.edge_index_bidirection
        batch_id = tgt_graph.batch  # [T*B*V], range [0, T*B-1]

        num_graphs = batch_id.max().item() + 1  # T*B
        
        # consq_n is the actual T value:
        # - Training: consq_n = 64 (fixed window), B = 32
        # - Evaluation: consq_n = 104 (full sequence), B = 1
        T = consq_n
        B = num_graphs // T
        assert num_graphs % T == 0, f"num_graphs ({num_graphs}) must be divisible by T ({T})"
        
        dec_x = src_z[batch_id]  # [N_total, z_dim]
        dec_x = self.fusion_module(
            motion_feat=dec_x,
            skel_feat=tgt_graph.skel_x_no_text,
            text_feat=tgt_graph.text_feature
        )  # [T*B*V, hidden_dim]

        edge_attr = tgt_graph.edge_feature.float()  # [nE, 2]
        edge_attr_reverse = torch.stack([edge_attr[:, 1], edge_attr[:, 0]], dim=1)
        edge_attr_bi = torch.cat([edge_attr, edge_attr_reverse], dim=0)  # [2*nE, 2]
        edge_attr_bi = self.edge_proj(edge_attr_bi)  # [2*nE, hidden_dim]
        
        for spatial_conv, temporal_conv in zip(self.spatial_deconvs, self.temporal_deconvs):
            dec_x = spatial_conv(dec_x, edge_index_bi, batch_id, edge_attr=edge_attr_bi)  # [N_total, C]
            C = dec_x.shape[-1]
            
            x_dense, mask = to_dense_batch(dec_x, batch_id)  # [T*B, V_max, C]
            V_max = x_dense.shape[1]
            
            # Reshape: [T*B, V_max, C] -> [B*V_max, T, C]
            x_reshaped = x_dense.reshape(T, B, V_max, C).permute(1, 2, 0, 3).reshape(B * V_max, T, C)
            x_reshaped = temporal_conv(x_reshaped)  # [B*V_max, T, C]
            # Reshape back: [B*V_max, T, C] -> [T*B, V_max, C]
            x_dense = x_reshaped.reshape(B, V_max, T, C).permute(2, 0, 1, 3).reshape(T * B, V_max, C)
            dec_x = x_dense[mask]  # [N_total, C]

        dec_x = self.output_proj(dec_x)  # [N_total, out_dim]
        return dec_x


class GATEnc(torch.nn.Module):
    def __init__(self, rep_cfg, z_dim, enc_cfg):
        super(GATEnc, self).__init__()

        skel_dim = sum([rep_dim[k] for k in rep_cfg["skel"]])
        text_dim = 0 if 'tf' not in rep_cfg["skel"] else rep_dim['tf']
        skel_dim -= text_dim  # exclude text dim from skel_dim
        pose_dim = sum([rep_dim[k] for k in rep_cfg["pose"]])

        hid_lyrs = enc_cfg["hid_lyrs"]
        heads_num = enc_cfg["heads_num"]

        print("[Debug] NodeWiseMultiSourceFusion params:", " skel_dim={}, text_dim={}, pose_dim={}, hidden_dim={}".format(
            skel_dim, text_dim, pose_dim, hid_lyrs[0]
        ))

        self.fusion_module = NodeWiseMultiSourceFusion(
            motion_dim=pose_dim,
            skel_dim=skel_dim,
            text_dim=text_dim,
            hidden_dim=hid_lyrs[0]
        )

        e_Fs = hid_lyrs + [z_dim]
        self.convs = []
        for i, (fi_prev, fi) in enumerate(zip(e_Fs[:-1], e_Fs[1:])):
            if i != 0:
                fi_prev *= heads_num
            if i != len(e_Fs) - 2:
                heads = heads_num
            else:
                heads = 1
            self.convs.append(
                GATConv(fi_prev, fi, heads=heads, add_self_loops=True, fill_value=0)
            )
        self.convs = torch.nn.ModuleList(self.convs)

        self.rep_cfg = rep_cfg

    def forward(self, src_graph):
        edge_index_bi = src_graph.edge_index_bidirection
        edge_mask_bi = src_graph.edge_mask_bidirection
        batch_id = src_graph.batch

        x = self.fusion_module(
            motion_feat = src_graph.pose_x,
            skel_feat = src_graph.skel_x_no_text,
            text_feat = src_graph.text_feature
        )

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index_bi, edge_mask_bi)

            if (i + 1) != len(self.convs):
                x = torch.nn.ReLU()(x)

        V_mask = src_graph.mask
        if V_mask.sum() > 0:
            pool_z_x = global_max_pool(x[~V_mask], batch_id[~V_mask])
        else:
            pool_z_x = global_max_pool(x, batch_id)

        return pool_z_x


class GATEncEvaluator(torch.nn.Module):
    def __init__(self, input_dim, hidden_lyrs, output_dim, heads_num=16, ):
        super(GATEncEvaluator, self).__init__()

        e_Fs = [input_dim] + hidden_lyrs + [output_dim]
        self.convs = []
        for i, (fi_prev, fi) in enumerate(zip(e_Fs[:-1], e_Fs[1:])):
            if i != 0:
                fi_prev *= heads_num
            if i != len(e_Fs) - 2:
                heads = heads_num
            else:
                heads = 1
            self.convs.append(
                GATConv(fi_prev, fi, heads=heads, add_self_loops=True, fill_value=0)
            )
        self.convs = torch.nn.ModuleList(self.convs)


    def forward(self, src_graph):
        edge_index_bi = src_graph.edge_index_bidirection
        batch_id = src_graph.batch

        x = src_graph.x

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index_bi)

            if (i + 1) != len(self.convs):
                x = torch.nn.ReLU()(x)
        pool_z_x = global_max_pool(x, batch_id)
        assert hasattr(src_graph, 'seq_id') and src_graph.seq_id is not None
        seq_id = src_graph.seq_id.squeeze(-1)  # [total_frames] or [sumJ]
        pool_z_x_seq = global_max_pool(pool_z_x, seq_id)  # [num_sequences, output_dim]

        return pool_z_x_seq



class JointPosEncOnlyModel(torch.nn.Module):
    """
    Encoder-only model for downstream tasks like text-motion alignment.
    Only includes encoder without decoder and Gaussian sampling.
    """
    def __init__(self, input_dim, hidden_lyrs, output_dim, device):
        super(JointPosEncOnlyModel, self).__init__()

        # Dynamically select encoder type (default to GATEnc for backward compatibility)
        self.encoder = GATEncEvaluator(input_dim, hidden_lyrs, output_dim)

        print(self)

    def forward(self, src_graph):
        """
        Forward pass for encoder-only model.
        
        Args:
            src_graph: input source graph
            
        Returns:
            z: [B, z_dim] encoded latent representation
        """
        z = self.encoder(src_graph)
        return z

    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, prefix="", freeze=False):
        load_model_name = (
            "last_model.pt" if epoch is None else "model_{}.pt".format(epoch)
        )
        load_path = os.path.join(RESULT_DIR, dir, load_model_name)

        saved = torch.load(load_path, map_location=self.device)
        model_dict = self.state_dict()

        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False
        print("load model from : ", load_path, " DONE")
        print("prefix : ", prefix, ", freeze:", freeze, "\n")

class GPSEnc(torch.nn.Module):
    """GPS-based Encoder with NodeWiseMultiSourceFusion and fixed hidden dimensions"""
    def __init__(self, rep_cfg, z_dim, enc_cfg):
        super(GPSEnc, self).__init__()

        skel_dim = sum([rep_dim[k] for k in rep_cfg["skel"]])
        text_dim = 0 if 'tf' not in rep_cfg["skel"] else rep_dim['tf']
        skel_dim -= text_dim  # exclude text dim from skel_dim
        pose_dim = sum([rep_dim[k] for k in rep_cfg["pose"]])

        hidden_dim = enc_cfg.get("hidden_dim", 256)
        num_layers = enc_cfg.get("num_layers", 3)
        heads = enc_cfg.get("heads", 4)
        attn_type = enc_cfg.get("attn_type", "multihead")
        attn_kwargs = enc_cfg.get("attn_kwargs", {"dropout": 0.5})

        print("[Debug] GPSEnc NodeWiseMultiSourceFusion params:", " skel_dim={}, text_dim={}, pose_dim={}, hidden_dim={}".format(
            skel_dim, text_dim, pose_dim, hidden_dim
        ))

        # Multi-source fusion module
        self.fusion_module = NodeWiseMultiSourceFusion(
            motion_dim=pose_dim,
            skel_dim=skel_dim,
            text_dim=text_dim,
            hidden_dim=hidden_dim
        )

        # Edge feature projection to hidden dimension
        self.edge_proj = Linear(2, hidden_dim)

        # GPS Convolution layers (all with same hidden_dim)
        # GPSConv has internal residual connections and normalization (norm1, norm2, norm3)
        self.convs = ModuleList()
        
        for _ in range(num_layers):
            nn = Sequential(
                Linear(hidden_dim, hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim),
            )
            conv = GPSConv(
                hidden_dim, 
                GINEConv(nn), 
                heads=heads,
                attn_type=attn_type, 
                attn_kwargs=attn_kwargs,
                norm="layer_norm"  # Use LayerNorm
            )
            self.convs.append(conv)

        # Output projection to z_dim
        self.output_proj = Linear(hidden_dim, z_dim)

        self.rep_cfg = rep_cfg
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize linear layers with Xavier uniform"""
        xavier_uniform_(self.edge_proj.weight)
        zeros_(self.edge_proj.bias)
        
        for conv in self.convs:
            # Initialize GIN MLP layers
            for layer in conv.mlp:
                if isinstance(layer, Linear):
                    xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        zeros_(layer.bias)
        
        xavier_uniform_(self.output_proj.weight)
        zeros_(self.output_proj.bias)

    def forward(self, src_graph):
        edge_index_bi = src_graph.edge_index_bidirection
        batch_id = src_graph.batch

        # Multi-source fusion: motion + skeleton + text
        x = self.fusion_module(
            motion_feat=src_graph.pose_x,
            skel_feat=src_graph.skel_x_no_text,
            text_feat=src_graph.text_feature
        )

        # Process edge features: [nE, 2] -> [nE, hidden_dim]
        edge_attr = src_graph.edge_feature.float()  # [nE, 2]: [depth, reverse_depth]
        # Create reversed edge features for bidirectional edges
        # For reverse edge (child->parent), swap depth and reverse_depth
        edge_attr_reverse = torch.stack([edge_attr[:, 1], edge_attr[:, 0]], dim=1)
        edge_attr_bi = torch.cat([edge_attr, edge_attr_reverse], dim=0)  # [2*nE, 2]
        edge_attr_bi = self.edge_proj(edge_attr_bi)  # [2*nE, hidden_dim]

        # GPS layers (GPSConv already has internal residual connections and layer norm)
        for conv in self.convs:
            x = conv(x, edge_index_bi, batch_id, edge_attr=edge_attr_bi)

        # Global pooling
        pool_z_x = global_max_pool(x, batch_id)

        # Project to z_dim
        pool_z_x = self.output_proj(pool_z_x)

        return pool_z_x



class SAMEStylePosEncOnlyModelTemporal(torch.nn.Module):
    """
    SAME-style encoder-only model for downstream tasks using contrastive learning.
    Similar to JointPosEncOnlyModel but uses rep_cfg and encoder configuration 
    for multi-source fusion (motion + skeleton + text).
    """
    def __init__(self, model_cfg, rep_cfg, device="cuda"):
        super(SAMEStylePosEncOnlyModelTemporal, self).__init__()

        z_dim = model_cfg["z_dim"]
        enc_cfg = model_cfg["Encoder"]

        # Dynamically select encoder type (default to GATEnc for backward compatibility)
        enc_type = enc_cfg.get("type", "GATEnc")
        if enc_type == "GPSEnc":
            self.encoder = GPSEnc(rep_cfg, z_dim, enc_cfg)
        elif enc_type == "GATEnc":
            self.encoder = GATEnc(rep_cfg, z_dim, enc_cfg)
        else:
            raise ValueError(f"Unknown encoder type: {enc_type}")

        self.rep_cfg = rep_cfg
        self.z_dim = z_dim
        
        # use temporal attention pooling instead of simple max pooling
        self.temporal_pooling = TemporalAttentionPooling(z_dim)

        if "load" in model_cfg:
            for load_i in model_cfg["load"]:
                self.load_params(
                    load_i["dir"], load_i["epoch"], load_i["prefix"], load_i["freeze"]
                )

        print(self)

    def forward(self, src_graph):
        """
        Forward pass for encoder-only model.
        
        Args:
            src_graph: input source graph
            
        Returns:
            z: [num_sequences, z_dim] encoded latent representation after seq_id pooling
        """
        # Explanation:
        # 1. pool_z_x.shape = [B * T, z_dim = 512], T varies per sample in the batch
        # 2. seq_id.shape = [B * T], identifies which sequence each vector belongs to
        # 3. after attention pooling, z.shape = [B, z_dim], B is the number of sequences
        
        pool_z_x = self.encoder(src_graph)  # [B * T, z_dim = 512]
        
        # attention pooling over the temporal dimension
        if hasattr(src_graph, 'seq_id') and src_graph.seq_id is not None:
            seq_id = src_graph.seq_id.squeeze(-1)  # [B * T]
            z = self.temporal_pooling(pool_z_x, seq_id)  # [B, z_dim]
        else:
            raise ValueError('seq_id is required for temporal dimension pooling')
        
        return z
        
    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, prefix="", freeze=False):
        load_model_name = (
            "last_model.pt" if epoch is None else "model_{}.pt".format(epoch)
        )
        load_path = os.path.join(RESULT_DIR, dir, load_model_name)

        saved = torch.load(load_path, map_location=self.device)
        model_dict = self.state_dict()

        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False
        print("load model from : ", load_path, " DONE")
        print("prefix : ", prefix, ", freeze:", freeze, "\n")

class SAMEStylePosEncOnlyModel(torch.nn.Module):
    """
    SAME-style encoder-only model for downstream tasks using contrastive learning.
    Similar to JointPosEncOnlyModel but uses rep_cfg and encoder configuration 
    for multi-source fusion (motion + skeleton + text).
    """
    def __init__(self, model_cfg, rep_cfg, device="cuda"):
        super(SAMEStylePosEncOnlyModel, self).__init__()

        z_dim = model_cfg["z_dim"]
        enc_cfg = model_cfg["Encoder"]

        # Dynamically select encoder type (default to GATEnc for backward compatibility)
        enc_type = enc_cfg.get("type", "GATEnc")
        if enc_type == "GPSEncTemporal":
            self.encoder = GPSEncTemporal(rep_cfg, z_dim, enc_cfg)
        elif enc_type == "GATEnc":
            self.encoder = GATEnc(rep_cfg, z_dim, enc_cfg)
        else:
            raise ValueError(f"Unknown encoder type: {enc_type}")

        self.rep_cfg = rep_cfg
        self.z_dim = z_dim

        if "load" in model_cfg:
            for load_i in model_cfg["load"]:
                self.load_params(
                    load_i["dir"], load_i["epoch"], load_i["prefix"], load_i["freeze"]
                )

        print(self)

    def forward(self, src_graph):
        """
        Forward pass for encoder-only model.
        
        Args:
            src_graph: input source graph
            
        Returns:
            z: [num_sequences, z_dim] encoded latent representation after seq_id pooling
        """

        # Explanation:
        # 1. pool_z_x.shape = [B * T, z_dim = 512], T varies per sample in the batch
        # 2. len(seq_id) = B * T, identifies which sequence each vector belongs to
        # 3. after pooling, z.shape = [B, z_dim], B is the number of sequences
        # 4. for seq_id, typical B = 8, seq_id in [0,7]; T = self.max_motion_length (padding not implemented here)

        pool_z_x = self.encoder(src_graph)  # [B * T, z_dim = 512]
        
        # Apply seq_id pooling if available
        if hasattr(src_graph, 'seq_id') and src_graph.seq_id is not None:
            seq_id = src_graph.seq_id.squeeze(-1)  # [total_frames] or [B]
            z = global_max_pool(pool_z_x, seq_id)  # [num_sequences, z_dim]
        else:
            z = pool_z_x
        
        # print(f'pool_z_x.shape: {pool_z_x.shape}') # pool_z_x.shape: torch.Size([1052, 512])
        # print(f'len(src_graph.seq_id): {len(src_graph.seq_id)}') # len(src_graph.seq_id): 1052
        # print(f'max(src_graph.seq_id): {max(src_graph.seq_id)}') # max(src_graph.seq_id): 7
        # print(f'min(src_graph.seq_id): {min(src_graph.seq_id)}') # min(src_graph.seq_id): 0
        # print(f'z.shape: {z.shape}') # z.shape: torch.Size([8, 512])
        return z

    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, prefix="", freeze=False):
        load_model_name = (
            "last_model.pt" if epoch is None else "model_{}.pt".format(epoch)
        )
        load_path = os.path.join(RESULT_DIR, dir, load_model_name)

        saved = torch.load(load_path, map_location=self.device)
        model_dict = self.state_dict()

        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False
        print("load model from : ", load_path, " DONE")
        print("prefix : ", prefix, ", freeze:", freeze, "\n")

class Model(torch.nn.Module):
    def __init__(self, model_cfg, rep_cfg):
        super(Model, self).__init__()
        z_dim = model_cfg["z_dim"]
        enc_cfg = model_cfg["Encoder"]

        # Dynamically select encoder type (default to GATEnc for backward compatibility)
        enc_type = enc_cfg.get("type", "GATEnc")
        if enc_type == "GPSEncTemporal":
            self.encoder = GPSEncTemporal(rep_cfg, z_dim, enc_cfg)
        else:
            raise ValueError(f"Unknown encoder type: {enc_type}")
        
        self.encoder = torch.nn.ModuleList(
            [self.encoder]
        )  # Legacy, preserved to run pretrained models;
        # projecting to Gaussian parameters
        self.to_gauss_params = torch.nn.Linear(z_dim, z_dim*2)

        dec_cfg = model_cfg["Decoder"]
        
        # Dynamically select decoder type (default to GATDec for backward compatibility)
        dec_type = dec_cfg.get("type", "GATDec")
        if dec_type == "GPSDecTemporal":
            self.decoder = GPSDecTemporal(rep_cfg, z_dim, dec_cfg)
        else:
            raise ValueError(f"Unknown decoder type: {dec_type}")
        
        self.decoder = torch.nn.ModuleList(
            [self.decoder]
        )  # Legacy, preserved to run pretrained models;

        self.rep_cfg = rep_cfg
        self.z_dim = z_dim

        if "load" in model_cfg:
            for load_i in model_cfg["load"]:
                self.load_params(
                    load_i["dir"], load_i["epoch"], load_i["prefix"], load_i["freeze"]
                )

        print(self)

        self.sample_posterior = model_cfg.get("sample_posterior", True)

    def forward(self, src_graph, tgt_graph, consq_n):
        """
        Forward pass for VAE model.
        
        Args:
            src_graph: Source graph batch
            tgt_graph: Target graph batch
            consq_n: Window size for temporal grouping (required)
        """
        h = self.encode(src_graph, consq_n)
        if self.sample_posterior:
            z = h.sample()
        else:
            z = h.mode()
        z = z.squeeze(1)  # [T*B, z_dim]
        hatD = self.decode(z, tgt_graph, consq_n)
        return z, hatD

    def encode(self, src_graph, consq_n):
        """
        Encode source graph to a Gaussian distribution (mean and logvar)
        
        Args:
            src_graph: input source graph
            consq_n: Window size for temporal grouping (required)
        
        Returns:
            DiagonalGaussianDistribution object
        """
        h = self.encoder[0](src_graph, consq_n)
        h = self.to_gauss_params(h).unsqueeze(1)  # [T*B, 1, z_dim*2]
        h = DiagonalGaussianDistribution(h)
        return h

    def decode(self, z, tgt_graph, consq_n):
        """
        Decode latent codes to output.
        
        Args:
            z: [T*B, z_dim] - latent codes
            tgt_graph: Target graph batch
            consq_n: Window size for temporal grouping (required)
        """
        hatD = self.decoder[0](z, tgt_graph, consq_n)
        return hatD

    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, prefix="", freeze=False):
        load_model_name = (
            "last_model.pt" if epoch is None else "model_{}.pt".format(epoch)
        )
        load_path = os.path.join(RESULT_DIR, dir, load_model_name)

        saved = torch.load(load_path, map_location=self.device)
        model_dict = self.state_dict()

        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        # for key in model_dict.keys():
        #     if key not in dict(model.named_parameters()).keys():
        #         print(key)
        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False
        print("load model from : ", load_path, " DONE")
        print("prefix : ", prefix, ", freeze:", freeze, "\n")


def make_load_model(model_epoch, device="cuda"):
    """
    Load a trained model (VAE or VQ-VAE) from checkpoint.
    Automatically detects model type from config.
    
    :param model_epoch: model path in format "exp_name/model_N" or "exp_name/last_model"
    :param device: device to load model on
    :return: (model, config)
    """
    if (len(model_epoch.split("/")) == 2) and (model_epoch.split("/")[-1].isdigit()):
        load_epoch = model_epoch.split("/")[-1]
        load_model = model_epoch[: model_epoch.find(load_epoch) - 1]
        load_epoch = int(load_epoch)
    else:
        load_epoch = None
        load_model = model_epoch
        print(model_epoch)
    
    print(load_epoch)
    print(load_model)

    config = load_model_cfg(load_model)
    
    # Auto-detect model type: check if VQ config exists
    is_vq_model = "VQ" in config["model"]
    
    if is_vq_model:
        from sata.mymodel import VQ_Model
        print(f"Loading VQ Model ({config['model']['VQ'].get('type', 'standard').upper()})")
        model = VQ_Model(config["model"], config["representation"]).to(device)
    else:
        print("Loading VAE Model")
        model = Model(config["model"], config["representation"]).to(device)
    
    model.load_params(load_model, load_epoch)

    return model, config


######################## model fwd result post-processing functions ########################
from sata.utils import tensor_utils
from fairmotion.utils import constants


# decompose hatD into each element (e.g: r,q,c)
def parse_hatD(hatD, root_ids, out_rep_cfg, ms_dict):
    out = {}
    k_start = 0
    for k in out_rep_cfg:
        k_dim = rep_dim[k]
        val = hatD[:, k_start : k_start + k_dim]
        if k + "_s" in ms_dict:
            device = val.device
            out[k + "_n"] = val
            out[k] = val * ms_dict[k + "_s"].to(device=device) + ms_dict[k + "_m"].to(
                device=device
            )
        else:
            out[k] = val

        if k == "r":
            out[k + "_n"] = out[k + "_n"][root_ids]
            out[k] = out[k][root_ids]
        k_start += k_dim  # increment element start index
    return out


# helper functions: reshape [nC*nB, ...] -> [nC, nB, ...]
def reshape_consq(v, consq_n):
    new_shape = tuple([consq_n, -1] + list(v.shape[1:]))
    return v.reshape(*new_shape)


def reshape_dict_consq(result_dict, consq_n):
    for k, v in result_dict.items():
        result_dict[k] = reshape_consq(v, consq_n)
    return result_dict


# forward-kinematics (batch by depth)
def FK(lo, qR, r, root_ids, skel_depth, skel_edge_index):

    # lo    [sumJ, 3]
    # qR    [sumJ, 3, 3]
    # r     [B, 4]
    # root_ids          [B]
    # skel_depth        [sumJ]
    # skel_edge_index   [2, sumJ]

    joint_T = tensor_utils.Tensor(constants.eye_T())[None, ...].repeat(
        lo.shape[0], 1, 1
    )
    joint_T[..., :3, :3] = qR
    joint_T[..., :3, 3] = lo
    joint_T[root_ids, 1, 3] = r[..., 3].flatten()  # height?
    joint_T[..., 3, 3] = 1

    for i in range(skel_depth.max() + 1):
        depth_i_idx = torch.where(skel_depth == i)[0]
        depth_i_edge = skel_edge_index[:, depth_i_idx]
        depth_i_parent, depth_i_child = depth_i_edge
        joint_T[depth_i_child] = (
            joint_T[depth_i_parent].clone() @ joint_T[depth_i_child].clone()
        )

    return joint_T


# accumulate delta root(r=(dtheta, dx, dz, h)) temporally to get a full global root trajectory (except height)
# Using additive accumulation instead of matrix multiplication for better gradient flow in long sequences
def accum_root(r, consq_n, apply_height=False, grad_truncate_k=0):
    """
    Accumulate incremental root transforms using additive mode to avoid gradient issues in long sequences.
    
    Mathematically equivalent to the matrix-multiplication implementation, but uses cumulative addition
    for better gradient computation. Expanding T_prev @ T_local:
        - Rotation update: angle_new = angle_prev + dtheta (angles add directly)
        - Position update: P_new = P_prev + R_prev @ P_local (rotate local displacement then accumulate)
    
    Args:
        r: [T, B, 4], where 4 = [dtheta, dx, dz, h]
           dtheta: incremental rotation angle around Y axis (radians)
           dx: incremental displacement in X direction (local coordinate frame)
           dz: incremental displacement in Z direction (local coordinate frame)
           h: root joint height (absolute value)
        consq_n: number of consecutive frames T (unused, kept for interface compatibility)
        apply_height: whether to apply height to the transform matrix
        grad_truncate_k: gradient truncation window. If > 0, only the last K frames retain full
                        gradients; earlier accumulated results are detached to prevent deep gradient
                        accumulation instability. 0 means no truncation (default).
    
    Returns:
        rT_accum: [T, B, 4, 4] accumulated transform matrices
    """
    device = r.device
    dtype = r.dtype
    T = r.shape[0]
    
    dtheta = r[..., 0]  # [T, B]
    dx = r[..., 1]      # [T, B]
    dz = r[..., 2]      # [T, B]
    h = r[..., 3]       # [T, B]
    
    # 1. accumulate angles along the time dimension (dim=0)
    total_angle = torch.cumsum(dtheta, dim=0)  # [T, B]
    
    # 2. rotate local displacements into the global coordinate frame
    # use the accumulated angle *before* the current frame when rotating local displacements
    # prev_angle[i] = sum(dtheta[0:i]), i.e. excludes dtheta[i]
    prev_angle = total_angle - dtheta  # [T, B]
    cos_prev = torch.cos(prev_angle)
    sin_prev = torch.sin(prev_angle)
    
    # from the transform matrix definition:
    # global_x = local_x * cos(theta) + local_z * sin(theta)
    # global_z = -local_x * sin(theta) + local_z * cos(theta)
    global_dx = dx * cos_prev + dz * sin_prev
    global_dz = -dx * sin_prev + dz * cos_prev
    
    # 3. accumulate positions along the time dimension (dim=0)
    global_x = torch.cumsum(global_dx, dim=0)  # [T, B]
    global_z = torch.cumsum(global_dz, dim=0)  # [T, B]
    
    # 4. gradient truncation: only the last K frames retain full gradients,
    #    preventing deep gradient accumulation from cumsum causing instability
    if grad_truncate_k > 0 and T > grad_truncate_k:
        K = grad_truncate_k
        # detach early frames
        total_angle = torch.cat([total_angle[:-K].detach(), total_angle[-K:]], dim=0)
        global_x = torch.cat([global_x[:-K].detach(), global_x[-K:]], dim=0)
        global_z = torch.cat([global_z[:-K].detach(), global_z[-K:]], dim=0)
    
    # 5. build the accumulated transform matrix
    cos_total = torch.cos(total_angle)
    sin_total = torch.sin(total_angle)
    
    # create transform matrix [T, B, 4, 4]
    rT_accum = torch.zeros(*r.shape[:-1], 4, 4, device=device, dtype=dtype)
    
    # fill rotation part
    rT_accum[..., 0, 0] = cos_total
    rT_accum[..., 0, 2] = sin_total
    rT_accum[..., 2, 0] = -sin_total
    rT_accum[..., 2, 2] = cos_total
    rT_accum[..., 1, 1] = 1.0
    
    # fill translation part
    rT_accum[..., 0, 3] = global_x
    rT_accum[..., 2, 3] = global_z
    
    # fill homogeneous coordinate
    rT_accum[..., 3, 3] = 1.0
    
    if apply_height:
        rT_accum[..., 1, 3] = h
    
    return rT_accum


def compute_pa_pv_ra(r, p, consq_n, batch, grad_truncate_k=0):
    rT_accum = accum_root(
        r, consq_n, apply_height=False, grad_truncate_k=grad_truncate_k
    )  # [T, B, 4, 4] # do not apply height here; height is already reflected in positions('p')
    rT_accum_sel_reshaped = rT_accum.reshape(-1, 4, 4)[batch].reshape(
        consq_n, -1, 4, 4
    )  # [T, sumJ, 4, 4]
    Ta = rT_accum_sel_reshaped @ tensor_utils.tensor_p2T(p)  # [T, sumJ, 4, 4]
    pa = Ta[..., :3, 3]  # [consq_n, sumJ, 3]
    pv = pa[1:] - pa[:-1]
    ra = torch.stack(
        (
            rT_accum[..., 0, 0],
            rT_accum[..., 0, 2],
            rT_accum[..., 0, 3],
            rT_accum[..., 2, 3],
        ),
        dim=-1,
    )

    return pa, pv, ra


def out_post_fwd(out, tgt_batch, ms_dict, out_rep_cfg, consq_n):
    '''
    Post-process model forward output to get final output and ground truth for metric computation.

    :param out: model forward output, contains 'hatD' (predicted features) and 'z' (latent code)
    :param tgt_batch: target graph batch
    :param ms_dict: mean and std for normalization
    :param out_rep_cfg: output representation configuration
    :param consq_n: number of consecutive frames
    
    :return: out (predicted features), gt (ground truth features)
    '''
    ###### OUT ######
    # decompose hatD -> q,r,c
    tgt_root_ids = tgt_batch.ptr[:-1]
    out.update(parse_hatD(out["hatD"], tgt_root_ids, out_rep_cfg, ms_dict))
    # q (6d representation) -> qR (rotation matrix)
    out["qR"] = tensor_utils.tensor_q2qR(out["q"])
    # FK
    out["fk_T"] = FK(
        tgt_batch.lo,
        out["qR"],
        out["r"],
        tgt_root_ids,
        tgt_batch.skel_depth,
        tgt_batch.edge_index,
    )
    # reshape [nC*nB, ...] -> [nC, nB, ...]
    # Save z and z_tgt before reshape (they are [B, z_dim], not [T*B, z_dim])
    z = out.pop("z", None)
    z_tgt = out.pop("z_tgt", None)
    
    reshape_dict_consq(out, consq_n)
    
    # Restore z and z_tgt (no reshape needed)
    if z is not None:
        out["z"] = z
    if z_tgt is not None:
        out["z_tgt"] = z_tgt
    
    out["p"] = out["fk_T"][..., :3, 3]
    # accumulate temporally, compute velocity
    out["pa"], out["pv"], out["ra"] = compute_pa_pv_ra(
        out["r"], out["p"], consq_n, tgt_batch.batch
    )

    ###### GROUND_TRUTH ######
    gt = {"r": tgt_batch.r_nopad, "p": tgt_batch.p, "c": tgt_batch.c}
    gt["qR"] = tensor_utils.tensor_q2qR(tgt_batch.q)
    r_m = ms_dict["r_m"].to(device=gt["r"].device)
    r_s = ms_dict["r_s"].to(device=gt["r"].device)
    gt["r_n"] = (gt["r"] - r_m) / r_s
    gt = reshape_dict_consq(gt, consq_n)
    gt["pa"], gt["pv"], gt["ra"] = compute_pa_pv_ra(
        gt["r"], gt["p"], consq_n, tgt_batch.batch
    )
    gt["batch"] = tgt_batch.batch
    # qb_single_frame
    qbi = tgt_batch.qb
    if "mask" in tgt_batch:
        qbi = qbi & (~tgt_batch.mask)
    if consq_n > 1:
        repeat_n = out["q"].shape[0]
        gt["qbi"] = qbi.reshape(repeat_n, -1)[0]

    return out, gt


class VQ_Model(torch.nn.Module):
    """RVQ-VAE using GPSEncTemporal + GPSDecTemporal + ResidualVQ from vector-quantize-pytorch"""
    
    def __init__(self, model_cfg, rep_cfg):
        super().__init__()
        
        z_dim = model_cfg["z_dim"]
        enc_cfg = model_cfg["Encoder"]
        dec_cfg = model_cfg["Decoder"]
        
        enc_type = enc_cfg.get("type", "GPSEncTemporal")
        if enc_type != "GPSEncTemporal":
            raise ValueError(f"VQ_Model_v2 only supports GPSEncTemporal, got: {enc_type}")
        self.encoder = GPSEncTemporal(rep_cfg, z_dim, enc_cfg)
        
        dec_type = dec_cfg.get("type", "GPSDecTemporal")
        if dec_type != "GPSDecTemporal":
            raise ValueError(f"VQ_Model_v2 only supports GPSDecTemporal, got: {dec_type}")
        self.decoder = GPSDecTemporal(rep_cfg, z_dim, dec_cfg)
        
        vq_cfg = model_cfg["VQ"]
        vq_type = vq_cfg.get("type", "RVQ").upper()
        if vq_type != "RVQ":
            raise ValueError(f"VQ_Model_v2 only supports RVQ, got: {vq_type}")
        
        nb_code = vq_cfg["nb_code"]
        mu = vq_cfg.get("mu", 0.99)
        num_quantizers = vq_cfg.get("num_quantizers", 4)
        use_cosine_sim = vq_cfg.get("use_cosine_sim", False)
        kmeans_init = vq_cfg.get("kmeans_init", True)
        threshold_ema_dead_code = vq_cfg.get("threshold_ema_dead_code", 2)
        codebook_dim = vq_cfg.get("codebook_dim", None)
        
        self.quantizer = ResidualVQ(
            dim=z_dim, codebook_size=nb_code, num_quantizers=num_quantizers,
            decay=mu, kmeans_init=kmeans_init, threshold_ema_dead_code=threshold_ema_dead_code,
            use_cosine_sim=use_cosine_sim, codebook_dim=codebook_dim, commitment_weight=1.0,
        )
        
        print(f"[VQ_Model_v2] Initialized:")
        print(f"  - Encoder/Decoder: GPSEncTemporal/GPSDecTemporal")
        print(f"  - RVQ num_quantizers: {num_quantizers}, codebook_size: {nb_code}, dim: {z_dim}")
        print(f"  - decay: {mu}, use_cosine_sim: {use_cosine_sim}, kmeans_init: {kmeans_init}")

    def forward(self, src_graph, tgt_graph, consq_n):
        """Full forward: encode -> quantize -> decode
        Returns: z_q [T*B, z_dim], hatD, commit_loss (scalar), perplexity (scalar)
        """
        z_q, commit_loss, perplexity = self.encode(src_graph, consq_n)
        hatD = self.decode(z_q, tgt_graph, consq_n)
        return z_q, hatD, commit_loss, perplexity
        
    def encode(self, src_graph, consq_n):
        """Encode + quantize
        Returns: z_q [T*B, z_dim], commit_loss (scalar), perplexity (scalar)
        
        Args:
            consq_n: Actual T value (sequence length)
                - Training: consq_n = 64 (fixed window), B = 32
                - Evaluation: consq_n = 104 (full sequence), B = 1
        """
        h = self.encoder(src_graph, consq_n)  # [T*B, z_dim]
        T_B, z_dim = h.shape
        
        # consq_n is the actual T value passed from caller
        T = consq_n
        B = T_B // T
        assert T_B % T == 0, f"T*B ({T_B}) must be divisible by T ({T})"

        # print(f"T: {T}, B: {B}, T_B: {T_B}, z_dim: {z_dim}")
        
        h_3d = h.reshape(T, B, z_dim).permute(1, 0, 2)  # [T*B, z_dim] -> [B, T, z_dim]
        quantized, indices, commit_losses = self.quantizer(h_3d)  # quantized: [B, T, z_dim], indices: [B, T, num_q]
        z_q = quantized.permute(1, 0, 2).reshape(T_B, z_dim)  # [B, T, z_dim] -> [T*B, z_dim]
        
        if isinstance(commit_losses, torch.Tensor):
            commit_loss = commit_losses.mean()
        else:
            commit_loss = torch.tensor(commit_losses, device=h.device)
        
        indices_2d = indices.permute(1, 0, 2).reshape(T_B, -1)  # [B, T, num_q] -> [T*B, num_q]
        perplexity = self._compute_perplexity(indices_2d)
        
        return z_q, commit_loss, perplexity
    
    def decode(self, z, tgt_graph, consq_n):
        """Decode: z [T*B, z_dim] -> reconstructed output"""
        return self.decoder(z, tgt_graph, consq_n)
    
    def decode_from_codes(self, code_idx, tgt_graph, consq_n):
        """Reconstruct z_q from discrete indices and decode (used to recover from saved codes).
        
        Args:
            code_idx: [T, Q] - discrete indices, dtype=torch.long
            tgt_graph: target graph batch
            consq_n: sequence length T
            
        Returns:
            hatD: decoded output
            z_q: [T, z_dim] - reconstructed quantized vector (for debugging)
        
        Note: this method assumes batch_size=1
        """
        T, Q = code_idx.shape
        assert T == consq_n, f"code_idx length {T} != consq_n {consq_n}"
        
        # look up embeddings from each codebook layer
        all_codes_list = []
        for layer_idx, vq_layer in enumerate(self.quantizer.layers):
            # extract indices for layer layer_idx: [T]
            layer_indices = code_idx[:, layer_idx]  # [T]
            
            # fetch embeddings from codebook: [codebook_size, codebook_dim] -> [T, codebook_dim]
            layer_codes = vq_layer.codebook[layer_indices]  # [T, codebook_dim]
            all_codes_list.append(layer_codes)
        
        # Stack: [Q, T, D] -> [T, Q, D]
        all_codes = torch.stack(all_codes_list, dim=1)  # [T, Q, D]
        
        # RVQ accumulation: z_q = sum over Q dimension
        z_q = all_codes.sum(dim=1)  # [T, Q, D] -> [T, D]
        
        # Reshape for decoder: [T, D] -> [T*1, D] (batch_size=1)
        z_q_batched = z_q.view(T, -1)  # [T, z_dim]
        
        # Decode
        hatD = self.decoder(z_q_batched, tgt_graph, consq_n)
        
        return hatD, z_q
    
    def encode_with_codes(self, src_graph, consq_n):
        """Encode + quantize, returning indices and per-layer codes (used for preprocessing).
        
        Returns:
            code_idx: [T, Q] - discrete indices, dtype=torch.long
            all_codes: [T, Q, D] - quantized embeddings per layer (before accumulation)
            z_q: [T, z_dim] - final accumulated quantized result
            
        Args:
            consq_n: Actual T value (sequence length)
            src_graph: source graph batch
        
        Note: this method assumes batch_size=1 (used for preprocessing a single sequence)
        """
        h = self.encoder(src_graph, consq_n)  # [T*1, z_dim] = [T, z_dim]
        T_B, z_dim = h.shape
        
        # For preprocessing, we expect batch_size=1
        T = consq_n
        B = T_B // T
        assert B == 1, f"encode_with_codes expects batch_size=1, got B={B}"
        assert T_B % T == 0, f"T*B ({T_B}) must be divisible by T ({T})"
        
        h_3d = h.reshape(T, B, z_dim).permute(1, 0, 2)  # [T, z_dim] -> [1, T, z_dim]
        
        # Quantize and get indices
        quantized, indices, commit_losses = self.quantizer(h_3d)  
        # quantized: [1, T, z_dim] - accumulated result
        # indices: [1, T, num_q] - discrete indices per layer
        
        # get per-layer individual codes (before accumulation)
        all_codes_list = []
        for layer_idx, vq_layer in enumerate(self.quantizer.layers):
            # indices: [1, T, num_q], extract indices for layer layer_idx
            layer_indices = indices[:, :, layer_idx:layer_idx+1]  # [1, T, 1]
            
            # fetch embeddings from codebook
            # vq_layer.codebook shape: [codebook_size, codebook_dim]
            # layer_indices values in range: [0, codebook_size)
            layer_codes = vq_layer.codebook[layer_indices.squeeze(-1)]  # [1, T, codebook_dim]
            all_codes_list.append(layer_codes)
        
        # Stack all layers: [num_q, 1, T, D] -> [1, T, num_q, D]
        all_codes_4d = torch.stack(all_codes_list, dim=2)  # [1, T, num_q, D]
        
        # Remove batch dimension and convert to [T, Q, D]
        code_idx = indices.squeeze(0)  # [1, T, num_q] -> [T, num_q]
        all_codes = all_codes_4d.squeeze(0)  # [1, T, num_q, D] -> [T, num_q, D]
        z_q = quantized.squeeze(0)  # [1, T, z_dim] -> [T, z_dim]
        
        return code_idx, all_codes, z_q
    
    @torch.no_grad()
    def _compute_perplexity(self, indices):
        """Compute perplexity = exp(entropy) for codebook usage
        Args: indices [T*B, num_quantizers]
        Returns: perplexity (scalar)
        """
        if indices.numel() == 0:
            return torch.tensor(1.0, device=indices.device)
        
        first_layer_indices = indices[:, 0]  # [T*B]
        codebook_size = self.quantizer.layers[0].codebook_size
        
        code_counts = torch.bincount(first_layer_indices.flatten(), minlength=codebook_size).float()
        total_count = code_counts.sum()
        if total_count == 0:
            return torch.tensor(1.0, device=indices.device)
        
        probs = code_counts / total_count
        mask = probs > 1e-10
        entropy = -torch.sum(probs[mask] * torch.log(probs[mask]))
        perplexity = torch.exp(entropy)
        
        return perplexity

    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, prefix="", freeze=False):
        load_model_name = (
            "last_model.pt" if epoch is None else "model_{}.pt".format(epoch)
        )
        load_path = os.path.join(RESULT_DIR, dir, load_model_name)

        saved = torch.load(load_path, map_location=self.device)
        model_dict = self.state_dict()

        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        # for key in model_dict.keys():
        #     if key not in dict(model.named_parameters()).keys():
        #         print(key)
        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False
        print("load model from : ", load_path, " DONE")
        print("prefix : ", prefix, ", freeze:", freeze, "\n")