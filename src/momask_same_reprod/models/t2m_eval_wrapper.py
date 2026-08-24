from models.t2m_eval_modules import *
from utils.word_vectorizer import POS_enumerator
from os.path import join as pjoin
import os

def build_models(opt, evaluator='text_mot_match'):
    movement_enc = MovementConvEncoder(opt.dim_pose-4, opt.dim_movement_enc_hidden, opt.dim_movement_latent)
    text_enc = TextEncoderBiGRUCo(word_size=opt.dim_word,
                                  pos_size=opt.dim_pos_ohot,
                                  hidden_size=opt.dim_text_hidden,
                                  output_size=opt.dim_coemb_hidden,
                                  device=opt.device)

    motion_enc = MotionEncoderBiGRUCo(input_size=opt.dim_movement_latent,
                                      hidden_size=opt.dim_motion_hidden,
                                      output_size=opt.dim_coemb_hidden,
                                      device=opt.device)

    checkpoint = torch.load(pjoin(opt.checkpoints_dir, opt.dataset_name, evaluator, 'model', 'finest.tar'),
                            map_location=opt.device)
    movement_enc.load_state_dict(checkpoint['movement_encoder'])
    text_enc.load_state_dict(checkpoint['text_encoder'])
    motion_enc.load_state_dict(checkpoint['motion_encoder'])
    print('Loading Evaluation Model from %s ' % (pjoin(opt.checkpoints_dir, opt.dataset_name, evaluator, 'model', 'finest.tar')))
    return text_enc, motion_enc, movement_enc

def build_sata_eval_models(opt, evaluator, model_name='latest'):
    from sata.skel_pose_graph import SkelPoseGraph
    from sata.mymodel import (
        SAMEStylePosEncOnlyModel as SATAStylePosEncOnlyModel,
        SAMEStylePosEncOnlyModelTemporal as SATAStylePosEncOnlyModelTemporal,
    )
    from sata.utils import file_io

    text_enc = TextEncoderBiGRUCo(word_size=opt.dim_word,
                                  pos_size=opt.dim_pos_ohot,
                                  hidden_size=opt.dim_text_hidden,
                                  output_size=opt.dim_coemb_hidden,
                                  device=opt.device)
    cfg = file_io.load_cfg(opt.enc_cfg)

    ms_dict = torch.load(os.path.join(opt.train_data_root, "ms_dict.pt"))

    SkelPoseGraph.skel_cfg = cfg["representation"]["skel"]
    SkelPoseGraph.pose_cfg = cfg["representation"]["pose"]
    SkelPoseGraph.ms_dict = ms_dict

    print("[DEBUG] SkelPoseGraph.skel_cfg: ", SkelPoseGraph.skel_cfg)
    print("[DEBUG] SkelPoseGraph.pose_cfg: ", SkelPoseGraph.pose_cfg)

    if hasattr(opt, 'use_temporal_pool') and opt.use_temporal_pool:
        print("[Info] Using SATA temporal motion encoder for evaluation.")
        motion_enc = SATAStylePosEncOnlyModelTemporal(model_cfg=cfg['model'], rep_cfg=cfg['representation'])
    else:
        print("[Info] Using SATA motion encoder for evaluation.")
        motion_enc = SATAStylePosEncOnlyModel(model_cfg=cfg['model'], rep_cfg=cfg['representation'])
    
    checkpoint_path = pjoin(opt.checkpoints_dir, opt.dataset_name, evaluator, 'model', f'{model_name}.tar')
    checkpoint = torch.load(checkpoint_path, map_location=opt.device)
    text_enc.load_state_dict(checkpoint['text_encoder'])
    motion_enc.load_state_dict(checkpoint['motion_encoder'])
    print('Loading Evaluation Model from %s ' % checkpoint_path)
    
    return text_enc, motion_enc

class EvaluatorModelWrapper(object):

    def __init__(self, opt):

        if opt.dataset_name == 't2m':
            opt.dim_pose = 263
        elif opt.dataset_name == 'kit':
            opt.dim_pose = 251
        else:
            raise KeyError('Dataset not Recognized!!!')

        opt.dim_word = 300
        opt.max_motion_length = 196
        opt.dim_pos_ohot = len(POS_enumerator)
        opt.dim_motion_hidden = 1024
        opt.max_text_len = 20
        opt.dim_text_hidden = 512
        opt.dim_coemb_hidden = 512

        # print(opt)

        self.text_encoder, self.motion_encoder, self.movement_encoder = build_models(opt, evaluator='text_mot_match' if not hasattr(opt, 'evaluator') else opt.evaluator)
        self.opt = opt
        self.device = opt.device

        self.text_encoder.to(opt.device)
        self.motion_encoder.to(opt.device)
        self.movement_encoder.to(opt.device)

        self.text_encoder.eval()
        self.motion_encoder.eval()
        self.movement_encoder.eval()

    # Please note that the results does not follow the order of inputs
    def get_co_embeddings(self, word_embs, pos_ohot, cap_lens, motions, m_lens):
        with torch.no_grad():
            word_embs = word_embs.detach().to(self.device).float()
            pos_ohot = pos_ohot.detach().to(self.device).float()
            motions = motions.detach().to(self.device).float()

            align_idx = np.argsort(m_lens.data.tolist())[::-1].copy()
            motions = motions[align_idx]
            m_lens = m_lens[align_idx]

            '''Movement Encoding'''
            movements = self.movement_encoder(motions[..., :-4]).detach()
            m_lens = m_lens // self.opt.unit_length
            motion_embedding = self.motion_encoder(movements, m_lens)

            '''Text Encoding'''
            text_embedding = self.text_encoder(word_embs, pos_ohot, cap_lens)
            text_embedding = text_embedding[align_idx]
        return text_embedding, motion_embedding

    # Please note that the results does not follow the order of inputs
    def get_motion_embeddings(self, motions, m_lens):
        with torch.no_grad():
            motions = motions.detach().to(self.device).float()

            align_idx = np.argsort(m_lens.data.tolist())[::-1].copy()
            motions = motions[align_idx]
            m_lens = m_lens[align_idx]

            '''Movement Encoding'''
            movements = self.movement_encoder(motions[..., :-4]).detach()
            m_lens = m_lens // self.opt.unit_length
            motion_embedding = self.motion_encoder(movements, m_lens)
        return motion_embedding

class GraphEvaluatorModelWrapper(object):

    def __init__(self, opt, model_name='latest'):
        # opt.dim_word = 300
        # opt.max_motion_length = 196
        # opt.dim_pos_ohot = len(POS_enumerator)
        # opt.dim_motion_hidden = 1024
        # opt.max_text_len = 20
        # opt.dim_text_hidden = 512
        # opt.dim_coemb_hidden = 512

        # print(opt)
        self.text_encoder, self.motion_encoder = build_sata_eval_models(opt, evaluator=opt.evaluator, model_name=model_name)
        self.opt = opt
        self.device = opt.device

        self.text_encoder.to(opt.device)
        self.motion_encoder.to(opt.device)

        self.text_encoder.eval()
        self.motion_encoder.eval()

    # Please note that the results does not follow the order of inputs
    def get_co_embeddings(self, word_embs, pos_ohot, cap_lens, motions):
        with torch.no_grad():
            word_embs = word_embs.detach().to(self.device).float()
            pos_ohot = pos_ohot.detach().to(self.device).float()
            motions = motions.to(self.device)
            '''Movement Encoding'''
            motion_embedding = self.motion_encoder(motions)

            '''Text Encoding'''
            text_embedding = self.text_encoder(word_embs, pos_ohot, cap_lens)
            text_embedding = text_embedding.clone()
        
        return text_embedding, motion_embedding

    # Please note that the results does not follow the order of inputs
    def get_motion_embeddings(self, motions):
        with torch.no_grad():
            motions = motions.to(self.device)
            '''Movement Encoding'''
            motion_embedding = self.motion_encoder(motions)
        return motion_embedding

class GraphEvaluatorModelWrapperNorm(object):

    def __init__(self, opt, model_name='latest'):
        # opt.dim_word = 300
        # opt.max_motion_length = 196
        # opt.dim_pos_ohot = len(POS_enumerator)
        # opt.dim_motion_hidden = 1024
        # opt.max_text_len = 20
        # opt.dim_text_hidden = 512
        # opt.dim_coemb_hidden = 512

        # print(opt)
        self.text_encoder, self.motion_encoder = build_sata_eval_models(opt, evaluator=opt.evaluator, model_name=model_name)
        self.opt = opt
        self.device = opt.device

        self.text_encoder.to(opt.device)
        self.motion_encoder.to(opt.device)

        self.text_encoder.eval()
        self.motion_encoder.eval()

    # Please note that the results does not follow the order of inputs
    def get_co_embeddings(self, word_embs, pos_ohot, cap_lens, motions):
        with torch.no_grad():
            word_embs = word_embs.detach().to(self.device).float()
            pos_ohot = pos_ohot.detach().to(self.device).float()
            motions = motions.to(self.device)
            '''Movement Encoding'''
            motion_embedding = self.motion_encoder(motions)

            '''Text Encoding'''
            text_embedding = self.text_encoder(word_embs, pos_ohot, cap_lens)
            text_embedding = text_embedding.clone()

            # normalize the embeddings
            motion_embedding = motion_embedding / (motion_embedding.norm(dim=1, keepdim=True) + 1e-8)
            text_embedding = text_embedding / (text_embedding.norm(dim=1, keepdim=True) + 1e-8)
        
        return text_embedding, motion_embedding

    # Please note that the results does not follow the order of inputs
    def get_motion_embeddings(self, motions):
        with torch.no_grad():
            motions = motions.to(self.device)
            '''Movement Encoding'''
            motion_embedding = self.motion_encoder(motions)
            # normalize the embeddings
            motion_embedding = motion_embedding / (motion_embedding.norm(dim=1, keepdim=True) + 1e-8)
        return motion_embedding
