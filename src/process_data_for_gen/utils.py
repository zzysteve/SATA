import os
import torch
import numpy as np
from os.path import join as pjoin
from dataclasses import dataclass

from sata.skel_pose_graph import SkelPoseGraph
from sata.mymodel import parse_hatD, FK, accum_root
from sata.utils import tensor_utils

def load_model_by_type(model_type, model_epoch, device):
    if model_type == "vae":
        from sata.test import prepare_model_test
        print(f"[Model] Loading VAE model from: {model_epoch}")
    elif model_type == "rvq":
        from sata.test_vq import prepare_model_test
        print(f"[Model] Loading RVQ model from: {model_epoch}")
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Must be 'vae' or 'rvq'")

    model, cfg, ms_dict = prepare_model_test(model_epoch, device)
    return model, cfg, ms_dict

@dataclass
class SkelData:
    lo: torch.Tensor
    go: torch.Tensor
    qb: torch.BoolTensor
    edge_index: torch.LongTensor
    edge_feature: torch.LongTensor
    tf: torch.Tensor

def load_skeleton_from_npz(npz_path):
    data = np.load(npz_path)

    lo = data['lo']
    go = data['go']
    qb = data['qb']
    edges = data['edges']

    if not (np.arange(edges.shape[0]) == edges[:, 1]).all():
        edges = edges[np.argsort(edges[:, 1])]

    skel_data = SkelData(
        torch.Tensor(lo),
        torch.Tensor(go),
        torch.BoolTensor(qb),
        torch.LongTensor(edges[:, :2]).transpose(1, 0),
        torch.LongTensor(edges[:, 2:]),
        None,
    )

    return skel_data

def load_skeleton_and_tf_from_npz(npz_path, tf_npz_path):
    skel_data = load_skeleton_from_npz(npz_path)

    try:
        tf_data = np.load(tf_npz_path)
        if 'tf' not in tf_data:
            raise KeyError(f"'tf' key not found in {tf_npz_path}")
        tf = tf_data['tf']
    except Exception as e:
        print(f"[Warning] Failed to load tf from {tf_npz_path}: {e}")
        print(f"[Warning] Using zero tf instead")
        nJ = skel_data.lo.shape[0]
        tf = np.zeros((nJ, 768), dtype=np.float32)

    skel_data.tf = torch.Tensor(tf)

    return skel_data

def create_graph_list_from_skeleton(skel_data, seq_length):
    graphs = [SkelPoseGraph(skel_data, None) for _ in range(seq_length)]
    return graphs

def create_graph_list_from_single_graph(skel_graph, seq_length):
    skel_data = SkelData(
        lo=skel_graph.lo,
        go=skel_graph.go,
        qb=skel_graph.qb,
        edge_index=skel_graph.edge_index,
        edge_feature=skel_graph.edge_feature,
        tf=skel_graph.tf if hasattr(skel_graph, 'tf') else torch.zeros(skel_graph.lo.shape[0], 768)
    )

    graphs = [SkelPoseGraph(skel_data, None) for _ in range(seq_length)]
    return graphs

def process_hatD_to_qrc(hatD_full, src_batch_full, actual_frames, num_nodes_per_frame,
                        out_rep_cfg, ms_dict):
    root_ids = src_batch_full.ptr[:-1]
    out = parse_hatD(hatD_full, root_ids, out_rep_cfg, ms_dict)

    q = out.get('q', None)
    r = out.get('r', None)
    c = out.get('c', None)

    if q is not None:
        q = q.view(actual_frames, num_nodes_per_frame, -1)
    if r is not None:
        r = r.unsqueeze(1)
    if c is not None:
        c = c.view(actual_frames, num_nodes_per_frame, -1)

    return q, r, c

def compute_qv_from_qR(qR):
    T, nJ = qR.shape[0], qR.shape[1]

    q_vel_R = torch.eye(3, device=qR.device, dtype=qR.dtype)[None, None, ...].repeat(T, nJ, 1, 1)

    if T > 1:
        q_vel_R[1:] = qR[:-1].transpose(-2, -1) @ qR[1:]

    q_vel_flat = q_vel_R.reshape(-1, 3, 3)

    qv_flat = torch.cat([q_vel_flat[:, :, 0], q_vel_flat[:, :, 1]], dim=-1)
    qv = qv_flat.reshape(T, nJ, 6)

    return qv

def reconstruct_p_pv_qv_from_qrc(q, r, c, src_batch, consq_n, device):
    nJ = q.shape[1]

    q_flat = q.reshape(-1, 6)
    qR_flat = tensor_utils.tensor_q2qR(q_flat)
    qR = qR_flat.reshape(consq_n, nJ, 3, 3)

    r_squeezed = r.squeeze(1)
    fk_T_flat = FK(
        lo=src_batch.lo,
        qR=qR_flat,
        r=r_squeezed,
        root_ids=src_batch.ptr[:-1],
        skel_depth=src_batch.skel_depth,
        skel_edge_index=src_batch.edge_index,
    )

    p_flat = fk_T_flat[..., :3, 3]
    p_full = p_flat.reshape(consq_n, nJ, 3)

    qv_full = compute_qv_from_qR(qR)

    r_for_accum = r
    rT_accum = accum_root(r_for_accum, consq_n, apply_height=False, grad_truncate_k=0)
    facing_transforms = rT_accum[:, 0, :, :]

    p_T = tensor_utils.tensor_p2T(p_full.reshape(-1, 3))
    p_T = p_T.reshape(consq_n, nJ, 4, 4)

    facing_T_expanded = facing_transforms.unsqueeze(1)
    global_p_T = facing_T_expanded @ p_T
    global_p = global_p_T[..., :3, 3]

    global_p_vel = torch.zeros_like(global_p)
    if consq_n > 1:
        global_p_vel[1:] = global_p[1:] - global_p[:-1]

    facing_inv_rot = torch.inverse(facing_transforms)[:, :3, :3]
    facing_inv_rot = facing_inv_rot.unsqueeze(1)
    local_p_vel = (facing_inv_rot @ global_p_vel.unsqueeze(-1)).squeeze(-1)

    pv_full = local_p_vel * 30.0

    if consq_n > 1:
        p = p_full[1:]
        pv = pv_full[1:]
        qv = qv_full[1:]
        q_out = q[1:]
        r_out = r_squeezed[1:]
        c_out = c[1:]
    else:
        p = p_full
        pv = pv_full
        qv = qv_full
        q_out = q
        r_out = r_squeezed
        c_out = c

    return p, pv, qv, q_out, r_out, c_out

def save_processed_with_tf_and_meta(data_dict, output_dir, filename):
    import json

    processed_dir = pjoin(output_dir, 'processed')
    tf_dir = pjoin(output_dir, 'joint_text_features')
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(tf_dir, exist_ok=True)

    npz_dict = {}
    for key, value in data_dict.items():
        if key in ['tf', 'text', 'src_filename', 'is_segment', 'segment_info']:
            continue
        if isinstance(value, torch.Tensor):
            npz_dict[key] = value.cpu().numpy()
        else:
            npz_dict[key] = value

    npz_path = pjoin(processed_dir, f'{filename}.npz')
    np.savez(npz_path, **npz_dict)

    if 'tf' in data_dict:
        tf_path = pjoin(tf_dir, f'{filename}.npz')
        tf_value = data_dict['tf']
        if isinstance(tf_value, torch.Tensor):
            tf_value = tf_value.cpu().numpy()
        np.savez(tf_path, tf=tf_value)

    if data_dict.get('is_segment', False) or 'text' in data_dict:
        meta_dir = pjoin(output_dir, 'meta')
        os.makedirs(meta_dir, exist_ok=True)
        meta_path = pjoin(meta_dir, f'{filename}.json')

        meta_dict = {}
        if 'text' in data_dict:
            meta_dict['text'] = data_dict['text']
        if data_dict.get('is_segment', False):
            meta_dict['is_segment'] = True
            meta_dict['segment_info'] = data_dict.get('segment_info', {})
        meta_dict['src_filename'] = data_dict.get('src_filename', filename)
        meta_dict['m_len'] = data_dict.get('m_len', 0)

        with open(meta_path, 'w') as f:
            json.dump(meta_dict, f, indent=2)

from fairmotion.data import bvh
from fairmotion.ops import motion as motion_ops
from fairmotion.ops import conversions
from sata.conversions.motion_to_graph import skel_2_graph

def bvh_2_SkelPoseGraph(bvh_path):
    print(f"Loading skeleton from BVH: {bvh_path}")
    motion = bvh.load(bvh_path, ignore_root_skel=True, ee_as_joint=True)

    from sata.utils.motion_utils import motion_normalize_h2s
    motion, tpose = motion_normalize_h2s(motion, False)

    skel = motion.skel
    skel_graph = skel_2_graph(skel)
    print(f"  Skeleton joints: {skel.num_joints()}")
    print(f"  [Warning] BVH format has no text features; zero tf will be used during decoding")

    return skel_graph

def fix_skeleton_coordinate_system(motion):
    import copy

    motion_copy = copy.deepcopy(motion)

    axis_angle = np.array([np.pi / 2, 0.0, 0.0])
    R_fix = conversions.A2R(axis_angle)
    R_fix_T = R_fix.T

    for joint in motion_copy.skel.joints:
        old_offset = joint.xform_from_parent_joint[:3, 3].copy()

        new_offset = np.dot(R_fix, old_offset)
        joint.xform_from_parent_joint[:3, 3] = new_offset

        joint.xform_from_parent_joint[:3, :3] = np.eye(3)

    for frame_idx in range(motion_copy.num_frames()):
        pose = motion_copy.get_pose_by_frame(frame_idx)

        for joint_idx, joint in enumerate(motion_copy.skel.joints):
            T_old = pose.data[joint_idx].copy()

            R_old = T_old[:3, :3]
            p_old = T_old[:3, 3]

            if joint.parent_joint is None:
                p_new = np.dot(R_fix, p_old)

                R_new = np.dot(np.dot(R_fix, R_old), R_fix_T)
            else:
                R_new = np.dot(np.dot(R_fix, R_old), R_fix_T)

                p_new = np.dot(R_fix, p_old)

            T_new = np.eye(4)
            T_new[:3, :3] = R_new
            T_new[:3, 3] = p_new

            pose.data[joint_idx] = T_new

    rx = conversions.A2R(np.array([-np.pi / 2, 0.0, 0.0]))
    motion_final = motion_ops.rotate(motion_copy, rx)

    return motion_final

