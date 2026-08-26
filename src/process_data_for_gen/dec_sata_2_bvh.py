import os
import sys
import torch
import numpy as np
from os.path import join as pjoin
import argparse
from pathlib import Path
import glob
import json
import random

from sata.mydataset import SkelData, PoseData
from sata.skel_pose_graph import SkelPoseGraph
from sata.conversions.graph_to_motion import batch_graph_qrc_to_motion
from torch_geometric.data import Batch
from fairmotion.data import bvh
from process_data_for_gen.utils import fix_skeleton_coordinate_system

def parse_args():
    parser = argparse.ArgumentParser(description='Convert decoded SATA motion files to BVH')
    parser.add_argument('--decoded_dir', type=str, required=True,
                        help='Decoded data root containing processed/, joint_text_features/, and meta/')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for BVH files. If omitted, it is inferred from decoded_dir')
    parser.add_argument('--num_samples', type=int, default=-1,
                        help='Number of samples to convert; -1 means all')
    parser.add_argument('--random_sample', action='store_true',
                        help='Randomly sample files instead of taking the first files in sorted order')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Compute device')
    return parser.parse_args()

def infer_output_dir(decoded_dir):
    decoded_path = Path(decoded_dir)
    parts = decoded_path.parts

    if "gen_dec" in parts:
        dec_idx = parts.index("gen_dec")
        if dec_idx + 2 < len(parts):
            pred_name = parts[dec_idx + 1]
            dataset_name = parts[dec_idx + 2]
            repo_dir = Path(__file__).resolve().parents[2]
            return str(repo_dir / "processed_data_for_gen" / "gen_bvh" / pred_name / dataset_name)

    repo_dir = Path(__file__).resolve().parents[2]
    return str(repo_dir / "processed_data_for_gen" / "gen_bvh" / decoded_path.name)

def load_decoded_data_from_dirs(processed_dir, tf_dir, meta_dir, filename):
    npz_path = pjoin(processed_dir, f'{filename}.npz')
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    data = np.load(npz_path)

    lo = data['lo']
    go = data['go']
    qb = data['qb']
    edges = data['edges']

    q = data['q']
    p = data['p']
    r = data['r']
    pv = data['pv']
    qv = data['qv']
    c = data['c']

    tf_path = pjoin(tf_dir, f'{filename}.npz')
    if os.path.exists(tf_path):
        tf_data = np.load(tf_path)
        tf = tf_data['tf']
    else:
        print(f"  [Warning] TF file not found: {tf_path}, using zeros")
        nJ = lo.shape[0]
        tf = np.zeros((nJ, 768), dtype=np.float32)

    meta = None
    if meta_dir is not None:
        meta_path = pjoin(meta_dir, f'{filename}.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)

    return {
        'lo': lo,
        'go': go,
        'qb': qb,
        'edges': edges,
        'q': q,
        'p': p,
        'r': r,
        'pv': pv,
        'qv': qv,
        'c': c,
        'tf': tf,
        'meta': meta,
    }

def create_skel_pose_graphs(data_dict):
    lo = data_dict['lo']
    go = data_dict['go']
    qb = data_dict['qb']
    edges = data_dict['edges']
    q = data_dict['q']
    p = data_dict['p']
    r = data_dict['r']
    pv = data_dict['pv']
    qv = data_dict['qv']
    c = data_dict['c']
    tf = data_dict['tf']

    if not (np.arange(edges.shape[0]) == edges[:, 1]).all():
        edges = edges[np.argsort(edges[:, 1])]

    skel_data = SkelData(
        torch.Tensor(lo),
        torch.Tensor(go),
        torch.BoolTensor(qb),
        torch.LongTensor(edges[:, :2]).transpose(1, 0),
        torch.LongTensor(edges[:, 2:]),
        torch.Tensor(tf),
    )

    nF = q.shape[0]

    pprev = np.zeros_like(p)
    pprev[1:] = p[:-1]
    pprev[0] = p[0]

    pose_data_list = []
    for i in range(nF):
        c_i = c[i]
        if c_i.ndim == 1:
            c_i = c_i.reshape(-1, 1)

        nJ = q.shape[1]

        pose_data = PoseData(
            torch.Tensor(q[i]),
            torch.Tensor(p[i]),
            torch.Tensor(qv[i]),
            torch.Tensor(pv[i]),
            torch.Tensor(pprev[i]),
            torch.BoolTensor(c_i),
            torch.Tensor(r[i]).reshape(1, -1),
        )
        pose_data_list.append(pose_data)

    graphs = [SkelPoseGraph(skel_data, pose_data) for pose_data in pose_data_list]

    return graphs

def convert_to_bvh(graphs, device, output_path, fix_coordinates=True):
    T = len(graphs)
    nJ = graphs[0].q.shape[0]

    batch = Batch.from_data_list(graphs).to(device)

    q_list = [g.q for g in graphs]
    r_list = [g.r_nopad for g in graphs]
    c_list = [g.c for g in graphs]

    q_flat = torch.stack(q_list, dim=0).reshape(T * nJ, 6).to(device)
    r_batch = torch.stack(r_list, dim=0).squeeze(1).to(device)
    c_flat = torch.stack(c_list, dim=0).reshape(T * nJ, 1).to(device)

    motion_list, _ = batch_graph_qrc_to_motion(
        batch, q_flat, r_batch, c_flat, T
    )

    motion_list[0].fps = 20

    if fix_coordinates:
        motion_to_save = fix_skeleton_coordinate_system(motion_list[0])
        print(f"  [Info] Applied coordinate system fix")
    else:
        motion_to_save = motion_list[0]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    bvh.save(motion_to_save, output_path, rot_order="XYZ")

    return motion_list[0]

def process_single_sample(processed_dir, tf_dir, meta_dir, filename, output_dir, device):
    print(f"\n{'='*80}")
    print(f"Processing sample: {filename}")
    print(f"{'='*80}")

    try:
        print("Loading data...")
        data_dict = load_decoded_data_from_dirs(processed_dir, tf_dir, meta_dir, filename)

        T = data_dict['q'].shape[0]
        nJ = data_dict['q'].shape[1]
        print(f"  Shape: T={T}, nJ={nJ}")

        print("Creating SkelPoseGraph...")
        graphs = create_skel_pose_graphs(data_dict)
        print(f"  Created {len(graphs)} graphs")

        print("Converting to BVH...")
        bvh_output_dir = pjoin(output_dir, "bvh")
        bvh_path = pjoin(bvh_output_dir, f"{filename}.bvh")
        motion = convert_to_bvh(graphs, device, bvh_path)
        print(f"  BVH saved: {bvh_path} ({motion.num_frames()} frames)")

        if data_dict['meta'] is not None:
            meta = data_dict['meta']
            print(f"\nMeta:")
            if 'text' in meta:
                print(f"  Text: {meta['text']}")
            if 'is_segment' in meta and meta['is_segment']:
                print(f"  Segment: True")
                if 'segment_info' in meta:
                    seg_info = meta['segment_info']
                    print(f"    Start frame: {seg_info.get('start_frame', 'N/A')}")
                    print(f"    End frame: {seg_info.get('end_frame', 'N/A')}")

        return {
            'filename': filename,
            'num_frames': T,
            'num_joints': nJ,
            'bvh_path': bvh_path,
            'success': True,
        }

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return {
            'filename': filename,
            'success': False,
            'error': str(e),
        }

def main():
    args = parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    decoded_dir = args.decoded_dir
    processed_dir = pjoin(decoded_dir, 'processed')
    tf_dir = pjoin(decoded_dir, 'joint_text_features')
    meta_dir = pjoin(decoded_dir, 'meta')
    output_dir = args.output_dir or infer_output_dir(decoded_dir)

    print(f"\nInput directories:")
    print(f"  Processed: {processed_dir}")
    print(f"  TF: {tf_dir}")
    print(f"  Meta: {meta_dir}")
    print(f"Output dir: {output_dir}")

    if not os.path.exists(processed_dir):
        print(f"Error: processed directory does not exist: {processed_dir}")
        sys.exit(1)
    if not os.path.exists(tf_dir):
        print(f"Warning: joint_text_features directory does not exist: {tf_dir}")
        print("Using zero vectors as tf")
    if not os.path.exists(meta_dir):
        print(f"Warning: meta directory does not exist: {meta_dir}")
        meta_dir = None

    os.makedirs(output_dir, exist_ok=True)

    npz_files = glob.glob(pjoin(processed_dir, "*.npz"))
    npz_files = sorted(npz_files)

    total_files = len(npz_files)

    if args.num_samples > 0:
        if args.random_sample:
            if args.num_samples <= total_files:
                npz_files = random.sample(npz_files, args.num_samples)
            else:
                print(f"Warning: requested {args.num_samples} samples, but only {total_files} files are available; using all files")
        else:
            npz_files = npz_files[:args.num_samples]

    print(f"\nFound {total_files} decoded npz files")
    if args.random_sample and args.num_samples > 0 and args.num_samples <= total_files:
        print(f"Randomly selected {len(npz_files)} samples")
    elif args.num_samples > 0 and args.num_samples <= total_files:
        print(f"Selected the first {len(npz_files)} samples")
    else:
        print(f"Processing all {len(npz_files)} samples")

    all_results = []
    success_count = 0
    failed_count = 0

    for npz_file in npz_files:
        filename = Path(npz_file).stem

        result = process_single_sample(
            processed_dir, tf_dir, meta_dir, filename, output_dir, device
        )

        all_results.append(result)
        if result['success']:
            success_count += 1
        else:
            failed_count += 1

    summary_path = pjoin(output_dir, 'conversion_summary.json')
    summary_data = {
        'success_count': success_count,
        'failed_count': failed_count,
        'total': len(all_results),
        'results': all_results,
    }
    with open(summary_path, 'w') as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    print(f"\n{'='*80}")
    print("BVH conversion complete")
    print(f"{'='*80}")
    print(f"  Successful samples: {success_count}")
    print(f"  Failed samples: {failed_count}")
    print(f"\nBVH files saved to: {pjoin(output_dir, 'bvh')}")
    print(f"{'='*80}")

if __name__ == '__main__':
    main()

