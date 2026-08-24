import os
import sys
import torch
import numpy as np
from os.path import join as pjoin
from tqdm import tqdm
import argparse
from pathlib import Path
import glob

from sata.skel_pose_graph import SkelPoseGraph
from sata.utils.fixseed import fixseed
from torch_geometric.data import Batch

from process_data_for_gen.utils import (
    SkelData,
    load_model_by_type,
    load_skeleton_and_tf_from_npz,
    create_graph_list_from_skeleton,
    process_hatD_to_qrc,
    reconstruct_p_pv_qv_from_qrc,
    save_processed_with_tf_and_meta,
)

def decode_to_hatD_with_sliding_window(model, latent_codes, src_graphs_list,
                                       total_frames, window_size, overlap, device, model_type):
    assert model_type in ['vae', 'rvq'], f"model_type must be 'vae' or 'rvq'; got: {model_type}"

    stride = window_size - overlap

    assert len(src_graphs_list) == total_frames, \
        f"src_graphs_list length ({len(src_graphs_list)}) != total_frames ({total_frames})"
    assert latent_codes.shape[0] == total_frames, \
        f"latent_codes length ({latent_codes.shape[0]}) != total_frames ({total_frames})"

    if total_frames <= window_size:
        num_windows = 1
    else:
        num_windows = (total_frames - window_size + stride - 1) // stride + 1

    num_nodes_per_frame = src_graphs_list[0].skel_x.shape[0]

    hatD_parts = []

    for window_idx in range(num_windows):
        start_frame = window_idx * stride

        if start_frame >= total_frames:
            break

        end_frame = min(start_frame + window_size, total_frames)
        window_frames = end_frame - start_frame
        latent_window = latent_codes[start_frame:end_frame].to(device)

        src_window_graphs = src_graphs_list[start_frame:end_frame]
        src_window = Batch.from_data_list(src_window_graphs).to(device)

        with torch.no_grad():
            if model_type == 'vae':
                hatD_win = model.decode(latent_window, src_window, window_frames)
            else:
                hatD_win, _ = model.decode_from_codes(latent_window, src_window, window_frames)

        hatD_dim = hatD_win.shape[1]
        hatD_win_reshaped = hatD_win.view(window_frames, num_nodes_per_frame, hatD_dim)

        if window_idx == 0:
            keep_start_idx = 0
            keep_end_idx = window_frames
        else:
            keep_start_idx = overlap
            keep_end_idx = window_frames

        hatD_keep = hatD_win_reshaped[keep_start_idx:keep_end_idx]
        hatD_parts.append(hatD_keep.cpu())

        del src_window, hatD_win, hatD_win_reshaped

    hatD_full_3d = torch.cat(hatD_parts, dim=0)
    actual_frames = hatD_full_3d.shape[0]

    hatD_full = hatD_full_3d.view(actual_frames * num_nodes_per_frame, -1).to(device)

    src_batch_full = Batch.from_data_list(src_graphs_list).to(device)

    return hatD_full, src_batch_full, actual_frames, num_nodes_per_frame

def parse_args():
    parser = argparse.ArgumentParser(description='Decode encoded data into motion features using original skeletons')
    parser.add_argument('--model_type', type=str, required=True, choices=['vae', 'rvq'],
                        help='Model type: vae or rvq (required)')
    parser.add_argument('--encoded_data_dir', type=str, required=True,
                        help='Latent data directory produced by a generation model or gen_enc.py')
    parser.add_argument('--decode_source', type=str, default='prediction',
                        choices=['prediction', 'encoding'],
                        help="Latent source to decode: generated predictions (default) or encoder outputs")
    parser.add_argument('--skeleton_data_dir', type=str, required=True,
                        help='Skeleton data root containing processed npz files')
    parser.add_argument('--dec_model_epoch', type=str, required=True,
                        help='Decoder checkpoint name')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device id; use -1 for CPU')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for decoded motion features in npz format. If omitted, it is inferred from encoded_data_dir and skeleton_data_dir')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--window_size', type=int, default=64,
                        help='Sliding window size in frames; should match encoding')
    parser.add_argument('--overlap', type=int, default=16,
                        help='Overlap size between neighboring windows; should match encoding')
    return parser.parse_args()

def infer_dataset_name(skeleton_data_dir):
    data_path = Path(skeleton_data_dir)
    parts = data_path.parts
    if "motion" in parts:
        motion_idx = parts.index("motion")
        return parts[motion_idx - 1]
    return data_path.name

def infer_prediction_name(encoded_data_dir):
    data_path = Path(encoded_data_dir)
    parts = data_path.parts
    if "gen_pred" in parts:
        pred_idx = parts.index("gen_pred")
        if pred_idx + 1 < len(parts):
            return parts[pred_idx + 1]
    return data_path.name

def infer_encoding_name(encoded_data_dir):
    data_path = Path(encoded_data_dir)
    parts = data_path.parts
    if "gen_enc" in parts:
        enc_idx = parts.index("gen_enc")
        if enc_idx + 1 < len(parts):
            return f"enc_recon_{parts[enc_idx + 1]}"
    return f"enc_recon_{data_path.name}"

def infer_output_dir(encoded_data_dir, skeleton_data_dir, decode_source):
    repo_dir = Path(__file__).resolve().parents[2]
    if decode_source == 'prediction':
        source_name = infer_prediction_name(encoded_data_dir)
    else:
        source_name = infer_encoding_name(encoded_data_dir)
    dataset_name = infer_dataset_name(skeleton_data_dir)
    return str(repo_dir / "processed_data_for_gen" / "gen_dec" / source_name / dataset_name)

def extract_base_filename(encoded_filename):
    parts = encoded_filename.split('_')
    if len(parts) > 1 and parts[-1].isdigit():
        base_filename = '_'.join(parts[:-1])
    else:
        base_filename = encoded_filename

    return base_filename

def find_skeleton_files(skeleton_data_dir, base_filename):
    skeleton_npz = pjoin(skeleton_data_dir, f'{base_filename}.npz')

    tf_npz = skeleton_npz.replace('/processed/', '/joint_text_features/')

    if not os.path.exists(skeleton_npz):
        raise FileNotFoundError(f"Skeleton file not found: {skeleton_npz}")
    if not os.path.exists(tf_npz):
        raise FileNotFoundError(f"Text feature file not found: {tf_npz}")

    return skeleton_npz, tf_npz

def main():
    args = parse_args()
    output_dir = args.output_dir or infer_output_dir(
        args.encoded_data_dir, args.skeleton_data_dir, args.decode_source
    )

    print("="*80)
    print("Unified decoder with VAE/RVQ support and original skeletons")
    print("="*80)
    print(f"Model type: {args.model_type.upper()}")
    print(f"Model: {args.dec_model_epoch}")
    print(f"Decode source: {args.decode_source}")
    print(f"Encoded data dir: {args.encoded_data_dir}")
    print(f"Skeleton data dir: {args.skeleton_data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Window size: {args.window_size}")
    print(f"Overlap: {args.overlap}")
    print("="*80)

    fixseed(args.seed)

    device = torch.device("cpu" if args.device == -1 else f"cuda:{args.device}")
    print(f"\nDevice: {device}")

    model, cfg, ms_dict = load_model_by_type(args.model_type, args.dec_model_epoch, device)
    model = model.to(device)
    model.eval()

    ms_dict = SkelPoseGraph.ms_dict

    out_rep_cfg = cfg["representation"]["out"]
    print(f"Output representation config: {out_rep_cfg}")

    encoded_data_dir = args.encoded_data_dir
    skeleton_data_dir = args.skeleton_data_dir

    print(f"\nEncoded data dir: {encoded_data_dir}")
    print(f"Skeleton data dir: {skeleton_data_dir}")
    print(f"Sliding window params: window_size={args.window_size}, overlap={args.overlap}")

    if not os.path.exists(encoded_data_dir):
        print(f"Error: encoded data directory does not exist: {encoded_data_dir}")
        sys.exit(1)
    if not os.path.exists(skeleton_data_dir):
        print(f"Error: skeleton data directory does not exist: {skeleton_data_dir}")
        sys.exit(1)

    encoded_files = glob.glob(pjoin(encoded_data_dir, "*.pt"))

    encoded_files = [f for f in encoded_files if not os.path.basename(f) in ['preprocess_config.pt', 'meta_info.pt', 'decode_config.pt']]

    print(f"\nFound {len(encoded_files)} encoded data files; processing all of them")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output dir: {output_dir}")

    config_info = {
        'model_type': args.model_type,
        'decode_source': args.decode_source,
        'dec_model_epoch': args.dec_model_epoch,
        'encoded_data_dir': encoded_data_dir,
        'skeleton_data_dir': skeleton_data_dir,
        'device': str(device),
        'window_size': args.window_size,
        'overlap': args.overlap,
        'out_rep_cfg': out_rep_cfg,
    }
    torch.save(config_info, pjoin(output_dir, 'decode_config.pt'))
    print("Config saved")

    print("\nStarting decoding...")
    processed_count = 0
    failed_count = 0
    skipped_no_skeleton = 0

    skeleton_cache = {}

    with torch.no_grad():
        for encoded_file in tqdm(encoded_files, desc="Decoding"):
            encoded_filename = Path(encoded_file).stem

            try:
                base_filename = extract_base_filename(encoded_filename)

                try:
                    skeleton_npz, tf_npz = find_skeleton_files(skeleton_data_dir, base_filename)
                except FileNotFoundError as e:
                    print(f"\n[Warning] Skipping file {encoded_filename}: {e}")
                    skipped_no_skeleton += 1
                    continue

                cache_key = (skeleton_npz, tf_npz)
                if cache_key in skeleton_cache:
                    skel_data = skeleton_cache[cache_key]
                    skeleton_info = skeleton_cache[cache_key + ('info',)]
                else:
                    skel_data = load_skeleton_and_tf_from_npz(skeleton_npz, tf_npz)

                    orig_skel_npz = np.load(skeleton_npz)
                    skeleton_info = {
                        'lo': orig_skel_npz['lo'],
                        'go': orig_skel_npz['go'],
                        'qb': orig_skel_npz['qb'],
                        'edges': orig_skel_npz['edges']
                    }

                    skeleton_cache[cache_key] = skel_data
                    skeleton_cache[cache_key + ('info',)] = skeleton_info

                encoded_data = torch.load(encoded_file)
                m_len = encoded_data['m_len']
                text = encoded_data['text']
                is_segment = encoded_data.get('is_segment', False)

                if args.model_type == 'vae':
                    if args.decode_source == 'prediction' and 'z_pred' in encoded_data:
                        z = encoded_data['z_pred']
                        if processed_count == 0:
                            print(f"\n[VAE] Decoding with z_pred")
                    elif args.decode_source == 'encoding' and 'sample' in encoded_data:
                        z = encoded_data['sample']
                        if processed_count == 0:
                            print(f"\n[VAE] Decoding encoder sample")
                    else:
                        expected_field = 'z_pred' if args.decode_source == 'prediction' else 'sample'
                        raise KeyError(
                            f"{args.decode_source.capitalize()} data does not contain '{expected_field}'"
                        )
                    total_frames = z.shape[0]

                elif args.model_type == 'rvq':
                    if args.decode_source == 'prediction' and 'idx_pred' in encoded_data:
                        code_idx = encoded_data['idx_pred']
                        if processed_count == 0:
                            print(f"\n[RVQ] Decoding with idx_pred")
                    elif args.decode_source == 'encoding' and 'code_idx' in encoded_data:
                        code_idx = encoded_data['code_idx']
                        if processed_count == 0:
                            print(f"\n[RVQ] Decoding encoder code_idx")
                    else:
                        expected_field = 'idx_pred' if args.decode_source == 'prediction' else 'code_idx'
                        raise KeyError(
                            f"{args.decode_source.capitalize()} data does not contain '{expected_field}'"
                        )
                    total_frames = code_idx.shape[0]

                src_graphs = create_graph_list_from_skeleton(skel_data, total_frames)

                latent_codes = z if args.model_type == 'vae' else code_idx

                hatD_full, src_batch, actual_frames, num_nodes_per_frame = \
                    decode_to_hatD_with_sliding_window(model, latent_codes, src_graphs,
                                                       total_frames, args.window_size, args.overlap, device, args.model_type)

                q, r, c = process_hatD_to_qrc(hatD_full, src_batch, actual_frames,
                                               num_nodes_per_frame, out_rep_cfg, ms_dict)

                if processed_count == 0 or processed_count % 100 == 0:
                    print(f"\nSample {encoded_filename} decoded output:")
                    print(f"  Skeleton: {base_filename}.npz")
                    if q is not None:
                        print(f"  q (quaternion): {q.shape}")
                    if r is not None:
                        print(f"  r (root position): {r.shape}")
                    if c is not None:
                        print(f"  c (contact): {c.shape}")

                p, pv, qv, q_out, r_out, c_out = reconstruct_p_pv_qv_from_qrc(
                    q, r, c, src_batch, total_frames, device
                )

                if processed_count == 0 or processed_count % 100 == 0:
                    print(f"  Reconstructed output (first frame dropped for all features):")
                    print(f"    p:  {p.shape}")
                    print(f"    pv: {pv.shape}")
                    print(f"    qv: {qv.shape}")
                    print(f"    q:  {q_out.shape}")
                    print(f"    r:  {r_out.shape}")
                    print(f"    c:  {c_out.shape}")

                c_out_squeezed = c_out.squeeze(-1).cpu()

                decoded_data = {

                    'lo': skeleton_info['lo'],
                    'go': skeleton_info['go'],
                    'qb': skeleton_info['qb'],
                    'edges': skeleton_info['edges'],

                    'p': p.cpu(),
                    'pv': pv.cpu(),
                    'qv': qv.cpu(),
                    'q': q_out.cpu(),
                    'r': r_out.cpu(),
                    'c': c_out_squeezed,

                    'tf': skel_data.tf,

                    'text': text,
                    'm_len': total_frames - 1,
                    'src_filename': encoded_filename,
                    'is_segment': is_segment,
                }

                if is_segment:
                    decoded_data['segment_info'] = encoded_data['segment_info']

                save_processed_with_tf_and_meta(decoded_data, output_dir, encoded_filename)

                processed_count += 1

            except Exception as e:
                print(f"\nError while processing file {encoded_filename} : {e}")
                import traceback
                traceback.print_exc()
                failed_count += 1
                continue

    print(f"\nDecoding complete.")
    print(f"  Processed successfully: {processed_count} samples")
    print(f"  Skipped due to missing skeleton: {skipped_no_skeleton} samples")
    print(f"  Failed with other errors: {failed_count} samples")
    print(f"\nData saved to: {output_dir}")
    print(f"  Directory structure:")
    print(f"    - processed/            : npz files (skeleton + motion)")
    print(f"    - joint_text_features/  : tf files (text features)")
    print(f"    - meta/                 : metadata JSON files")
    print(f"\nnpz fields (first frame dropped for all motion features):")
    print(f"  Skeleton fields from original skeleton file:")
    print(f"    - lo:    [nJ, 3]     local offsets")
    print(f"    - go:    [nJ, 3]     global offsets")
    print(f"    - qb:    [nJ]        quaternion basis")
    print(f"    - edges: [nJ, 4]     edge information")
    print(f"  Decoded motion fields with aligned time dimension:")
    print(f"    - q:  [T-1, nJ, 6]   joint rotation")
    print(f"    - p:  [T-1, nJ, 3]   joint position")
    print(f"    - r:  [T-1, 4]       root transform")
    print(f"    - pv: [T-1, nJ, 3]   joint velocity")
    print(f"    - qv: [T-1, nJ, 6]   joint angular velocity")
    print(f"    - c:  [T-1, nJ]      contact labels")
    print(f"\ntf file fields:")
    print(f"    - tf: [nJ, 768]      text features from original skeleton file")
    print(f"\nmeta JSON fields:")
    print(f"    - text: dict         text description")
    print(f"    - m_len: int         sequence length after subtracting one frame")
    print(f"    - src_filename: str  encoded data filename")
    print(f"    - is_segment: bool   whether this is a segmented file")
    print(f"    - segment_info: dict segment info if segmented")
    print(f"\nNotes:")
    print(f"  1. pv and qv for the first frame require a previous frame and cannot be computed reliably.")
    print(f"     For consistency, all motion features drop the first frame.")
    print(f"  2. Each file uses its matching original skeleton and tf, matched by encoded filename.")
    print(f"  3. The data structure matches the original training data, excluding pprev.")

if __name__ == '__main__':
    main()
