import os
import sys
import torch
import numpy as np
import random
from os.path import join as pjoin
from tqdm import tqdm
import argparse
from pathlib import Path

from sata.t2mdataset import SequenceDataset
from sata.skel_pose_graph import SkelPoseGraph
from sata.utils.fixseed import fixseed

def parse_args():
    parser = argparse.ArgumentParser(description='Encode motion data into latent codes')
    parser.add_argument('--model_type', type=str, required=True, choices=['vae', 'rvq'],
                        help='Model type: vae or rvq (required)')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Data directory path')
    parser.add_argument('--enc_model_epoch', type=str, required=True,
                        help='Encoder checkpoint name')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device id; use -1 for CPU')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for encoded data. If omitted, it is inferred from data_dir and enc_model_epoch')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--data_split', type=str, default='train_noHA12',
                        choices=['train_noHA12', 'val_noHA12', 'test_noHA12'],
                        help='Dataset split')
    parser.add_argument('--window_size', type=int, default=64,
                        help='Sliding window size in frames')
    parser.add_argument('--overlap', type=int, default=16,
                        help='Overlap size between neighboring windows')
    return parser.parse_args()

def infer_output_dir(data_dir, enc_model_epoch):
    data_path = Path(data_dir)
    parts = data_path.parts
    if "motion" in parts:
        motion_idx = parts.index("motion")
        dataset_name = parts[motion_idx - 1]
    else:
        dataset_name = data_path.name

    model_name = enc_model_epoch.split("/")[0]
    repo_dir = Path(__file__).resolve().parents[2]
    return str(repo_dir / "processed_data_for_gen" / "gen_enc" / model_name / dataset_name)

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

def extract_window_from_sequence(src_graphs, start_frame, window_size, total_frames):
    end_frame = min(start_frame + window_size, total_frames)
    actual_window_size = end_frame - start_frame
    window_graphs = src_graphs[start_frame:end_frame]
    return window_graphs, actual_window_size

def process_with_sliding_window_vae(model, src_graphs, total_frames, window_size, overlap, device):
    from torch_geometric.data import Batch

    stride = window_size - overlap

    if total_frames <= window_size:
        num_windows = 1
    else:
        num_windows = (total_frames - window_size + stride - 1) // stride + 1

    mean_parts = []
    logvar_parts = []
    sample_parts = []

    for window_idx in range(num_windows):
        start_frame = window_idx * stride

        if start_frame >= total_frames:
            break

        window_graphs, window_frames = extract_window_from_sequence(
            src_graphs, start_frame, window_size, total_frames
        )

        src_window = Batch.from_data_list(window_graphs).to(device)

        with torch.no_grad():
            z_posterior = model.encode(src_window, window_frames)

            mean_win = z_posterior.mean.squeeze(1)
            logvar_win = z_posterior.logvar.squeeze(1)
            sample_win = z_posterior.sample().squeeze(1)

        if window_idx == 0:
            keep_start_idx = 0
            keep_end_idx = window_frames
        else:
            keep_start_idx = overlap
            keep_end_idx = window_frames

        mean_keep = mean_win[keep_start_idx:keep_end_idx]
        logvar_keep = logvar_win[keep_start_idx:keep_end_idx]
        sample_keep = sample_win[keep_start_idx:keep_end_idx]

        mean_parts.append(mean_keep.cpu())
        logvar_parts.append(logvar_keep.cpu())
        sample_parts.append(sample_keep.cpu())

        del src_window, z_posterior, mean_win, logvar_win, sample_win

    if len(mean_parts) == 0:
        return None, None, None

    mean_full = torch.cat(mean_parts, dim=0)
    logvar_full = torch.cat(logvar_parts, dim=0)
    sample_full = torch.cat(sample_parts, dim=0)

    return mean_full, logvar_full, sample_full

def process_with_sliding_window_rvq(model, src_graphs, total_frames, window_size, overlap, device):
    from torch_geometric.data import Batch

    stride = window_size - overlap

    if total_frames <= window_size:
        num_windows = 1
    else:
        num_windows = (total_frames - window_size + stride - 1) // stride + 1

    code_idx_parts = []
    all_codes_parts = []

    for window_idx in range(num_windows):
        start_frame = window_idx * stride

        if start_frame >= total_frames:
            break

        window_graphs, window_frames = extract_window_from_sequence(
            src_graphs, start_frame, window_size, total_frames
        )

        src_window = Batch.from_data_list(window_graphs).to(device)

        with torch.no_grad():
            code_idx_win, all_codes_win, _ = model.encode_with_codes(src_window, window_frames)

        if window_idx == 0:
            keep_start_idx = 0
            keep_end_idx = window_frames
        else:
            keep_start_idx = overlap
            keep_end_idx = window_frames

        code_idx_keep = code_idx_win[keep_start_idx:keep_end_idx]
        all_codes_keep = all_codes_win[keep_start_idx:keep_end_idx]

        code_idx_parts.append(code_idx_keep.cpu())
        all_codes_parts.append(all_codes_keep.cpu())

        del src_window, code_idx_win, all_codes_win

    if len(code_idx_parts) == 0:
        return None, None

    code_idx_full = torch.cat(code_idx_parts, dim=0)
    all_codes_full = torch.cat(all_codes_parts, dim=0)

    return code_idx_full, all_codes_full

def save_encoded_data(encoded_data, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(encoded_data, output_path)

def main():
    args = parse_args()
    output_dir = args.output_dir or infer_output_dir(args.data_dir, args.enc_model_epoch)

    print("="*80)
    print("Unified encoding preprocessing with sliding windows")
    print("="*80)
    print(f"Model type: {args.model_type.upper()}")
    print(f"Model: {args.enc_model_epoch}")
    print(f"Data dir: {args.data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Window size: {args.window_size}")
    print(f"Overlap: {args.overlap}")
    print(f"Stride: {args.window_size - args.overlap}")
    print("="*80)

    fixseed(args.seed)

    device = torch.device("cpu" if args.device == -1 else f"cuda:{args.device}")
    print(f"\nDevice: {device}")

    model, cfg, ms_dict = load_model_by_type(args.model_type, args.enc_model_epoch, device)
    model = model.to(device)
    model.eval()

    ms_dict = SkelPoseGraph.ms_dict

    data_dir = args.data_dir
    text_dir = os.path.join(data_dir, "../motion_texts")

    print(f"\nData dir: {data_dir}")
    print(f"Text dir: {text_dir}")

    if not os.path.exists(text_dir):
        print(f"Error: text directory does not exist: {text_dir}")
        sys.exit(1)

    print("\nCreating dataset...")
    dataset = SequenceDataset(text_dir=text_dir, seq_length=None)
    dataset.load_data_dir_pairs(data_dir)
    print(f"Dataset loaded with {len(dataset)} motion sequences")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output dir: {output_dir}")

    config_info = {
        'model_type': args.model_type,
        'enc_model_epoch': args.enc_model_epoch,
        'data_dir': data_dir,
        'text_dir': text_dir,
        'device': str(device),
        'data_split': args.data_split,
        'window_size': args.window_size,
        'overlap': args.overlap,
    }
    torch.save(config_info, pjoin(output_dir, 'preprocess_config.pt'))
    print("Config saved")

    print("\nStarting encoding...")
    sample_idx = 0

    filename_to_encoded = {}

    with torch.no_grad():
        for mi in tqdm(range(len(dataset)), desc="Encoding"):
            src_ri = 0
            tgt_ri = 0

            fi = dataset.mi_ri_2_fi[mi][src_ri]
            src_filepath = dataset.filepaths[fi]

            basename = os.path.basename(src_filepath)
            filename = Path(basename).stem
            if filename.endswith('.bvh'):
                filename = filename[:-4]

            src_graphs, _, text_list, m_len = dataset[mi, src_ri, tgt_ri]

            if args.model_type == "vae":
                mean, logvar, sample = process_with_sliding_window_vae(
                    model, src_graphs, m_len, args.window_size, args.overlap, device
                )

                if mean is None:
                    print(f"\nSkip: sequence {filename} length is {m_len}，cannot produce a valid window")
                    continue

                if mean.shape[0] != m_len:
                    print(f"\nWarning: sequence {filename} encoded length ({mean.shape[0]}) does not match original length ({m_len}) ")

            elif args.model_type == "rvq":
                code_idx, all_codes = process_with_sliding_window_rvq(
                    model, src_graphs, m_len, args.window_size, args.overlap, device
                )

                if code_idx is None:
                    print(f"\nSkip: sequence {filename} length is {m_len}，cannot produce a valid window")
                    continue

                if code_idx.shape[0] != m_len:
                    print(f"\nWarning: sequence {filename} encoded length ({code_idx.shape[0]}) does not match original length ({m_len}) ")

            full_motion_texts = []
            split_texts = []

            for text_dict in text_list:
                start_time = text_dict.get('start_time', 0.0)
                end_time = text_dict.get('end_time', 0.0)

                if np.isnan(start_time):
                    start_time = 0.0
                if np.isnan(end_time):
                    end_time = 0.0

                if start_time == 0.0 and end_time == 0.0:
                    full_motion_texts.append(text_dict)
                else:
                    split_texts.append(text_dict)

            if split_texts:
                for split_idx, text_dict in enumerate(split_texts):
                    start_time = text_dict.get('start_time', 0.0)
                    end_time = text_dict.get('end_time', 0.0)

                    if np.isnan(start_time):
                        start_time = 0.0
                    if np.isnan(end_time):
                        end_time = 0.0

                    start_frame = int(start_time * 20)
                    end_frame = int(end_time * 20)

                    if args.model_type == "vae":
                        max_frames = mean.shape[0]
                    else:
                        max_frames = code_idx.shape[0]

                    start_frame = max(0, min(start_frame, max_frames))
                    end_frame = max(start_frame, min(end_frame, max_frames))

                    segment_len = end_frame - start_frame
                    if segment_len < 40 or segment_len >= 200:
                        continue

                    segment_filename = f"{filename}_{split_idx}"

                    if args.model_type == "vae":
                        segment_mean = mean[start_frame:end_frame]
                        segment_logvar = logvar[start_frame:end_frame]
                        segment_sample = sample[start_frame:end_frame]

                        segment_data = {
                            'mean': segment_mean,
                            'logvar': segment_logvar,
                            'sample': segment_sample,
                            'text': text_dict,
                            'm_len': segment_len,
                            'src_filepath': src_filepath,
                            'is_segment': True,
                            'segment_info': {
                                'start_frame': start_frame,
                                'end_frame': end_frame,
                                'start_time': start_time,
                                'end_time': end_time,
                            }
                        }
                    else:
                        segment_code_idx = code_idx[start_frame:end_frame]
                        segment_all_codes = all_codes[start_frame:end_frame]

                        segment_data = {
                            'code_idx': segment_code_idx,
                            'all_codes': segment_all_codes,
                            'text': text_dict,
                            'm_len': segment_len,
                            'src_filepath': src_filepath,
                            'is_segment': True,
                            'segment_info': {
                                'start_frame': start_frame,
                                'end_frame': end_frame,
                                'start_time': start_time,
                                'end_time': end_time,
                            }
                        }

                    output_path = pjoin(output_dir, f'{segment_filename}.pt')
                    save_encoded_data(segment_data, output_path)
                    filename_to_encoded[segment_filename] = output_path
                    sample_idx += 1

            if full_motion_texts:
                selected_text = random.choice(full_motion_texts)

                if args.model_type == "vae":
                    sample_data = {
                        'mean': mean,
                        'logvar': logvar,
                        'sample': sample,
                        'text': selected_text,
                        'm_len': m_len,
                        'src_filepath': src_filepath,
                        'is_segment': False,
                    }
                else:
                    sample_data = {
                        'code_idx': code_idx,
                        'all_codes': all_codes,
                        'text': selected_text,
                        'm_len': m_len,
                        'src_filepath': src_filepath,
                        'is_segment': False,
                    }

                output_path = pjoin(output_dir, f'{filename}.pt')
                save_encoded_data(sample_data, output_path)
                filename_to_encoded[filename] = output_path
                sample_idx += 1

            if sample_idx % 100 == 0 and sample_idx > 0:
                print(f"Processed {sample_idx} samples")

    print(f"\nPreprocessing complete. Total processed: {sample_idx} samples")
    print(f"Encoded data saved to: {output_dir}")

    meta_info = {
        'total_samples': sample_idx,
        'config': config_info,
        'filename_to_encoded': filename_to_encoded,
    }
    torch.save(meta_info, pjoin(output_dir, 'meta_info.pt'))
    print("Metadata saved")
    print("="*80)

if __name__ == '__main__':
    main()
