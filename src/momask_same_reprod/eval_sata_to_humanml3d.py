import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from os.path import join as pjoin
from argparse import ArgumentParser
from glob import glob
from tqdm import tqdm

from utils.get_opt import get_opt
from utils.metrics import (
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_diversity,
    calculate_R_precision_and_matscore,
    calculate_matching_score,
)
from utils.word_vectorizer import WordVectorizer
from data.eval_loader_sata2hml3d import DATALoader

R_PRECISION_POOL_SIZE = 32

def load_runtime_dependencies(sata_src_path):
    if sata_src_path:
        if not os.path.isdir(sata_src_path):
            raise FileNotFoundError(
                f"[Error] --sata_src_path does not exist or is not a directory: {sata_src_path}"
            )
        if sata_src_path not in sys.path:
            sys.path.insert(0, sata_src_path)

    try:
        from sata.utils.joint2humanml import JointToHumanML3D
        from sata.utils.bvh2joint import bvh2smpl_joint_indices, motion_to_joint_positions
        from sata.conversions.same2bvh import (
            load_same_from_npz as load_sata_from_npz,
            same_graph_to_motion_direct as sata_graph_to_motion_direct,
        )
    except Exception as exc:
        raise ImportError(
            "[Error] Failed to import SATA dependencies. "
            "Set --sata_src_path to the SATA src directory."
        ) from exc

    try:
        from models.t2m_eval_wrapper import EvaluatorModelWrapper
    except Exception as exc:
        raise ImportError(
            "[Error] Failed to import EvaluatorModelWrapper. "
            "Check --sata_src_path and the SATA dependencies."
        ) from exc

    return {
        "JointToHumanML3D": JointToHumanML3D,
        "bvh2smpl_joint_indices": bvh2smpl_joint_indices,
        "motion_to_joint_positions": motion_to_joint_positions,
        "load_sata_from_npz": load_sata_from_npz,
        "sata_graph_to_motion_direct": sata_graph_to_motion_direct,
        "EvaluatorModelWrapper": EvaluatorModelWrapper,
    }

class NPZToHumanML3DConverter:
    def __init__(
        self,
        meta_dir,
        humanml3d_joints_dir,
        joint_to_humanml3d_cls,
        joint_indices,
        motion_to_joint_positions_fn,
        load_sata_from_npz_fn,
        sata_graph_to_motion_direct_fn,
    ):
        self.mean = np.load(pjoin(meta_dir, 'mean.npy'))
        self.std = np.load(pjoin(meta_dir, 'std.npy'))
        self.converter = joint_to_humanml3d_cls(
            example_id="000021",
            data_dir=humanml3d_joints_dir
        )
        self.joint_indices = joint_indices
        self.motion_to_joint_positions = motion_to_joint_positions_fn
        self.load_sata_from_npz = load_sata_from_npz_fn
        self.sata_graph_to_motion_direct = sata_graph_to_motion_direct_fn

        print(f"[Info] NPZToHumanML3DConverter initialized")
        print(f"[Info] Mean shape: {self.mean.shape}")
        print(f"[Info] Std shape: {self.std.shape}")
        print(f"[Info] Joint mapping indices: {self.joint_indices}")

    def convert_npz_file(self, npz_path, target_fps=20):
        try:
            sata_graph, num_frames = self.load_sata_from_npz(npz_path, verbose=False, load_tf=False)
            motion, _ = self.sata_graph_to_motion_direct(
                same_graph=sata_graph,
                num_frames=num_frames,
                first_frame_zero=False,
                contact_cleanup=False,
                fps=target_fps,
                verbose=False
            )
            joints_position = self.motion_to_joint_positions(
                motion,
                joint_indices=self.joint_indices,
                resample_fps=target_fps,
                verbose=False
            )
            valid_frames = joints_position.shape[0]
            if valid_frames < 2:
                raise ValueError(
                    f"prediction contains {valid_frames} frame(s), but at least two are required"
                )
            joints_humanml3d = self.converter.convert(joints_position, valid_frames)
            joints_humanml3d = (joints_humanml3d - self.mean) / self.std
            return joints_humanml3d
        except Exception as e:
            raise RuntimeError(f"Failed to convert prediction {npz_path}") from e


def load_prediction_metadata(sata_dir, prediction_stems, metadata_dir=None):
    """Load the conditioning metadata required for every selected prediction."""
    if metadata_dir is None:
        metadata_dir = pjoin(os.path.dirname(os.path.normpath(sata_dir)), 'meta')
    if not os.path.isdir(metadata_dir):
        raise FileNotFoundError(f"Prediction metadata directory not found: {metadata_dir}")

    metadata = {}
    missing = []
    for stem in sorted(prediction_stems):
        metadata_path = pjoin(metadata_dir, f"{stem}.json")
        if not os.path.isfile(metadata_path):
            missing.append(stem)
            continue
        try:
            with open(metadata_path, 'r', encoding='utf-8') as handle:
                metadata[stem] = json.load(handle)
        except Exception as exc:
            raise RuntimeError(f"Failed to read prediction metadata {metadata_path}") from exc

    if missing:
        preview = ', '.join(missing[:10])
        raise FileNotFoundError(
            f"Metadata directory exists but {len(missing)} selected predictions have no JSON: "
            f"{preview}{' ...' if len(missing) > 10 else ''}"
        )
    return metadata, metadata_dir


def calculate_fixed_pool_r_precision(text_embeddings, motion_embeddings):
    """Calculate R-precision over complete, fixed-size candidate pools."""
    if text_embeddings.shape != motion_embeddings.shape:
        raise ValueError(
            "Text and motion embedding arrays must have identical shapes, got "
            f"{text_embeddings.shape} and {motion_embeddings.shape}"
        )
    retrieval_samples = (
        len(text_embeddings) // R_PRECISION_POOL_SIZE * R_PRECISION_POOL_SIZE
    )
    if retrieval_samples == 0:
        return np.full(3, np.nan, dtype=np.float64), 0

    r_precision = np.zeros(3, dtype=np.float64)
    for start in range(0, retrieval_samples, R_PRECISION_POOL_SIZE):
        end = start + R_PRECISION_POOL_SIZE
        group_r_precision, _ = calculate_R_precision_and_matscore(
            text_embeddings[start:end],
            motion_embeddings[start:end],
            top_k=3,
            sum_all=True,
        )
        r_precision += group_r_precision
    return r_precision / retrieval_samples, retrieval_samples

@torch.no_grad()
def evaluate_npz_motions_with_matching(npz_converter, sata_dir, val_loader, eval_wrapper, device, progress=True):
    motion_annotation_list = []
    motion_pred_list = []
    text_annotation_list = []
    text_pred_list = []
    nb_sample = 0
    matching_score_real = 0
    matching_score_pred = 0

    pbar = tqdm(val_loader, desc="Evaluating SATA NPZ Motions", disable=not progress)

    for batch_data in pbar:
        (
            word_embeddings,
            pos_one_hots,
            _caption,
            sent_len,
            pose,
            m_length,
            _token,
            original_names,
            prediction_names,
        ) = batch_data
        actual_bs = m_length.shape[0]
        word_embeddings = word_embeddings.to(device)
        pos_one_hots = pos_one_hots.to(device)
        sent_len = sent_len.to(device)
        pose = pose.to(device).float()
        m_length = m_length.to(device)
        sata_motions_list = []
        sata_lengths_list = []

        for i in range(actual_bs):
            prediction_name = prediction_names[i]
            npz_path = pjoin(sata_dir, f"{prediction_name}.npz")
            if not os.path.isfile(npz_path):
                raise FileNotFoundError(
                    f"Prediction disappeared after preflight: {npz_path} "
                    f"(GT {original_names[i]})"
                )
            sata_motion = npz_converter.convert_npz_file(npz_path)
            sata_motions_list.append(sata_motion)
            sata_lengths_list.append(sata_motion.shape[0])

        max_length = max(sata_lengths_list)
        padded_sata_motions = []
        for sata_motion in sata_motions_list:
            length, feature_dim = sata_motion.shape
            if length < max_length:
                padding = np.zeros((max_length - length, feature_dim), dtype=sata_motion.dtype)
                sata_motion = np.concatenate([sata_motion, padding], axis=0)
            padded_sata_motions.append(sata_motion)
        sata_motions = torch.from_numpy(np.stack(padded_sata_motions, axis=0)).float().to(device)
        sata_m_lengths = torch.tensor(sata_lengths_list, dtype=torch.long, device=device)

        et_gt, em_gt = eval_wrapper.get_co_embeddings(
            word_embeddings, pos_one_hots, sent_len, pose, m_length
        )
        et_sata, em_sata = eval_wrapper.get_co_embeddings(
            word_embeddings, pos_one_hots, sent_len, sata_motions, sata_m_lengths
        )

        motion_annotation_list.append(em_gt)
        motion_pred_list.append(em_sata)
        text_annotation_list.append(et_gt)
        text_pred_list.append(et_sata)
        gt_text_np = et_gt.cpu().numpy()
        gt_motion_np = em_gt.cpu().numpy()
        pred_text_np = et_sata.cpu().numpy()
        pred_motion_np = em_sata.cpu().numpy()
        matching_score_real += calculate_matching_score(
            gt_text_np, gt_motion_np, sum_all=True
        )
        matching_score_pred += calculate_matching_score(
            pred_text_np, pred_motion_np, sum_all=True
        )

        nb_sample += actual_bs
        pbar.set_postfix({'samples': nb_sample})

    if nb_sample == 0:
        raise ValueError("No samples were evaluated")
    motion_annotation_np = torch.cat(motion_annotation_list, dim=0).cpu().numpy()
    motion_pred_np = torch.cat(motion_pred_list, dim=0).cpu().numpy()
    text_annotation_np = torch.cat(text_annotation_list, dim=0).cpu().numpy()
    text_pred_np = torch.cat(text_pred_list, dim=0).cpu().numpy()

    gt_mu, gt_cov = calculate_activation_statistics(motion_annotation_np)
    pred_mu, pred_cov = calculate_activation_statistics(motion_pred_np)

    if nb_sample < 2:
        raise ValueError("At least two successfully evaluated samples are required for FID")
    diversity_times = min(300, nb_sample - 1)
    diversity_real = calculate_diversity(motion_annotation_np, diversity_times)
    diversity_pred = calculate_diversity(motion_pred_np, diversity_times)

    R_precision_real, retrieval_samples = calculate_fixed_pool_r_precision(
        text_annotation_np, motion_annotation_np
    )
    R_precision, pred_retrieval_samples = calculate_fixed_pool_r_precision(
        text_pred_np, motion_pred_np
    )
    if pred_retrieval_samples != retrieval_samples:
        raise RuntimeError("GT and prediction retrieval sample counts differ")

    matching_score_real = matching_score_real / nb_sample
    matching_score_pred = matching_score_pred / nb_sample

    fid = calculate_frechet_distance(gt_mu, gt_cov, pred_mu, pred_cov)

    results = {
        'fid': fid,
        'diversity_real': diversity_real,
        'diversity_pred': diversity_pred,
        'R_precision_real': R_precision_real,
        'R_precision': R_precision,
        'matching_score_real': matching_score_real,
        'matching_score_pred': matching_score_pred,
        'nb_sample': nb_sample,
        'retrieval_samples': retrieval_samples,
    }

    return results

def infer_output_dir(sata_dir):
    norm = os.path.normpath(sata_dir)
    parts = norm.split(os.sep)
    if "gen_dec" in parts:
        idx = parts.index("gen_dec")
        suffix = parts[idx + 1:]
        if suffix and suffix[-1] == "processed":
            suffix = suffix[:-1]
        root = os.sep.join(parts[:idx])
        return pjoin(root, "gen_eval", *suffix)
    return "./eval_sata_results"

def main():
    parser = ArgumentParser(description="Evaluate SATA NPZ motions against HumanML3D.")
    parser.add_argument("--sata_dir", type=str, required=True,
                        help="Directory containing SATA NPZ files.")
    parser.add_argument("--sata_src_path", type=str, default="..",
                        help="Path to the SATA src directory.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed.")
    parser.add_argument("--file_pattern", type=str, default="*.npz",
                        help="Input file pattern.")
    parser.add_argument("--meta_dir", type=str, default="./checkpoints/t2m/evaluator_meta/meta",
                        help="Evaluator metadata directory.")
    parser.add_argument("--dataset_opt_path", type=str, default="./configs/dataset_opt/t2m_data_opt.txt",
                        help="HumanML3D dataset option path.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory. Inferred from --sata_dir by default.")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size.")
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device ID. Use -1 for CPU.")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum selected NPZ files and evaluation records.")
    parser.add_argument("--split", type=str, default="test_noHA12",
                        choices=['val_noHA12', 'test_noHA12'],
                        help="HumanML3D split name without .txt.")
    parser.add_argument("--data_root", type=str, default="./dataset/HumanML3D",
                        help="HumanML3D data root.")
    parser.add_argument("--humanml3d_joints_dir", type=str, default=None,
                        help="HumanML3D joints directory. Defaults to <data_root>/new_joints.")
    parser.add_argument("--glove_dir", type=str, default="./glove",
                        help="GloVe directory.")
    parser.add_argument("--prediction_meta_dir", type=str, default=None,
                        help="Prediction metadata directory. Defaults to the meta sibling of --sata_dir.")

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch_size must be positive")
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max_samples must be positive")

    if args.output_dir is None:
        args.output_dir = infer_output_dir(args.sata_dir)
    if args.humanml3d_joints_dir is None:
        args.humanml3d_joints_dir = pjoin(args.data_root, "new_joints")

    runtime_deps = load_runtime_dependencies(args.sata_src_path)
    EvaluatorModelWrapper = runtime_deps["EvaluatorModelWrapper"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"[Info] Random seed set to: {args.seed}")
    if args.device != -1 and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device -1 for CPU evaluation")
    device = torch.device("cpu" if args.device == -1 else f"cuda:{args.device}")
    print(f"[Info] Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[Info] Output directory: {args.output_dir}")
    print("\n[Step 1] Loading SATA NPZ files...")
    npz_pattern = pjoin(args.sata_dir, args.file_pattern)
    npz_paths = sorted(glob(npz_pattern))

    if len(npz_paths) == 0:
        raise FileNotFoundError(f"No NPZ files found in {npz_pattern}")

    if args.max_samples is not None:
        npz_paths = npz_paths[:args.max_samples]

    prediction_stems = [Path(path).stem for path in npz_paths]
    if len(prediction_stems) != len(set(prediction_stems)):
        raise ValueError("Selected NPZ files contain duplicate filename stems")
    prediction_metadata, resolved_meta_dir = load_prediction_metadata(
        args.sata_dir,
        prediction_stems,
        args.prediction_meta_dir,
    )
    print(f"[Info] Selected {len(npz_paths)} NPZ files")
    print(f"[Info] Loaded prediction metadata from {resolved_meta_dir}")
    print("\n[Step 2] Initializing SATA to HumanML3D converter...")
    npz_converter = NPZToHumanML3DConverter(
        meta_dir=args.meta_dir,
        humanml3d_joints_dir=args.humanml3d_joints_dir,
        joint_to_humanml3d_cls=runtime_deps["JointToHumanML3D"],
        joint_indices=runtime_deps["bvh2smpl_joint_indices"],
        motion_to_joint_positions_fn=runtime_deps["motion_to_joint_positions"],
        load_sata_from_npz_fn=runtime_deps["load_sata_from_npz"],
        sata_graph_to_motion_direct_fn=runtime_deps["sata_graph_to_motion_direct"],
    )
    print("\n[Step 3] Loading HumanML3D validation dataset...")
    wrapper_opt = get_opt(args.dataset_opt_path, device)
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)
    print("[Info] Loading word vectorizer...")
    w_vectorizer = WordVectorizer(args.glove_dir, 'our_vab')
    val_loader = DATALoader(
        't2m',
        args.split,
        args.batch_size,
        w_vectorizer,
        data_root=args.data_root,
        meta_dir=args.meta_dir,
        dataset_opt_path=args.dataset_opt_path,
        prediction_stems=prediction_stems,
        prediction_metadata=prediction_metadata,
        require_complete=(args.file_pattern == "*.npz" and args.max_samples is None),
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(f"[Info] HumanML3D val dataset: {len(val_loader.dataset)} samples")
    print("\n[Step 4] Running evaluation with precise SATA NPZ matching...")
    print("="*70)

    results = evaluate_npz_motions_with_matching(
        npz_converter=npz_converter,
        sata_dir=args.sata_dir,
        val_loader=val_loader,
        eval_wrapper=eval_wrapper,
        device=device,
        progress=True
    )

    if results is not None:
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        print(f"Number of samples evaluated: {results['nb_sample']}")
        print(
            "Coverage: "
            f"{len(val_loader.dataset)} selected / "
            f"{val_loader.dataset.total_logical_records} logical records; "
            f"{len(val_loader.dataset.unused_prediction_stems)} selected NPZ files unused"
        )
        print(f"\nFID (GT vs SATA): {results['fid']:.4f}")
        print(f"\nDiversity:")
        print(f"  GT Motion: {results['diversity_real']:.4f}")
        print(f"  SATA Motion: {results['diversity_pred']:.4f}")
        print(f"\nR_precision (GT):")
        print(
            f"  Retrieval samples (fixed pool={R_PRECISION_POOL_SIZE}): "
            f"{results['retrieval_samples']}"
        )
        print(f"  Top1: {results['R_precision_real'][0]:.4f}")
        print(f"  Top2: {results['R_precision_real'][1]:.4f}")
        print(f"  Top3: {results['R_precision_real'][2]:.4f}")
        print(f"\nR_precision (SATA):")
        print(f"  Top1: {results['R_precision'][0]:.4f}")
        print(f"  Top2: {results['R_precision'][1]:.4f}")
        print(f"  Top3: {results['R_precision'][2]:.4f}")
        print(f"\nMatching Score:")
        print(f"  GT Motion: {results['matching_score_real']:.4f}")
        print(f"  SATA Motion: {results['matching_score_pred']:.4f}")
        print("="*70)
        output_file = pjoin(args.output_dir, "evaluation_results.txt")
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("SATA to HumanML3D Evaluation Results (With Precise Matching)\n")
            f.write("="*70 + "\n")
            f.write(f"SATA NPZ Directory: {args.sata_dir}\n")
            f.write(f"Input file pattern: {args.file_pattern}\n")
            f.write(f"Selected NPZ files: {len(npz_paths)}\n")
            f.write(f"Prediction metadata directory: {resolved_meta_dir}\n")
            f.write(
                f"Logical evaluation records: {val_loader.dataset.total_logical_records}\n"
            )
            f.write(
                f"Records matching selected NPZ files before limit: "
                f"{val_loader.dataset.matched_records_before_limit}\n"
            )
            f.write(
                f"Logical records outside selection: "
                f"{len(val_loader.dataset.missing_records)}\n"
            )
            f.write(
                f"Selected NPZ files unused by evaluation: "
                f"{len(val_loader.dataset.unused_prediction_stems)}\n"
            )
            f.write(f"Number of samples: {results['nb_sample']}\n")
            f.write(f"Retrieval pool size: {R_PRECISION_POOL_SIZE}\n")
            f.write(f"Retrieval samples: {results['retrieval_samples']}\n")
            f.write(f"\nFID (GT vs SATA): {results['fid']:.4f}\n")
            f.write(f"\nDiversity:\n")
            f.write(f"  GT Motion: {results['diversity_real']:.4f}\n")
            f.write(f"  SATA Motion: {results['diversity_pred']:.4f}\n")
            f.write(f"\nR_precision (GT):\n")
            f.write(f"  Top1: {results['R_precision_real'][0]:.4f}\n")
            f.write(f"  Top2: {results['R_precision_real'][1]:.4f}\n")
            f.write(f"  Top3: {results['R_precision_real'][2]:.4f}\n")
            f.write(f"\nR_precision (SATA):\n")
            f.write(f"  Top1: {results['R_precision'][0]:.4f}\n")
            f.write(f"  Top2: {results['R_precision'][1]:.4f}\n")
            f.write(f"  Top3: {results['R_precision'][2]:.4f}\n")
            f.write(f"\nMatching Score:\n")
            f.write(f"  GT Motion: {results['matching_score_real']:.4f}\n")
            f.write(f"  SATA Motion: {results['matching_score_pred']:.4f}\n")
            f.write("="*70 + "\n")

        print(f"\n[Info] Results saved to: {output_file}")

    print("\n[Info] Evaluation completed!")

if __name__ == "__main__":
    main()
