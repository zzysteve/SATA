"""Align BVH motions to face +Z while preserving the first-frame T-pose."""
import os
import argparse
import numpy as np
from tqdm import tqdm
from fairmotion.data import bvh
from fairmotion.ops import motion as motion_ops

DATA_DIR = ""


def align_motion_first_frame_to_z_plus(motion):
    """Rotate frames 1..N so that frame 1 faces +Z; leave frame 0 unchanged."""
    
    if len(motion.poses) < 2:
        print("WARNING: motion has fewer than two frames; skipping alignment")
        return motion
    
    second_pose = motion.poses[1]
    facing_T = second_pose.get_root_facing_transform_byRoot(use_height=False)
    
    current_forward = facing_T[:3, :3] @ np.array([0, 0, 1])
    
    current_angle = np.arctan2(current_forward[0], current_forward[2])
    
    rotation_angle = -current_angle
    
    rot_y = np.array([
        [np.cos(rotation_angle), 0, np.sin(rotation_angle), 0],
        [0, 1, 0, 0],
        [-np.sin(rotation_angle), 0, np.cos(rotation_angle), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    
    poses_to_transform = motion.poses[1:]
    motion_ops.transform_poses(poses_to_transform, rot_y, local=False)
    
    return motion


def process_bvh_files_wopair(
    input_dir_path,
    output_dir_path,
    input_dataset_name,
    output_dataset_name,
):
    """Recursively align BVHs without using a pair file."""
    print("WARNING: --wopair skips symbolic links.")
    
    if not os.path.exists(output_dir_path):
        os.makedirs(output_dir_path)
    
    bvh_files = []
    for root, dirs, files in os.walk(input_dir_path):
        for file in files:
            if file.endswith('.bvh'):
                full_path = os.path.join(root, file)
                bvh_files.append(full_path)
    
    print(f"Found {len(bvh_files)} BVH files")
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    for in_motion_full_path in tqdm(bvh_files, desc="Aligning BVH orientation"):
        if os.path.islink(in_motion_full_path):
            print(f"WARNING: skipping symbolic link: {in_motion_full_path}")
            skipped_count += 1
            continue
        
        rel_path = os.path.relpath(in_motion_full_path, input_dir_path)
        
        out_save_full_path = os.path.join(output_dir_path, rel_path)
        
        if os.path.exists(out_save_full_path):
            skipped_count += 1
            continue
        
        try:
            motion = bvh.load(
                in_motion_full_path, ignore_root_skel=True, ee_as_joint=True
            )
            
            motion = align_motion_first_frame_to_z_plus(motion)
            
            out_save_dir = os.path.dirname(out_save_full_path)
            if not os.path.exists(out_save_dir):
                os.makedirs(out_save_dir)
            
            bvh.save(motion, out_save_full_path)
            
            processed_count += 1
            
        except Exception as e:
            print(f"ERROR processing {in_motion_full_path}: {e}")
            error_count += 1
            continue
    
    print("\nAlignment complete")
    print(f"  processed: {processed_count}")
    print(f"  skipped: {skipped_count}")
    print(f"  errors: {error_count}")


def process_bvh_files_to_z_plus(
    input_dir_path,
    output_dir_path,
    input_dataset_name,
    output_dataset_name,
    append_log=False,
):
    """Align every BVH referenced by pair.txt and rewrite dataset paths."""
    input_pair_path = os.path.join(input_dir_path, "pair.txt")

    if not os.path.exists(output_dir_path):
        os.makedirs(output_dir_path)
    output_pair_path = os.path.join(output_dir_path, "pair.txt")

    valid_cnt = 0
    
    with open(input_pair_path, "r") as file:
        lines = file.readlines()
    
    with open(output_pair_path, "a" if append_log else "w") as output_file:
        for line in tqdm(lines, desc="Aligning BVH orientation"):
            words = line.rstrip().split(", ")
            
            if len(words) < 4:
                print(f"WARNING: skipping malformed pair row: {line.strip()}")
                continue

            batch_i, skel_i, relpath_a, relpath_b = words

            def fix_dataset_path(relpath):
                relpath = relpath.replace("\\", "/")
                parts = relpath.split('/')
                if len(parts) > 0:
                    old_dataset = parts[0]
                    if old_dataset == input_dataset_name:
                        parts[0] = output_dataset_name
                        return '/'.join(parts)
                return relpath
            
            relpath_a = fix_dataset_path(relpath_a)
            relpath_b = fix_dataset_path(relpath_b)
            
            output_relpaths = [relpath_a, relpath_b]
            
            def get_input_relpath(output_relpath):
                parts = output_relpath.split('/')
                if len(parts) > 0 and parts[0] == output_dataset_name:
                    parts[0] = input_dataset_name
                    return '/'.join(parts)
                return output_relpath
            
            input_relpaths = [get_input_relpath(rp) for rp in output_relpaths]
            
            sanity_check = [
                os.path.exists(os.path.join(DATA_DIR, relpath_i))
                for relpath_i in input_relpaths
            ]
            if not all(sanity_check):
                for rp, sc in zip(input_relpaths, sanity_check):
                    if not sc:
                        print(f"ERROR: file does not exist: {os.path.join(DATA_DIR, rp)}")
                continue

            processed_paths = []
            for input_relpath, output_relpath in zip(input_relpaths, output_relpaths):
                in_motion_full_path = os.path.join(DATA_DIR, input_relpath)
                out_save_full_path = os.path.join(DATA_DIR, output_relpath)
                
                if os.path.exists(out_save_full_path):
                    processed_paths.append(output_relpath)
                    continue
                
                valid_cnt += 1

                try:
                    motion = bvh.load(
                        in_motion_full_path, ignore_root_skel=True, ee_as_joint=True
                    )
                    
                    motion = align_motion_first_frame_to_z_plus(motion)
                    
                    out_save_dir = os.path.dirname(out_save_full_path)
                    if not os.path.exists(out_save_dir):
                        os.makedirs(out_save_dir)
                    
                    bvh.save(motion, out_save_full_path)
                    
                    processed_paths.append(output_relpath)
                    
                except Exception as e:
                    print(f"ERROR processing {in_motion_full_path}: {e}")
                    continue

            if len(processed_paths) == 2:
                output_file.write(f"{batch_i}, {skel_i}, {processed_paths[0]}, {processed_paths[1]}\n")
    
    print("\nAlignment complete")
    print(f"  processed: {valid_cnt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align BVH motions to face +Z.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--data",
        type=str,
        default="sample",
        help="Input dataset name, for example AT-HumanML3D_mobu_val.",
    )
    parser.add_argument(
        "--append_log",
        action="store_true",
        help="Append to an existing output pair file.",
    )
    parser.add_argument(
        "--wopair",
        action="store_true",
        help="Recursively process BVHs without pair.txt.",
    )
    args = parser.parse_args()
    DATA_DIR = os.path.abspath(args.data_root)

    input_dataset_name = args.data
    output_dataset_name = f"{input_dataset_name}_faceZ"
    
    in_path = os.path.join(DATA_DIR, input_dataset_name, "motion", "bvh")
    out_path = os.path.join(DATA_DIR, output_dataset_name, "motion", "bvh")

    if not os.path.exists(in_path):
        print(f"ERROR: input path does not exist: {in_path}")
        exit(1)

    print(f"input dataset: {input_dataset_name}")
    print(f"output dataset: {output_dataset_name}")
    print(f"input path: {in_path}")
    print(f"output path: {out_path}")
    print(f"mode: {'recursive without pair.txt' if args.wopair else 'pair.txt'}")
    print("The first-frame T-pose is preserved.\n")
    
    if args.wopair:
        process_bvh_files_wopair(in_path, out_path, input_dataset_name, output_dataset_name)
    else:
        process_bvh_files_to_z_plus(in_path, out_path, input_dataset_name, output_dataset_name, args.append_log)
    
    print("\nDone")
