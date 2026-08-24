"""Create X-axis mirrored BVH motions without changing the skeleton."""
import os
import argparse
import numpy as np
from tqdm import tqdm
from fairmotion.data import bvh
from fairmotion.ops import conversions, math

DATA_DIR = ""


def build_left_right_joint_map(skel):
    """Map every recognized left joint index to its right counterpart."""
    joint_names = [joint.name for joint in skel.joints]
    joint_swap_map = {}
    
    left_prefixes = ['Left', 'L_', 'left', 'l_']
    right_prefixes = ['Right', 'R_', 'right', 'r_']
    
    for i, name in enumerate(joint_names):
        is_left = False
        is_right = False
        base_name = None
        
        for prefix in left_prefixes:
            if name.startswith(prefix):
                is_left = True
                base_name = name[len(prefix):]
                break
        
        if not is_left:
            for prefix in right_prefixes:
                if name.startswith(prefix):
                    is_right = True
                    base_name = name[len(prefix):]
                    break
        
        if is_left and base_name:
            for prefix in right_prefixes:
                right_name = prefix + base_name
                if right_name in joint_names:
                    right_idx = skel.get_index_joint(right_name)
                    joint_swap_map[i] = right_idx
                    joint_swap_map[right_idx] = i
                    break
        
        elif is_right and base_name:
            for prefix in left_prefixes:
                left_name = prefix + base_name
                if left_name in joint_names:
                    left_idx = skel.get_index_joint(left_name)
                    joint_swap_map[i] = left_idx
                    joint_swap_map[left_idx] = i
                    break
    
    return joint_swap_map


def mirror_motion(motion):
    """Mirror a motion across X and swap left/right joint transforms in place."""
    S = np.diag([-1.0, 1.0, 1.0])
    
    joint_swap_map = build_left_right_joint_map(motion.skel)
    
    num_joints = len(motion.skel.joints)
    
    for pose in motion.poses:
        root_T = pose.get_root_transform()
        R_root, p_root = conversions.T2Rp(root_T)
        
        p_root_mirrored = S @ p_root
        
        R_root_mirrored = S @ R_root @ S
        
        new_root_T = conversions.Rp2T(R_root_mirrored, p_root_mirrored)
        pose.set_root_transform(new_root_T, local=False)
        
        joint_transforms = {}
        for i, joint in enumerate(motion.skel.joints):
            if joint == motion.skel.root_joint:
                continue
            
            local_T = pose.get_transform(i, local=True)
            R_local, p_local = conversions.T2Rp(local_T)
            
            R_local_mirrored = S @ R_local @ S
            
            p_local_mirrored = S @ p_local
            
            joint_transforms[i] = (R_local_mirrored, p_local_mirrored)
        
        processed_pairs = set()
        
        for i, joint in enumerate(motion.skel.joints):
            if joint == motion.skel.root_joint:
                continue
            
            if i in joint_swap_map:
                swap_idx = joint_swap_map[i]
                
                pair_key = tuple(sorted([i, swap_idx]))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)
                
                R_i, p_i = joint_transforms[i]
                R_swap, p_swap = joint_transforms[swap_idx]
                
                new_local_T_i = conversions.Rp2T(R_swap, p_swap)
                new_local_T_swap = conversions.Rp2T(R_i, p_i)
                
                pose.set_transform(i, new_local_T_i, local=True)
                pose.set_transform(swap_idx, new_local_T_swap, local=True)
            else:
                R_mirrored, p_mirrored = joint_transforms[i]
                new_local_T = conversions.Rp2T(R_mirrored, p_mirrored)
                pose.set_transform(i, new_local_T, local=True)
    
    return motion


def process_bvh_files_wopair(
    input_dir_path,
    output_dir_path,
    input_dataset_name,
    output_dataset_name,
):
    """Recursively copy each BVH and create an M-prefixed mirror."""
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
    
    for in_motion_full_path in tqdm(bvh_files, desc="Mirroring BVHs"):
        if os.path.islink(in_motion_full_path):
            print(f"WARNING: skipping symbolic link: {in_motion_full_path}")
            skipped_count += 1
            continue
        
        rel_path = os.path.relpath(in_motion_full_path, input_dir_path)
        
        out_original_full_path = os.path.join(output_dir_path, rel_path)
        
        rel_dir = os.path.dirname(rel_path)
        filename = os.path.basename(rel_path)
        mirrored_filename = f"M{filename}"
        mirrored_rel_path = os.path.join(rel_dir, mirrored_filename) if rel_dir else mirrored_filename
        out_mirrored_full_path = os.path.join(output_dir_path, mirrored_rel_path)
        
        if os.path.exists(out_original_full_path) and os.path.exists(out_mirrored_full_path):
            skipped_count += 1
            continue
        
        try:
            motion = bvh.load(
                in_motion_full_path, ignore_root_skel=True, ee_as_joint=True
            )
            
            out_save_dir = os.path.dirname(out_original_full_path)
            if not os.path.exists(out_save_dir):
                os.makedirs(out_save_dir)
            
            if not os.path.exists(out_original_full_path):
                bvh.save(motion, out_original_full_path)
            
            if not os.path.exists(out_mirrored_full_path):
                import copy
                mirrored_motion = copy.deepcopy(motion)
                mirrored_motion = mirror_motion(mirrored_motion)
                bvh.save(mirrored_motion, out_mirrored_full_path)
            
            processed_count += 1
            
        except Exception as e:
            print(f"ERROR processing {in_motion_full_path}: {e}")
            import traceback
            traceback.print_exc()
            error_count += 1
            continue
    
    print("\nMirroring complete")
    print(f"  processed: {processed_count}")
    print(f"  skipped: {skipped_count}")
    print(f"  errors: {error_count}")


def process_bvh_files_with_pair(
    input_dir_path,
    output_dir_path,
    input_dataset_name,
    output_dataset_name,
    append_log=False,
):
    """Mirror every BVH referenced by pair.txt and duplicate the pair rows."""
    input_pair_path = os.path.join(input_dir_path, "pair.txt")

    if not os.path.exists(output_dir_path):
        os.makedirs(output_dir_path)
    output_pair_path = os.path.join(output_dir_path, "pair.txt")

    valid_cnt = 0
    
    with open(input_pair_path, "r") as file:
        lines = file.readlines()
    
    with open(output_pair_path, "a" if append_log else "w") as output_file:
        for line in tqdm(lines, desc="Mirroring BVHs"):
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
            mirrored_paths = []
            for input_relpath, output_relpath in zip(input_relpaths, output_relpaths):
                in_motion_full_path = os.path.join(DATA_DIR, input_relpath)
                out_save_full_path = os.path.join(DATA_DIR, output_relpath)
                
                rel_dir = os.path.dirname(output_relpath)
                filename = os.path.basename(output_relpath)
                mirrored_filename = f"M{filename}"
                mirrored_relpath = os.path.join(rel_dir, mirrored_filename) if rel_dir else mirrored_filename
                out_mirrored_full_path = os.path.join(DATA_DIR, mirrored_relpath)
                
                if os.path.exists(out_save_full_path) and os.path.exists(out_mirrored_full_path):
                    processed_paths.append(output_relpath)
                    mirrored_paths.append(mirrored_relpath)
                    continue
                
                valid_cnt += 1

                try:
                    motion = bvh.load(
                        in_motion_full_path, ignore_root_skel=True, ee_as_joint=True
                    )
                    
                    out_save_dir = os.path.dirname(out_save_full_path)
                    if not os.path.exists(out_save_dir):
                        os.makedirs(out_save_dir)
                    
                    if not os.path.exists(out_save_full_path):
                        bvh.save(motion, out_save_full_path)
                        processed_paths.append(output_relpath)
                    
                    if not os.path.exists(out_mirrored_full_path):
                        import copy
                        mirrored_motion = copy.deepcopy(motion)
                        mirrored_motion = mirror_motion(mirrored_motion)
                        bvh.save(mirrored_motion, out_mirrored_full_path)
                        mirrored_paths.append(mirrored_relpath)
                    else:
                        mirrored_paths.append(mirrored_relpath)
                    
                except Exception as e:
                    print(f"ERROR processing {in_motion_full_path}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if len(processed_paths) == 2:
                output_file.write(f"{batch_i}, {skel_i}, {processed_paths[0]}, {processed_paths[1]}\n")
            if len(mirrored_paths) == 2:
                output_file.write(f"{batch_i}, {skel_i}, {mirrored_paths[0]}, {mirrored_paths[1]}\n")
    
    print("\nMirroring complete")
    print(f"  processed: {valid_cnt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create X-axis mirrored BVHs.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--data",
        type=str,
        default="sample",
        help="Input dataset name, for example AT-HumanML3D_mobu_val_faceZ.",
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
    output_dataset_name = f"{input_dataset_name}_mirror"
    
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
    print("Each source produces an original copy and an M-prefixed mirror.\n")
    
    if args.wopair:
        process_bvh_files_wopair(in_path, out_path, input_dataset_name, output_dataset_name)
    else:
        process_bvh_files_with_pair(in_path, out_path, input_dataset_name, output_dataset_name, args.append_log)
    
    print("\nDone")
