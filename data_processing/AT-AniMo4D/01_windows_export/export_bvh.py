"""Export SATA BVHs from the MS2 and MANIS files prepared with AniMo."""

import os
import sys
import traceback
import zipfile

import bpy

# Update these three paths before running this file in Blender 3.6.23.
input_root = r"D:\path\to\animo_ms2_manis"
output_root = r"D:\path\to\sata_raw_bvh"
path_to_cobra_tools = r"D:\path\to\cobra-tools"

if path_to_cobra_tools not in sys.path:
    sys.path.append(path_to_cobra_tools)

try:
    from plugin import import_manis, import_ms2
except ImportError as e:
    raise ImportError(
        "Could not import cobra-tools. Update path_to_cobra_tools."
    ) from e

def safe_clear_scene():
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for collection in bpy.data.collections:
        if collection.name != "Scene Collection":
            bpy.data.collections.remove(collection)
    for datablock in [bpy.data.meshes, bpy.data.materials, bpy.data.textures, 
                      bpy.data.images, bpy.data.armatures, bpy.data.actions]:
        for item in datablock:
            if not item.users:
                datablock.remove(item)

class SilentReporter:
    def __init__(self):
        self.warning_messages = []
        self.error_messages = []
    def show_info(self, message):
        pass
    def show_warning(self, message):
        print(f"[WARNING] {message}")
        self.warning_messages.append(message)
    def show_error(self, message):
        print(f"[ERROR] {message}")
        self.error_messages.append(message)
    def __call__(self, message_type, message):
        if message_type == {'INFO'}: self.show_info(message)
        elif message_type == {'WARNING'}: self.show_warning(message)
        elif message_type == {'ERROR'}: self.show_error(message)

reporter = SilentReporter()

def load_ms2(filepath: str, use_custom_normals: bool = False, mirror_mesh: bool = False):
    import_ms2.load(reporter=reporter, filepath=filepath)

def load_manis(filepath: str, use_custom_normals: bool = False, mirror_mesh: bool = False):
    import_manis.load(reporter=reporter, filepath=filepath)

def export_bvh_direct(armature_obj, output_path, start_frame, end_frame):
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    try:
        bpy.ops.export_anim.bvh(
            filepath=output_path,
            check_existing=False, 
            filter_glob="*.bvh",
            frame_start=start_frame,
            frame_end=end_frame,
            root_transform_only=False
        )
        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            print(f"[ERROR] BVH export produced no valid file: {output_path}")
            return False
        return True
    except Exception as e:
        traceback.print_exc()
        print(f"[ERROR] BVH Export Failed: {output_path} | {e}")
        return False

def clean_hierarchy_and_setup_rotation(armature_obj):
    """
    Prepare the armature hierarchy for BVH export.

    Promote ``def_c_root_joint`` to the root, remove every bone outside its
    descendant subtree, and create a helper Empty used during baking.
    """
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    
    # Edit the armature hierarchy.
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode='EDIT')
    
    edit_bones = armature_obj.data.edit_bones
    target_name = "def_c_root_joint"
    
    # The expected root is required for the root-only export mode.
    if target_name not in edit_bones:
        print(f"[WARNING] Key bone '{target_name}' not found! Skipping cleanup.")
        bpy.ops.object.mode_set(mode='OBJECT')
        return None

    target_bone = edit_bones[target_name]
    
    # Promote the target bone to the armature root.
    target_bone.parent = None
    
    # Collect bones that are outside the target bone's descendant subtree.
    bones_to_delete = []
    
    for bone in edit_bones:
        if bone.name == target_name:
            continue
            
        # Walk the parent chain to determine whether this is a descendant.
        is_descendant = False
        parent = bone.parent
        while parent:
            if parent.name == target_name:
                is_descendant = True
                break
            parent = parent.parent
        
        if not is_descendant:
            bones_to_delete.append(bone.name)
            
    # Remove bones only after the hierarchy scan is complete.
    for name in bones_to_delete:
        if name in edit_bones:
            edit_bones.remove(edit_bones[name])
    
    bpy.ops.object.mode_set(mode='OBJECT')
    
    # Create a helper Empty without applying an additional axis rotation.
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    rot_helper = bpy.context.active_object
    rot_helper.name = "RotHelper_Z_Up"
    rot_helper.rotation_euler[0] = 0
    
    # Parent the armature while preserving its world transform.
    armature_obj.parent = rot_helper
    armature_obj.matrix_parent_inverse = rot_helper.matrix_world.inverted()
    
    return rot_helper

def bake_animation_and_cleanup(armature_obj, rot_helper, frame_start, frame_end):
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    
    bpy.ops.object.select_all(action='DESELECT')
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.select_all(action='SELECT')
    
    # Visual keying evaluates transforms using the updated hierarchy.
    bpy.ops.nla.bake(
        frame_start=frame_start,
        frame_end=frame_end,
        only_selected=True,
        visual_keying=True,
        clear_constraints=True,
        clear_parents=True,
        use_current_action=True,
        bake_types={'POSE'}
    )
    
    bpy.ops.object.mode_set(mode='OBJECT')
    armature_obj.parent = None
    
    bpy.ops.object.select_all(action='DESELECT')
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    
    if rot_helper:
        bpy.ops.object.select_all(action='DESELECT')
        rot_helper.select_set(True)
        bpy.context.view_layer.objects.active = rot_helper
        bpy.ops.object.delete()

def import_and_export(ms2_path, manis_path, output_dir):
    exported_count = 0
    failed_count = 0
    try:
        ms2_name = os.path.splitext(os.path.basename(ms2_path))[0]
        manis_name = os.path.splitext(os.path.basename(manis_path))[0]
        
        if "aardvark_" in ms2_name:
            if "animationmotionextractedbehaviour" not in manis_name:
                return True, 0
        
        safe_clear_scene()
        load_ms2(ms2_path)
        load_manis(manis_path)
        
        armature = None
        for obj in bpy.context.scene.objects:
            if obj.type == 'ARMATURE':
                armature = obj
                break

        if armature:
            for action in bpy.data.actions:
                if action.id_root == "OBJECT":
                    safe_action_name = action.name.replace("@", "_")
                    
                    if ms2_name[:-1] in safe_action_name:
                        if not armature.animation_data:
                            armature.animation_data_create()
                        armature.animation_data.action = action
                        
                        frame_start = int(action.frame_range[0])
                        frame_end = int(action.frame_range[1])
                        
                        # Keep only def_c_root_joint and its descendants.
                        rot_helper = clean_hierarchy_and_setup_rotation(armature)
                        
                        # A missing target root prevents a valid BVH export.
                        if rot_helper:
                            # Bake the selected Action before export.
                            bake_animation_and_cleanup(armature, rot_helper, frame_start, frame_end)
                            
                            # Export BVH
                            bvh_filename = f"{ms2_name}_{manis_name}_{safe_action_name}.bvh"
                            bvh_path = os.path.join(output_dir, bvh_filename)
                            if export_bvh_direct(armature, bvh_path, frame_start, frame_end):
                                exported_count += 1
                            else:
                                failed_count += 1
                        else:
                            print(f"[ERROR] Skipping export for {safe_action_name} because target bone was missing.")
                            failed_count += 1
                        
                    else:
                        pass 
        else:
            print("[ERROR] No armature found in scene.")
            return False, exported_count

        return failed_count == 0, exported_count
    except Exception as e:
        print(f"[ERROR] Exception in file processing: {str(e)}")
        return False, exported_count

def zip_directory(directory_path, zip_path):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, directory_path)
                zipf.write(file_path, arcname)

def is_valid_bvh_archive(zip_path):
    if not os.path.isfile(zip_path) or os.path.getsize(zip_path) == 0:
        return False
    try:
        with zipfile.ZipFile(zip_path, 'r') as zipf:
            bvh_entries = [
                info for info in zipf.infolist()
                if not info.is_dir()
                and info.filename.lower().endswith('.bvh')
                and info.file_size > 0
            ]
            return bool(bvh_entries) and zipf.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False

os.makedirs(output_root, exist_ok=True)
dir_ls = os.listdir(input_root)
total_dirs = len(dir_ls)

print(f"Start processing {total_dirs} directories (Root-Joint Only Mode)...")

for i, dir_name in enumerate(dir_ls):
    zip_path = os.path.join(output_root, f"{dir_name}.zip")
    input_dir = os.path.join(input_root, dir_name)
    
    if is_valid_bvh_archive(zip_path):
        continue
    elif os.path.exists(zip_path):
        print(f"[WARNING] Existing archive is invalid and will be rebuilt after a successful conversion: {zip_path}")
    
    ms2_file = None
    if os.path.isdir(input_dir):
        for filename in os.listdir(input_dir):
            if filename.endswith(".ms2"):
                ms2_file = os.path.join(input_dir, filename)
                break

    if not ms2_file:
        continue
    else:
        directory_succeeded = True
        exported_count = 0
        files_in_dir = os.listdir(input_dir)
        for filename in files_in_dir:
            if filename.endswith(".manis"):
                manis_path = os.path.join(input_dir, filename)
                output_dir = os.path.join(output_root, dir_name)
                os.makedirs(output_dir, exist_ok=True)
                
                print(f"[{i+1}/{total_dirs}] Processing: {filename}")
                
                manis_succeeded, manis_exported_count = import_and_export(
                    ms2_file,
                    manis_path,
                    output_dir
                )
                directory_succeeded = directory_succeeded and manis_succeeded
                exported_count += manis_exported_count

        if directory_succeeded and exported_count > 0:
            temporary_zip_path = f"{zip_path}.part"
            try:
                if os.path.exists(temporary_zip_path):
                    os.remove(temporary_zip_path)
                zip_directory(output_dir, temporary_zip_path)
                if not is_valid_bvh_archive(temporary_zip_path):
                    raise RuntimeError("The generated archive is empty, corrupt, or contains no valid BVH files.")
                os.replace(temporary_zip_path, zip_path)
            except Exception as e:
                print(f"[ERROR] Archive creation failed for '{dir_name}': {e}")
                if os.path.exists(temporary_zip_path):
                    os.remove(temporary_zip_path)
                print(f"[INFO] Unarchived BVH outputs were retained in: {output_dir}")
                continue

            safe_clear_scene()
            
            for root, dirs, files in os.walk(output_dir, topdown=False):
                for file in files:
                    os.remove(os.path.join(root, file))
                for dir in dirs:
                    os.rmdir(os.path.join(root, dir))
            try:
                os.rmdir(output_dir)
            except Exception:
                pass
        elif not directory_succeeded:
            print(f"[ERROR] Conversion failed for '{dir_name}'. No archive was created and intermediate outputs were retained in: {output_dir}")
        else:
            print(f"[WARNING] No BVH files were exported for '{dir_name}'. No archive was created.")
print("All Done (Root-Joint Only).")
