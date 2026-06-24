from fairmotion.data import bvh
from fairmotion.ops import motion as motion_ops
from transformers import T5Tokenizer, T5EncoderModel
import torch
from .bvh2joint_data import joint_map_dict_animo_v1
import re

# Mapping indices from BVH joints to SMPL format.
# This index list defines which joints to extract from the BVH skeleton and their order.
bvh2smpl_joint_indices = [0, 1, 6, 11, 2, 7, 12, 3, 8, 13, 4, 9, 14, 17, 22, 15, 18, 23, 19, 24, 20, 25]

def motion_to_joint_positions(motion, joint_indices=None, verbose=False, resample_fps=None):
    """
    Extract joint positions from a fairmotion Motion object in the specified index order.
    
    Args:
        motion: fairmotion.core.motion.Motion object
        joint_indices: list of int, joint indices to extract; defaults to bvh2smpl_joint_indices
        verbose: bool, whether to print detailed information
        
    Returns:
        numpy.ndarray: joint position array with shape (T, J, 3)
                       T = frame count, J = len(joint_indices), 3 = (x, y, z)
    """
    if joint_indices is None:
        joint_indices = bvh2smpl_joint_indices
    
    if resample_fps is not None:
        assert type(resample_fps) == int, "resample_fps must be integer"
        motion = motion_ops.resample(motion, resample_fps)
    
    # Get global positions for all joints: (T, num_joints, 3).
    all_positions = motion.positions(local=False)
    
    if verbose:
        print(f"Original BVH joint count: {all_positions.shape[1]}")
        print("BVH joint names:")
        for i, joint in enumerate(motion.skel.joints):
            print(f"  [{i:2d}] {joint.name}")
    
    # Extract joint positions in the specified index order.
    sampled_positions = all_positions[:, joint_indices, :]
    
    if verbose:
        print(f"\nSampled joint count: {sampled_positions.shape[1]}")
        print(f"Output shape: {sampled_positions.shape} (T, J, 3)")
        print("\nSampled joint indices and names:")
        for i, idx in enumerate(joint_indices):
            joint_name = motion.skel.joints[idx].name if idx < len(motion.skel.joints) else "INVALID"
            print(f"  SMPL[{i:2d}] <- BVH[{idx:2d}] {joint_name}")
    
    return sampled_positions


class TextEncoder:
    def __init__(self):
        self.tokenizer = T5Tokenizer.from_pretrained("t5-base")
        self.encoder = T5EncoderModel.from_pretrained("t5-base")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder.to(self.device)
        self.encoder.eval()
    
    def encode(self, text, reduce_mean=True):
        '''Encode the input text into embeddings.
        '''
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.encoder(**inputs)
        if reduce_mean:
            return outputs.last_hidden_state.mean(dim=1)
        return outputs.last_hidden_state


class JointTextProcessor:
    def __init__(self):
        # ==========================================
        # 1. Mode: Clean (tokenize only, remove underscores, keep the original logic)
        # ==========================================
        self.map_clean = {
            "Hips": "Hips", "LowerBack": "Lower Back",
            "Spine": "Spine", "Spine1": "Spine 1", "Spine2": "Spine 2", "Spine3": "Spine 3", "Spine4": "Spine 4",
            "Neck": "Neck", "Neck1": "Neck 1", 
            "Head": "Head", "Head_End": "Head End",
            
            # Left Upper Body
            "LeftDummyShoulder": "Left Dummy Shoulder", "LeftShoulder": "Left Shoulder", 
            "LeftArm": "Left Arm", "LeftForeArm": "Left Fore Arm",
            "LeftHand": "Left Hand", "LeftHand_End": "Left Hand End",
            
            # Left Lower Body
            "LeftHipJoint": "Left Hip Joint", "LeftUpLeg": "Left Up Leg", "LeftLeg": "Left Leg",
            "LeftFoot": "Left Foot", "LeftToeBase": "Left Toe Base", "LeftToeBase_End": "Left Toe Base End",
            "LeftToe": "Left Toe", "LeftToe_End": "Left Toe End",

            # Right Upper Body
            "RightDummyShoulder": "Right Dummy Shoulder", "RightShoulder": "Right Shoulder", 
            "RightArm": "Right Arm", "RightForeArm": "Right Fore Arm",
            "RightHand": "Right Hand", "RightHand_End": "Right Hand End",
            
            # Right Lower Body
            "RightHipJoint": "Right Hip Joint", "RightUpLeg": "Right Up Leg", "RightLeg": "Right Leg",
            "RightFoot": "Right Foot", "RightToeBase": "Right Toe Base", "RightToeBase_End": "Right Toe Base End",
            "RightToe": "Right Toe", "RightToe_End": "Right Toe End"
        }

        # ==========================================
        # 2. Mode: Anatomical (anatomical semantics for CLIP)
        # Core strategy: UpLeg -> Thigh, Leg -> Calf, Shoulder -> Clavicle.
        # ==========================================
        # self.map_anatomical =  # Removed, as it is not modified as descriptive one.
        # {
        #     "Hips": "Pelvis", "LowerBack": "Lower Back",
        #     "Spine": "Lumbar Spine", "Spine1": "Lower Thoracic Spine", 
        #     "Spine2": "Middle Thoracic Spine", "Spine3": "Upper Thoracic Spine", "Spine4": "Upper Chest",
        #     "Neck": "Neck Base", "Neck1": "Upper Neck", 
        #     "Head": "Head", "Head_End": "Head Crown",
            
        #     # Left Upper Body
        #     "LeftDummyShoulder": "Left Scapula",  # Treat Dummy as the scapula or an auxiliary root.
        #     "LeftShoulder": "Left Clavicle",      # Shoulder in 3D skeletons is usually the clavicle.
        #     "LeftArm": "Left Upper Arm", 
        #     "LeftForeArm": "Left Forearm",
        #     "LeftHand": "Left Hand", "LeftHand_End": "Left Fingers",
            
        #     # Left Lower Body
        #     "LeftHipJoint": "Left Hip Joint", 
        #     "LeftUpLeg": "Left Thigh",            # Key semantic correction.
        #     "LeftLeg": "Left Calf",               # Key semantic correction: Leg means lower leg here.
        #     "LeftFoot": "Left Foot", 
        #     "LeftToeBase": "Left Toes",           # ToeBase usually refers to the entire toe region.
        #     "LeftToeBase_End": "Left Toe Tip",
        #     "LeftToe": "Left Big Toe",            # A standalone Toe usually means the big toe or toe bone.
        #     "LeftToe_End": "Left Big Toe Tip",

        #     # Right Upper Body
        #     "RightDummyShoulder": "Right Scapula",
        #     "RightShoulder": "Right Clavicle", 
        #     "RightArm": "Right Upper Arm", 
        #     "RightForeArm": "Right Forearm",
        #     "RightHand": "Right Hand", "RightHand_End": "Right Fingers",
            
        #     # Right Lower Body
        #     "RightHipJoint": "Right Hip Joint", 
        #     "RightUpLeg": "Right Thigh", 
        #     "RightLeg": "Right Calf", 
        #     "RightFoot": "Right Foot", 
        #     "RightToeBase": "Right Toes", 
        #     "RightToeBase_End": "Right Toe Tip",
        #     "RightToe": "Right Big Toe",
        #     "RightToe_End": "Right Big Toe Tip"
        # }

        # ==========================================
        # 3. Mode: Descriptive (structural descriptions recommended for T5/LLM)
        # Core strategy: add definite articles and functional descriptions for more context.
        # ==========================================
        self.map_descriptive = {
            # --- Torso Core ---
            # Hips is the root node; emphasize that it anchors the pelvis region.
            "Hips": "the pelvis and hip root anchor", 
            
            # Separately defined lower back, if present.
            "LowerBack": "a lower back bone segment",
            
            # De-index spine names: regardless of segment index, T5 sees "a spine bone segment".
            "Spine": "a spine bone segment", 
            "Spine1": "a spine bone segment", 
            "Spine2": "a spine bone segment", 
            "Spine3": "a spine bone segment", 
            "Spine4": "a spine bone segment",
            
            # De-index neck names.
            "Neck": "a neck bone segment", 
            "Neck1": "a neck bone segment", 
            
            # Head.
            "Head": "the head", 
            "Head_End": "the head crown tip",
            
            # --- Left Upper Body ---
            "LeftDummyShoulder": "the left shoulder anchor helper",
            
            "LeftShoulder": "the left shoulder clavicle bone",
            "LeftArm": "the left upper arm bone", 
            "LeftForeArm": "the left lower arm forearm bone",
            "LeftHand": "the left hand", 
            "LeftHand_End": "the left hand finger tips",
            
            # --- Left Lower Body ---
            # Hip joint connection point.
            "LeftHipJoint": "the left hip joint connection",
            
            "LeftUpLeg": "the left upper leg thigh bone", 
            "LeftLeg": "the left lower leg calf bone", 
            "LeftFoot": "the left foot", 
            
            "LeftToeBase": "the left toes base joint", 
            "LeftToeBase_End": "the left toes tip",
            "LeftToe": "the left big toe bone",
            "LeftToe_End": "the left big toe tip",

            # --- Right Upper Body ---
            "RightDummyShoulder": "the right shoulder anchor helper",
            "RightShoulder": "the right shoulder clavicle bone",
            "RightArm": "the right upper arm bone", 
            "RightForeArm": "the right lower arm forearm bone",
            "RightHand": "the right hand", 
            "RightHand_End": "the right hand finger tips",
            
            # --- Right Lower Body ---
            "RightHipJoint": "the right hip joint connection",
            "RightUpLeg": "the right upper leg thigh bone", 
            "RightLeg": "the right lower leg calf bone", 
            "RightFoot": "the right foot", 
            
            "RightToeBase": "the right toes base joint", 
            "RightToeBase_End": "the right toes tip",
            "RightToe": "the right big toe bone",
            "RightToe_End": "the right big toe tip"
        }

    def get_text(self, joint_name: str, mode: str = 'anatomical') -> str:
        """
        Get the text representation of a joint for the specified mode.
        
        Args:
            joint_name (str): original joint name, e.g. 'LeftUpLeg'
            mode (str): 'clean', 'anatomical', or 'descriptive'
            
        Returns:
            str: processed text
            
        Raises:
            KeyError: if the joint mapping is missing in the specified mode
        """
        # 1. Select the mapping table.
        mapping = None
        if mode == 'clean':
            mapping = self.map_clean
        elif mode == 'anatomical':
            mapping = self.map_anatomical
        elif mode == 'descriptive':
            mapping = self.map_descriptive
        else:
            raise ValueError("Mode must be one of: 'clean', 'anatomical', 'descriptive'")

        # 2. Get text; if a mode-specific mapping is missing, fail early.
        if joint_name in mapping:
            return mapping[joint_name]
        else:
            # Fallback strategy: for unknown joints, try simple underscore removal.
            raise KeyError(f"Joint '{joint_name}' not found in {mode} mode mapping")

class AnimalJointProcessor:
    def __init__(self):
        # Base component mappings; keys are core terms after removing prefix, suffix, and side markers.
        
        # 1. Clean Mode Map (keep original naming logic and remove underscores)
        self.base_map_clean = {
            "root_joint": "Root", "anus_joint": "Anus", "hips_joint": "Hips",
            "spine1_joint": "Spine 1", "spine2_joint": "Spine 2", 
            "spine3_joint": "Spine 3", "spine_2_joint": "Spine 2 Extra",
            "chest_joint": "Chest",
            "neck0_joint": "Neck 0", "neck1_joint": "Neck 1", "neck2_joint": "Neck 2",
            "neck3_joint": "Neck 3", "neck4_joint": "Neck 4",
            "head_joint": "Head", "jaw_joint": "Jaw",
            "tail1_joint": "Tail 1", "tail2_joint": "Tail 2",
            "clavicle_joint": "Clavicle", "eye_joint": "Eye",
            
            # Forelimbs
            "frontLegUpr_joint": "Front Leg Upper",
            "frontLegUprAllTwist_joint": "Front Leg Upper Twist",
            "frontLegLwr_joint": "Front Leg Lower",
            "frontLegLwrAllTwist_joint": "Front Leg Lower Twist",
            "frontHorselink_joint": "Front Horselink",
            "frontFoot_joint": "Front Foot",
            
            # Hindlimbs
            "rearLegUpr_joint": "Rear Leg Upper",
            "rearLegUprAllTwist_joint": "Rear Leg Upper Twist",
            "rearLegLwr_joint": "Rear Leg Lower",
            "rearLegLwrAllTwist_joint": "Rear Leg Lower Twist",
            "rearHorselink_joint": "Rear Horselink",
            "rearFoot_joint": "Rear Foot"
        }

        # 2. Anatomical Mode Map (convert to anatomical/medical terms, CLIP-friendly)
        self.base_map_anatomical = {
            "root_joint": "Body Center", "anus_joint": "Tail Base Underside", 
            "hips_joint": "Pelvis",
            "spine1_joint": "Lumbar Spine", "spine2_joint": "Thoracic Spine", 
            "spine3_joint": "Ribcage Spine", "spine_2_joint": "Upper Thoracic Spine",
            "chest_joint": "Sternum",
            "neck0_joint": "Neck Base", "neck1_joint": "Lower Neck", "neck2_joint": "Middle Neck",
            "neck3_joint": "Upper Neck", "neck4_joint": "Head Base",
            "head_joint": "Skull", "jaw_joint": "Mandible",
            "tail1_joint": "Tail Root", "tail2_joint": "Tail Middle",
            "clavicle_joint": "Scapula", "eye_joint": "Eyeball",
            
            # Forelimb
            "frontLegUpr_joint": "Upper Foreleg", 
            "frontLegUprAllTwist_joint": "Upper Foreleg Muscles",
            "frontLegLwr_joint": "Forearm", 
            "frontLegLwrAllTwist_joint": "Forearm Muscles",
            "frontHorselink_joint": "Front Pastern", # Pastern for quadrupeds.
            "frontFoot_joint": "Front Hoof",
            
            # Hindlimb
            "rearLegUpr_joint": "Thigh", 
            "rearLegUprAllTwist_joint": "Thigh Muscles",
            "rearLegLwr_joint": "Shin", # or Tibia
            "rearLegLwrAllTwist_joint": "Calf Muscles",
            "rearHorselink_joint": "Rear Pastern",
            "rearFoot_joint": "Rear Hoof"
        }

        # 3. Descriptive Mode Map (natural-language sentences, T5-friendly)
        self.base_map_descriptive = {
            "root_joint": "The center of gravity of the body",
            "anus_joint": "The area beneath the tail base",
            "hips_joint": "The hip and pelvic girdle",
            "spine1_joint": "The lower back spine", 
            "spine2_joint": "The middle spine section", 
            "spine3_joint": "The upper spine near the ribs", 
            "spine_2_joint": "The connection between chest and neck",
            "chest_joint": "The chest bone",
            "neck0_joint": "The base of the neck", 
            "neck1_joint": "The lower section of the neck", 
            "neck2_joint": "The middle section of the neck",
            "neck3_joint": "The upper section of the neck", 
            "neck4_joint": "The top of the neck connecting to the head",
            "head_joint": "The head", 
            "jaw_joint": "The lower jaw",
            "tail1_joint": "The start of the tail", 
            "tail2_joint": "The middle section of the tail",
            "clavicle_joint": "The shoulder blade", 
            "eye_joint": "The eye",
            
            # Forelimbs
            "frontLegUpr_joint": "The upper bone of the front leg",
            "frontLegUprAllTwist_joint": "The twisting muscles of the front upper leg",
            "frontLegLwr_joint": "The lower bone of the front leg",
            "frontLegLwrAllTwist_joint": "The twisting muscles of the front lower leg",
            "frontHorselink_joint": "The ankle joint of the front leg",
            "frontFoot_joint": "The front foot",
            
            # Hindlimbs
            "rearLegUpr_joint": "The rear thigh bone",
            "rearLegUprAllTwist_joint": "The twisting muscles of the rear thigh",
            "rearLegLwr_joint": "The rear shin bone",
            "rearLegLwrAllTwist_joint": "The twisting muscles of the rear shin",
            "rearHorselink_joint": "The ankle joint of the rear leg",
            "rearFoot_joint": "The rear foot"
        }

    def get_text(self, raw_name: str, mode: str = 'descriptive') -> str:
        """
        Process bone names with .L/.R and _End suffixes; supports three modes.
        Parsing order:
        1. Detect and remove _End, setting is_end.
        2. Detect and remove .L/.R, setting side.
        3. Remove the def_c_ or def_ prefix.
        4. Look up the mapping.
        5. Reassemble text, adjusting word order based on is_end and side.
        """
        is_end = False
        side_text = ""
        core_name = raw_name.strip()

        # 1. Handle the _End suffix.
        if core_name.endswith("_End"):
            is_end = True
            core_name = core_name[:-4] # Remove "_End"
        
        # 2. Handle side suffixes (.L / .R).
        if core_name.endswith(".L"):
            side_text = "Left"
            core_name = core_name[:-2]
        elif core_name.endswith(".R"):
            side_text = "Right"
            core_name = core_name[:-2]

        # 3. Handle prefixes; def_c_ takes precedence over def_.
        if core_name.startswith("def_c_"):
            core_name = core_name[6:]
        elif core_name.startswith("def_"):
            core_name = core_name[4:]

        # 4. Get the base mapping.
        mapped_text = ""
        if mode == 'clean':
            if core_name not in self.base_map_clean:
                raise KeyError(f"Joint '{core_name}' not found in clean mode mapping")
            mapped_text = self.base_map_clean.get(core_name, core_name)
        elif mode == 'anatomical':
            if core_name not in self.base_map_anatomical:
                raise KeyError(f"Joint '{core_name}' not found in anatomical mode mapping")
            mapped_text = self.base_map_anatomical.get(core_name, core_name)
        elif mode == 'descriptive':
            if core_name not in self.base_map_descriptive:
                raise KeyError(f"Joint '{core_name}' not found in descriptive mode mapping")
            mapped_text = self.base_map_descriptive.get(core_name, f"The {core_name}")
        else:
            raise ValueError("Mode must be 'clean', 'anatomical', or 'descriptive'")

        # 5. Final assembly, adjusted by mode and flags.
        final_text = mapped_text

        # --- Clean Mode ---
        if mode == 'clean':
            # Format: "Left Front Foot End"
            if side_text:
                final_text = f"{side_text} {final_text}"
            if is_end:
                final_text = f"{final_text} End"

        # --- Anatomical Mode (CLIP) ---
        elif mode == 'anatomical':
            # Format: "Left Front Hoof Tip"; Tip is more natural than End.
            if side_text:
                final_text = f"{side_text} {final_text}"
            if is_end:
                final_text = f"{final_text} Tip"

        # --- Descriptive Mode (T5) ---
        elif mode == 'descriptive':
            # Format: "The tip of the left front foot"
            # Remove the leading "The " from mapped_text for sentence reconstruction.
            content_text = mapped_text
            if content_text.lower().startswith("the "):
                content_text = content_text[4:]
            
            # Build components.
            prefix_part = "The"
            if is_end:
                prefix_part = "The tip of the"
            elif mapped_text.lower().startswith("the "):
                prefix_part = "The" # Keep as-is.
            
            # Combine side.
            if side_text:
                final_text = f"{prefix_part} {side_text.lower()} {content_text}"
            else:
                # If there is no side but there is an End marker, e.g. "The tip of the tail".
                if is_end:
                     final_text = f"{prefix_part} {content_text}"
                else:
                    final_text = mapped_text # Keep the original dictionary description.

        return final_text


class AnimalJointProcessorSimple:
    def __init__(self):
        # Precompile regex rules; order matters, with more specific rules first.
        self.rules = [
            # 1. Torso core with de-indexing strategy.
            (r"spine\d*", "Spine Segment"),   # Treat spine1, spine2, etc. as Spine Segment.
            (r"neck\d*", "Neck Segment"),     # Treat neck0 through neck6 as Neck Segment.
            (r"tail\d*", "Tail Segment"),     # Treat tail1, etc. as Tail Segment.
            
            # 2. Key body-part mappings.
            (r"hips", "Hips Pelvis"),
            (r"root", "Root Joint"),
            (r"chest", "Chest Ribcage"),
            (r"clavicle", "Shoulder Clavicle"),
            (r"anus", "Tail Root"),           # Topologically, anus usually corresponds to the tail root.
            (r"jaw", "Jaw"),
            (r"head", "Head"),
            (r"eye", "Eye"),

            # 3. Limb handling, distinguishing front/rear and upper/lower.
            # Twist bone handling: keep Twist semantics and indicate it is an auxiliary bone.
            (r"front.*Twist", "Front Leg Twist Bone"),
            (r"rear.*Twist", "Rear Leg Twist Bone"),
            
            # Horselink handling: generalize as a leg linkage joint.
            (r"horselink", "Leg Linkage Joint"),

            # Standard limbs.
            (r"frontLegUpr", "Front Upper Leg"),  # Front upper leg / humerus.
            (r"frontLegLwr", "Front Lower Leg"),  # Front lower leg / radius.
            (r"frontFoot", "Front Foot"),
            
            (r"rearLegUpr", "Rear Upper Leg"),    # Rear upper leg / femur.
            (r"rearLegLwr", "Rear Lower Leg"),    # Rear lower leg / tibia.
            (r"rearFoot", "Rear Foot"),
        ]
        self.has_raised_mode_warning = False

    def get_text(self, raw_name: str, mode = None) -> str:
        """
        Convert raw_name, e.g. 'def_c_spine1_joint', to a natural-language description.
        """
        if not self.has_raised_mode_warning and mode is not None:
            print("Warning: AnimalJointProcessorSimple does not support 'mode' parameter. Ignoring it.")
            self.has_raised_mode_warning = True

        # 1. Basic cleanup: remove def_c_ and def_ prefixes and _joint and _End suffixes.
        clean_name = raw_name.replace("def_c_", "").replace("def_", "")
        clean_name = clean_name.replace("_joint", "").replace("_End", " Tip")
        
        # 2. Extract left/right side markers (.L / .R).
        side_prefix = ""
        if ".L" in clean_name:
            side_prefix = "Left "
            clean_name = clean_name.replace(".L", "")
        elif ".R" in clean_name:
            side_prefix = "Right "
            clean_name = clean_name.replace(".R", "")
            
        # 3. Regex-based semantic matching.
        semantic_name = clean_name # Keep the original name by default.
        for pattern, replacement in self.rules:
            if re.search(pattern, clean_name, re.IGNORECASE):
                semantic_name = replacement
                break
        
        # 4. Compose the final description.
        # If this is a Tip (End node), append it at the end.
        is_tip = "Tip" in clean_name
        final_text = f"{side_prefix}{semantic_name}"
        
        if is_tip and "Tip" not in final_text:
            final_text += " Tip"
        
        # 5. To lower case and add 'The'
        final_text = f"The {final_text.lower()}"

        return final_text

class AnimalJointProcessorSimpleFast:
    """
    Fast animal joint name processor that directly looks up a predefined mapping dictionary.
    Faster than AnimalJointProcessorSimple because it avoids regex matching.
    """
    
    def __init__(self):
        # Use the predefined mapping dictionary directly.
        self.joint_map = joint_map_dict_animo_v1
        self.has_raised_mode_warning = False
    
    def get_text(self, raw_name: str, mode = None) -> str:
        """
        Convert the raw joint name to a natural-language description.
        
        Args:
            raw_name: original joint name, e.g. 'def_c_spine1_joint'
            
        Returns:
            str: natural-language description, e.g. 'The spine segment'
            
        Raises:
            KeyError: if the joint name is not in the mapping dictionary
        """
        if not self.has_raised_mode_warning and mode is not None:
            print("Warning: AnimalJointProcessorSimpleFast does not support 'mode' parameter. Ignoring it.")
            self.has_raised_mode_warning = True

        if raw_name not in self.joint_map:
            raise KeyError(f"Joint '{raw_name}' not found in joint_map_dict_animo_v1")
        
        mapped_text = self.joint_map[raw_name]
        # Convert to lowercase and add the 'The' prefix to match AnimalJointProcessorSimple.
        return f"The {mapped_text.lower()}"
    
    def process_safe(self, raw_name: str, default: str = "Unknown Joint") -> str:
        """
        Safe process variant that returns the default value when no mapping is found.
        
        Args:
            raw_name: original joint name
            default: value returned when no mapping is found
            
        Returns:
            str: natural-language description or default value
        """
        if raw_name in self.joint_map:
            return f"The {self.joint_map[raw_name].lower()}"
        return f"The {default.lower()}"
    
    def get_raw_mapping(self, raw_name: str) -> str:
        """
        Get the raw mapping value without adding the 'The' prefix or lowercasing.
        
        Args:
            raw_name: original joint name
            
        Returns:
            str: raw value from the mapping dictionary
        """
        if raw_name not in self.joint_map:
            raise KeyError(f"Joint '{raw_name}' not found in joint_map_dict_animo_v1")
        return self.joint_map[raw_name]