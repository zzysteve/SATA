import hashlib
import os
import re
import subprocess
import sys
import threading
import time
from typing import Dict, Optional

from config import (
    GEN_DEFAULT_MOTION_FRAMES,
    GEN_MAX_MOTION_FRAMES,
    GEN_MIN_MOTION_FRAMES,
    GEN_DEVICE,
    GEN_GUIDANCE_PARAM,
    GEN_SEED,
    GRADIO_DIR,
    MDM_DIR,
    MDM_HUMAN_MODEL_PATH,
    MOMASK_DIR,
    MOMASK_HUMAN_CHECKPOINTS_DIR,
    MOMASK_HUMAN_NAME,
    MOMASK_HUMAN_RES_NAME,
    OUTPUT_DIR,
    RVQ_COND_SCALE,
    RVQ_TEMPERATURE,
    RVQ_TIME_STEPS,
    RVQ_TOPKR,
    RVQ_UNIT_LENGTH,
    SATA_HUMAN_GEN_EPOCH,
    SATA_HUMAN_RVQ_GEN_EPOCH,
)


_decoder_states: Dict[str, tuple] = {}
_decoder_lock = threading.Lock()


def _python_bin() -> str:
    return os.environ.get("GRADIO_PYTHON", sys.executable)


def _device_index(device_str: str) -> int:
    if not device_str or device_str == "cpu":
        return -1
    if device_str.startswith("cuda:"):
        return int(device_str.split(":", 1)[1])
    if device_str.isdigit():
        return int(device_str)
    return 0


def _slug(text: str, max_len: int = 36) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return value[:max_len] or "prompt"


def _run_subprocess(cmd, cwd: str, log_path: str, extra_pythonpath: Optional[str] = None) -> None:
    env = os.environ.copy()
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
    )

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.write(proc.stdout or "")
        if proc.stderr:
            f.write("\n[stderr]\n")
            f.write(proc.stderr)

    if proc.returncode != 0:
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[-20:]
        raise RuntimeError(
            f"Generation command failed with exit code {proc.returncode}. "
            f"Log: {log_path}\n" + "\n".join(tail)
        )


def _motion_frames_or_default(motion_frames: Optional[int]) -> int:
    if motion_frames is None:
        return GEN_DEFAULT_MOTION_FRAMES
    motion_frames = int(round(float(motion_frames)))
    return min(max(motion_frames, GEN_MIN_MOTION_FRAMES), GEN_MAX_MOTION_FRAMES)


def _motion_seconds_from_frames(motion_frames: int) -> float:
    return motion_frames / 20.0


def _make_run_dir(text: str, generation_type: str, skel_name: str, output_dir: str) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1(f"{generation_type}|{skel_name}|{text}|{time.time()}".encode("utf-8")).hexdigest()[:8]
    run_name = f"{stamp}_{generation_type}_{_slug(skel_name)}_{_slug(text, 24)}_{digest}"
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _generate_vae_latent(text: str, run_dir: str, device_str: str, motion_frames: int) -> str:
    latent_dir = os.path.join(run_dir, "vae_latent")
    log_path = os.path.join(run_dir, "vae_generate.log")
    cmd = [
        _python_bin(),
        os.path.join(MDM_DIR, "sample", "sample_z.py"),
        "--model_path",
        MDM_HUMAN_MODEL_PATH,
        "--text_prompt",
        text,
        "--num_samples",
        "1",
        "--num_repetitions",
        "1",
        "--motion_length",
        str(_motion_seconds_from_frames(motion_frames)),
        "--guidance_param",
        str(GEN_GUIDANCE_PARAM),
        "--output_dir",
        latent_dir,
        "--save_individual",
        "--seed",
        str(GEN_SEED),
        "--device",
        str(_device_index(device_str)),
    ]
    _run_subprocess(cmd, cwd=MDM_DIR, log_path=log_path, extra_pythonpath=MDM_DIR)

    z_path = os.path.join(latent_dir, "individual", "z_0000.npy")
    if not os.path.exists(z_path):
        raise FileNotFoundError(f"VAE latent file was not created: {z_path}")
    return z_path


def _generate_rvq_codes(text: str, run_dir: str, device_str: str, motion_frames: int) -> str:
    code_path = os.path.join(run_dir, "rvq_prediction.pt")
    log_path = os.path.join(run_dir, "rvq_generate.log")
    helper = os.path.join(GRADIO_DIR, "rvq_prompt_predict.py")
    cmd = [
        _python_bin(),
        helper,
        "--momask_dir",
        MOMASK_DIR,
        "--checkpoints_dir",
        MOMASK_HUMAN_CHECKPOINTS_DIR,
        "--name",
        MOMASK_HUMAN_NAME,
        "--res_name",
        MOMASK_HUMAN_RES_NAME,
        "--dataset_name",
        "t2m",
        "--text_prompt",
        text,
        "--output_path",
        code_path,
        "--gpu_id",
        str(_device_index(device_str)),
        "--motion_length",
        str(motion_frames),
        "--unit_length",
        str(RVQ_UNIT_LENGTH),
        "--cond_scale",
        str(RVQ_COND_SCALE),
        "--time_steps",
        str(RVQ_TIME_STEPS),
        "--temperature",
        str(RVQ_TEMPERATURE),
        "--topkr",
        str(RVQ_TOPKR),
        "--seed",
        str(GEN_SEED),
    ]
    _run_subprocess(cmd, cwd=MOMASK_DIR, log_path=log_path, extra_pythonpath=MOMASK_DIR)

    if not os.path.exists(code_path):
        raise FileNotFoundError(f"RVQ code file was not created: {code_path}")
    return code_path


def _decoder_epoch(generation_type: str) -> str:
    if generation_type == "vae":
        return SATA_HUMAN_GEN_EPOCH
    if generation_type == "rvq":
        return SATA_HUMAN_RVQ_GEN_EPOCH
    raise ValueError(f"Unknown generation type: {generation_type}")


def _get_decoder_state(generation_type: str, device_str: str):
    cache_key = f"{generation_type}:{device_str}"
    if cache_key not in _decoder_states:
        with _decoder_lock:
            if cache_key not in _decoder_states:
                from sata.utils.model_loading import load_model_by_type

                model_epoch = _decoder_epoch(generation_type)
                model, cfg, ms_dict = load_model_by_type(generation_type, model_epoch, device_str)
                model = model.to(device_str)
                model.eval()
                _decoder_states[cache_key] = (model, cfg, ms_dict)
    return _decoder_states[cache_key]


def generate_motion_from_text(
    text: str,
    skel_npz_path: str,
    generation_type: str,
    output_dir: Optional[str] = None,
    device_str: str = GEN_DEVICE,
    skel_name: str = "target",
    motion_frames: Optional[int] = None,
) -> str:
    text = text.strip()
    generation_type = generation_type.lower().strip()
    if generation_type not in {"vae", "rvq"}:
        raise ValueError(f"Unsupported generation type: {generation_type}")
    if not text:
        raise ValueError("Text prompt is empty")
    if not os.path.exists(skel_npz_path):
        raise FileNotFoundError(f"Skeleton file not found: {skel_npz_path}")

    motion_frames = _motion_frames_or_default(motion_frames)

    output_dir = output_dir or os.path.join(OUTPUT_DIR, "generation")
    run_dir = _make_run_dir(text, generation_type, skel_name, output_dir)

    if generation_type == "vae":
        latent_or_code_path = _generate_vae_latent(text, run_dir, device_str, motion_frames)
    else:
        latent_or_code_path = _generate_rvq_codes(text, run_dir, device_str, motion_frames)

    from decode_z_sliding import decode_z_skel_to_bvh

    bvh_dir = os.path.join(run_dir, "bvh")
    output_name = f"{generation_type}_{_slug(skel_name)}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}"
    return decode_z_skel_to_bvh(
        z_path=latent_or_code_path,
        skel_path=skel_npz_path,
        model_epoch=_decoder_epoch(generation_type),
        output_dir=bvh_dir,
        output_name=output_name,
        device=device_str,
        model_type=generation_type,
        model_state=_get_decoder_state(generation_type, device_str),
    )
