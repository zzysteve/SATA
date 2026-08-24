import numpy as np
import torch
from os.path import join as pjoin
from torch.utils.data import DataLoader

from data.t2m_dataset import Text2MotionDatasetEvalWName, collate_fn_with_name
from utils.get_opt import get_opt

def DATALoader(
    dataset_name,
    split,
    batch_size,
    w_vectorizer,
    num_workers=0,
    data_root=None,
    meta_dir=None,
    dataset_opt_path="./configs/dataset_opt/t2m_data_opt.txt",
    prediction_stems=None,
    prediction_metadata=None,
    require_complete=True,
    max_samples=None,
    seed=42,
):
    """Loader for eval_sata_to_humanml3d with precise sample name/frame matching."""
    device = torch.device("cpu")
    opt = get_opt(dataset_opt_path, device)

    if dataset_name not in ["t2m", "kit"]:
        raise KeyError(f"Dataset not recognized: {dataset_name}")

    if data_root is not None:
        opt.data_root = data_root
        opt.motion_dir = pjoin(data_root, "new_joint_vecs")
        opt.text_dir = pjoin(data_root, "texts")

    resolved_meta_dir = meta_dir or opt.meta_dir
    mean = np.load(pjoin(resolved_meta_dir, "mean.npy"))
    std = np.load(pjoin(resolved_meta_dir, "std.npy"))
    split_file = pjoin(opt.data_root, f"{split}.txt")

    if prediction_stems is None:
        raise ValueError("prediction_stems must be provided for auditable evaluation")

    dataset = Text2MotionDatasetEvalWName(
        opt,
        mean,
        std,
        split_file,
        w_vectorizer,
        prediction_stems=prediction_stems,
        prediction_metadata=prediction_metadata,
        require_complete=require_complete,
        max_samples=max_samples,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=collate_fn_with_name,
        generator=generator,
    )

    print("Ground Truth Dataset Loading Completed!!!")
    return dataloader
