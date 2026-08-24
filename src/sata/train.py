import argparse, sys, yaml, gc, shutil
from tqdm import tqdm
import numpy as np
from functools import partial
from IPython import embed
import time

from sata.mypath import *
from sata.utils import file_io, tensor_utils, network_utils
from sata.mydataset import PairedDataset, get_paired_data_loader
from sata.mymodel import Model, VQ_Model, out_post_fwd
from sata.skel_pose_graph import SkelPoseGraph
from sata.loss import compute_loss
from sata.metric import compute_metric
from sata.vae_loss import KL_Loss

def load_trainer(load_cfg, model, optimizer, scheduler, device, log_path):
    if (load_cfg is None) or (load_cfg["dir"] is None):
        return 0

    load_dir, load_epoch = load_cfg["dir"], load_cfg["epoch"]
    load_model_name = (
        "last_model.pt" if load_epoch is None else "model_{}.pt".format(load_epoch)
    )
    load_abs_dir = os.path.join(RESULT_DIR, load_dir)
    load_path = os.path.join(load_abs_dir, load_model_name)

    saved = torch.load(load_path, map_location=device)

    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    if "scheduler" in saved and scheduler:
        scheduler.load_state_dict(saved["scheduler"])
    epoch_cnt = saved["epoch"]

    prev_log_path = os.path.join(load_abs_dir, "logs")
    if not os.path.samefile(prev_log_path, log_path):
        import shutil

        shutil.rmtree(log_path)
        shutil.copytree(prev_log_path, log_path)
    print("continue training from epoch {} at {}".format(epoch_cnt, prev_log_path))

    return epoch_cnt + 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--cfg", type=str, default="mycfg")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    cfg = file_io.load_cfg(args.cfg)

    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tensor_utils.set_device(args.device)
    np.set_printoptions(precision=5, suppress=True)
    torch.set_printoptions(precision=5, sci_mode=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_cfg = cfg["train"]
    if "copy_orig_contact" in cfg["train"]:
        PairedDataset.copy_orig_contact = cfg["train"]["copy_orig_contact"]

    data_dir = os.path.join(DATA_DIR, cfg["train_data"]["dir"])
    dl = get_paired_data_loader(
        data_dir,
        train_cfg["batch_size"],
        train_cfg["consq_n"],
        shuffle=True,
        mask_option=cfg["train_data"]["mask"],
        device=args.device,
        num_workers=train_cfg.get("num_workers", 0),
    )

    is_vq_model = "VQ" in cfg["model"]
    model_cls = VQ_Model if is_vq_model else Model
    model = model_cls(cfg["model"], cfg["representation"]).to(device=args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
    scheduler = network_utils.get_scheduler(optimizer, train_cfg["lr_schedule"], train_cfg["epoch_num"])

    from torch.utils.tensorboard import SummaryWriter

    save_dir = os.path.join(RESULT_DIR, args.exp)
    log_path = os.path.join(save_dir, "logs")
    writer = SummaryWriter(log_path)

    with open(os.path.join(log_path, "para.txt"), "w") as para_file:
        para_file.write("time: {}\n".format(time.asctime()))
        para_file.write(" ".join(sys.argv))
        para_file.write("\n")
        conda_name = os.environ.get("CONDA_DEFAULT_ENV", "N/A")
        para_file.write("conda: {}\n".format(conda_name))
        para_file.write("pwd: {}\n".format(os.getcwd()))
        para_file.write("git hash: {}\n".format(os.popen("git rev-parse HEAD").read().strip()))

    with open(os.path.join(save_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)
    print("SAVE DIR:", save_dir)
    print("LOG DIR:", log_path)

    shutil.copyfile(
        os.path.join(data_dir, "ms_dict.pt"), os.path.join(save_dir, "ms_dict.pt")
    )
    ms_dict = torch.load(os.path.join(data_dir, "ms_dict.pt"))

    SkelPoseGraph.skel_cfg = cfg["representation"]["skel"]
    SkelPoseGraph.pose_cfg = cfg["representation"]["pose"]
    SkelPoseGraph.ms_dict = ms_dict

    epoch_init = 0
    if "load" in train_cfg:
        epoch_init = load_trainer(
            train_cfg["load"], model, optimizer, scheduler, args.device, log_path
        )

    if "vae_kl" in train_cfg and train_cfg["vae_kl"]["kl_weight"] > 0:
        vae_kl_cfg = train_cfg["vae_kl"]
        kl_criterion = KL_Loss(
            kl_weight=vae_kl_cfg["kl_weight"],
            nll_loss_type=vae_kl_cfg["nll_loss_type"],
        ).to(device=args.device)

    print("======================= READY TO TRAIN ===================== ")
    print(f"Starting from epoch {epoch_init}, training until epoch {train_cfg['epoch_num']}")

    model.train()
    for epoch_cnt in tqdm(range(epoch_init, train_cfg["epoch_num"])):
        loss_names = list(train_cfg["loss"].keys()) + ["total"]
        if is_vq_model:
            loss_names += ["commit", "perplexity"]
        epoch_loss = {loss: 0 for loss in loss_names}
        epoch_metric = {metric: 0 for metric in train_cfg["metric"]}
        for bi, (src_batch, tgt_batch) in enumerate(dl):
            optimizer.zero_grad()
            src_batch = src_batch.to(args.device, non_blocking=True)
            tgt_batch = tgt_batch.to(args.device, non_blocking=True)

            try:
                if is_vq_model:
                    z, hatD, commit_loss, perplexity = model(
                        src_batch, tgt_batch, consq_n=train_cfg["consq_n"]
                    )
                    out = {"hatD": hatD, "z": z}
                else:
                    z, hatD = model(
                        src_batch, tgt_batch, consq_n=train_cfg["consq_n"]
                    )
                    z_posterior = model.encode(
                        tgt_batch, consq_n=train_cfg["consq_n"]
                    )
                    z_tgt = z_posterior.sample().squeeze(1)
                    out = {"hatD": hatD, "z": z, "z_tgt": z_tgt}

                out, gt = out_post_fwd(
                    out,
                    tgt_batch,
                    ms_dict,
                    cfg["representation"]["out"],
                    train_cfg["consq_n"],
                )
                loss = compute_loss(train_cfg["loss"], out, gt)
                metric = compute_metric(train_cfg["metric"], out, gt)

                if is_vq_model:
                    loss["commit"] = commit_loss
                    loss["perplexity"] = perplexity
                    loss["total"] += train_cfg["commit_weight"] * commit_loss
                elif "vae_kl" in train_cfg:
                    kl_loss, kl_log = kl_criterion(
                        inputs=None,
                        reconstructions=None,
                        posteriors=z_posterior,
                        split="train",
                    )
                    loss["total"] += kl_loss
                    for k, v in kl_log.items():
                        loss[k] = v
                        if k not in epoch_loss:
                            epoch_loss[k] = 0

                loss["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), train_cfg["grad_max_norm"]
                )
                optimizer.step()

                for k, v in loss.items():
                    epoch_loss[k] += tensor_utils.cdn(v)
                for k, v in metric.items():
                    epoch_metric[k] += tensor_utils.cdn(v)

                del src_batch, tgt_batch, out, loss, metric
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"\n[WARNING] CUDA OOM at batch {bi} epoch {epoch_cnt}, skipping this batch...")
                    print(f"Batch size might be too large for current sequence lengths")
                    if 'src_batch' in locals(): del src_batch
                    if 'tgt_batch' in locals(): del tgt_batch
                    if 'out' in locals(): del out
                    if 'gt' in locals(): del gt
                    if 'loss' in locals(): del loss
                    if 'metric' in locals(): del metric
                    if 'z' in locals(): del z
                    if 'hatD' in locals(): del hatD
                    if 'z_posterior' in locals(): del z_posterior
                    if 'z_tgt' in locals(): del z_tgt
                    torch.cuda.empty_cache()
                    optimizer.zero_grad()
                    continue
                else:
                    raise e

        for k, v in epoch_loss.items():
            writer.add_scalar("loss/" + k, v / len(dl), epoch_cnt)
        for k, v in epoch_metric.items():
            writer.add_scalar("metric/" + k, v / len(dl), epoch_cnt)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch_cnt)

        if (epoch_cnt % train_cfg["save_per"] == 0) or (
            epoch_cnt + 1 == train_cfg["epoch_num"]
        ):
            save_state = {
                "epoch": epoch_cnt,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            torch.save(
                save_state, os.path.join(save_dir, "model_{}.pt".format(epoch_cnt))
            )
            torch.save(save_state, os.path.join(save_dir, "last_model.pt"))
            print("save done: ", epoch_cnt)

        if scheduler is not None:
            scheduler.step()
        gc.collect()
        torch.cuda.empty_cache()
