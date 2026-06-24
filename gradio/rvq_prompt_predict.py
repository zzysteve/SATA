import argparse
import os
import sys
from types import SimpleNamespace


def parse_args():
    parser = argparse.ArgumentParser(description="Generate one pre-encoded RVQ code stream from text.")
    parser.add_argument("--momask_dir", required=True)
    parser.add_argument("--checkpoints_dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--res_name", required=True)
    parser.add_argument("--dataset_name", default="t2m")
    parser.add_argument("--text_prompt", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--motion_length", type=int, default=120)
    parser.add_argument("--unit_length", type=int, default=1)
    parser.add_argument("--cond_scale", type=float, default=4.0)
    parser.add_argument("--time_steps", type=int, default=18)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--topkr", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--gumbel_sample", action="store_true")
    parser.add_argument("--force_mask", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    sys.path.insert(0, args.momask_dir)
    os.chdir(args.momask_dir)

    import torch
    from os.path import join as pjoin

    from predict_preenc import load_mask_trans_model, load_res_model
    from utils.fixseed import fixseed
    from utils.get_opt import get_opt

    fixseed(args.seed)

    if args.gpu_id != -1:
        torch.cuda.set_device(args.gpu_id)
    device = torch.device("cpu" if args.gpu_id == -1 else f"cuda:{args.gpu_id}")

    opt = SimpleNamespace(
        checkpoints_dir=args.checkpoints_dir,
        dataset_name=args.dataset_name,
        name=args.name,
        res_name=args.res_name,
        which_epoch="latest",
        device=device,
        cond_scale=args.cond_scale,
        time_steps=args.time_steps,
        temperature=args.temperature,
        topkr=args.topkr,
        gumbel_sample=args.gumbel_sample,
        force_mask=args.force_mask,
    )

    model_opt = get_opt(
        pjoin(args.checkpoints_dir, args.dataset_name, args.name, "opt.txt"),
        device=device,
    )
    res_opt = get_opt(
        pjoin(args.checkpoints_dir, args.dataset_name, args.res_name, "opt.txt"),
        device=device,
    )

    if not hasattr(model_opt, "num_quantizers"):
        model_opt.num_quantizers = 6
    if not hasattr(model_opt, "num_tokens"):
        model_opt.num_tokens = 512
    if not hasattr(model_opt, "code_dim"):
        model_opt.code_dim = 256

    t2m_transformer = load_mask_trans_model(opt, model_opt)
    t2m_transformer.eval()
    t2m_transformer.to(device)

    res_transformer = load_res_model(opt, model_opt, res_opt)
    res_transformer.eval()
    res_transformer.to(device)

    unit_length = max(1, int(args.unit_length))
    token_len = max(1, int(args.motion_length) // unit_length)
    max_token_len = getattr(model_opt, "max_motion_length", 196) // unit_length
    token_len = min(token_len, max_token_len)

    caption = args.text_prompt.strip()
    m_lens = torch.tensor([token_len], device=device, dtype=torch.long)

    with torch.no_grad():
        mids = t2m_transformer.generate(
            conds=[caption],
            m_lens=m_lens,
            timesteps=args.time_steps,
            cond_scale=args.cond_scale,
            temperature=args.temperature,
            topk_filter_thres=args.topkr,
            gsample=args.gumbel_sample,
            force_mask=args.force_mask,
        )
        pred_ids = res_transformer.generate(
            motion_ids=mids,
            conds=[caption],
            m_lens=m_lens,
            temperature=1.0,
            cond_scale=args.cond_scale,
        )

    idx_pred = pred_ids[0, :token_len].detach().cpu().long()
    output = {
        "idx_pred": idx_pred,
        "text": {
            "caption": caption,
            "tokens": [],
            "start_time": 0.0,
            "end_time": 0.0,
        },
        "m_len": int(token_len * unit_length),
    }

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    torch.save(output, args.output_path)
    print(f"Saved RVQ prediction to: {args.output_path}")
    print(f"idx_pred shape: {tuple(idx_pred.shape)}")


if __name__ == "__main__":
    main()
