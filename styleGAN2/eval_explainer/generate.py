import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data import XrayDataset, list_images, load_image
from ..losses import ClassifierKL
from .counterfactual import blackbox_prob, load_explainer, resolve_target_idx
from .visualize import DEFAULT_LEVELS, progressive_counterfactuals, save_grid_png

GROUPS = {
    "neg": lambda s: s < 0.2,
    "mild": lambda s: (s >= 0.4) & (s <= 0.6),
    "pos": lambda s: s > 0.8,
    "any": lambda s: s >= 0.0,
}


def main(argv=None):
    p = argparse.ArgumentParser(description="Sinh và vẽ ảnh phản thực tiến triển cho hệ thống StyleGAN2 + DualHeadGradientAgent.")
    p.add_argument("--agent-ckpt", default=None, help="Checkpoint DualHeadGradientAgent (bỏ trống nếu dùng --direct-blackbox)")
    p.add_argument("--data", required=True, help="Thư mục ảnh hoặc file .csv")
    p.add_argument("--sg2-ckpt", default=None, help="Ghi đè checkpoint StyleGAN2+Encoder")
    p.add_argument("--blackbox-ckpt", default=None, help="Ghi đè checkpoint hộp đen (mặc định lấy từ agent.pt)")
    p.add_argument("--mode", default="bernoulli", choices=["bernoulli", "softmax"], help="Chế độ đầu ra của hộp đen khi không dùng agent.pt")
    p.add_argument("--direct-blackbox", action="store_true", help="Tối ưu trực tiếp bằng gradient của blackbox(G(s)) thay vì qua Agent")
    p.add_argument("--target", default="Cardiomegaly", help="Tên nhãn hoặc index mục tiêu")
    p.add_argument("--group", choices=list(GROUPS), default="any", help="Nhóm ảnh theo xác suất dự đoán")
    p.add_argument("--n", type=int, default=8, help="Số lượng ảnh phản thực cần vẽ")
    p.add_argument("--ncols", type=int, default=12, help="Số cột ảnh (12 = 1 hàng, 6 = 2 hàng, 4 = 3 hàng)")
    p.add_argument("--csv-path-col", default="path")
    p.add_argument("--csv-filter", default=None)
    p.add_argument("--csv-root", default="")
    p.add_argument("--steps", type=int, default=50, help="Số bước tối ưu trong StyleSpace")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--min-res", type=int, default=32, help="Khóa các tầng có độ phân giải < min_res")
    p.add_argument("--l1-weight", type=float, default=0.01)
    p.add_argument("--l2-weight", type=float, default=0.01)
    p.add_argument("--preserve-other-weight", type=float, default=0.1)
    p.add_argument("--noise-mode", default="const", choices=["const", "random"])
    p.add_argument("--early-stop-tol", type=float, default=0.02, help="Ngưỡng dừng sớm khi |p - target_prob| < tol (<= 0 để tắt)")
    p.add_argument("--calibrate-every", type=int, default=0, help="Hiệu chuẩn offset bằng blackbox (forward) mỗi N bước (0 = tắt)")
    p.add_argument("--max-delta", type=float, default=None, help="Chặn |delta| mỗi tọa độ (nên khớp --max-delta lúc train agent)")
    p.add_argument("--selection-mode", default="per_level", choices=["per_level", "2pole_bb", "2pole_agent"], help="per_level: tối ưu trực tiếp từ s0 tới từng mốc c; 2pole_bb / 2pole_agent: chọn trên 2 cực")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--out-dir", default="vis_explainer")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)

    G, E, agent, mode, sg2_args, saved_bb = load_explainer(
        a.agent_ckpt, device, sg2_ckpt=a.sg2_ckpt, use_ema=not a.no_ema, mode=a.mode
    )
    blackbox_ckpt = a.blackbox_ckpt or saved_bb
    if not blackbox_ckpt:
        raise ValueError("Cần truyền --blackbox-ckpt vì checkpoint Agent không lưu đường dẫn hộp đen.")

    img_res = sg2_args.get("img_res", 256)
    img_channels = sg2_args.get("img_channels", 1)
    blackbox = ClassifierKL(blackbox_ckpt, mode=mode).to(device).eval()
    target_idx = resolve_target_idx(a.target, blackbox.net.classifier.out_features)

    files = list_images(a.data, a.csv_path_col, a.csv_filter, a.csv_root)
    if a.group != "any":
        dl = DataLoader(XrayDataset(files, img_res, img_channels), batch_size=32, shuffle=False)
        with torch.no_grad():
            scores = torch.cat([blackbox_prob(blackbox, x.to(device), target_idx).cpu() for x in dl]).numpy()
        files = [f for f, s in zip(files, scores) if GROUPS[a.group](s)]

    rng = random.Random(a.seed)
    if len(files) > a.n:
        files = rng.sample(files, a.n)
    if not files:
        raise RuntimeError(f"Không có ảnh nào thuộc nhóm '{a.group}'.")

    opt_cfg = dict(
        steps=a.steps,
        lr=a.lr,
        min_res=a.min_res,
        l1_weight=a.l1_weight,
        l2_weight=a.l2_weight,
        preserve_other_weight=a.preserve_other_weight,
        noise_mode=a.noise_mode,
        direct_blackbox=a.direct_blackbox,
        early_stop_tol=a.early_stop_tol,
        calibrate_every=a.calibrate_every,
        max_delta=a.max_delta,
    )

    rows = []
    for i, path in enumerate(files):
        x_m11 = load_image(path, res=img_res, channels=img_channels)[None].to(device)
        xcs01, preds, fx = progressive_counterfactuals(
            G, E, agent, blackbox, x_m11, target_idx=target_idx, mode=mode, levels=DEFAULT_LEVELS,
            opt_cfg=opt_cfg, selection_mode=a.selection_mode,
        )
        x01 = (x_m11[0] + 1.0) * 0.5
        out = os.path.join(a.out_dir, f"{str(a.target).replace(' ', '_')}_{i:03d}.png")
        save_grid_png(out, x01, xcs01[0], preds[0], fx[0].item(), levels=DEFAULT_LEVELS, ncols=a.ncols)
        rows.append({
            "path": path,
            "out": out,
            "f_x": fx[0].item(),
            **{f"f_xc_c{c:.2f}": preds[0, j].item() for j, c in enumerate(DEFAULT_LEVELS)},
        })
        print("Đã lưu", out, flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "predictions.csv"), index=False)


if __name__ == "__main__":
    main()
