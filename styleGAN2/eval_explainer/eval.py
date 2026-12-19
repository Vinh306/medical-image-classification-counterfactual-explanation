import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import XrayDataset, list_images
from ..eval import build_fid_net, fid_from_features, inception_features
from ..losses import ClassifierKL
from .counterfactual import blackbox_prob, generate_counterfactual, load_explainer, resolve_target_idx


def _run_group(
    files,
    target_prob,
    G,
    E,
    agent,
    blackbox,
    fid_net,
    target_idx,
    mode,
    opt_cfg,
    img_res,
    img_channels,
    bs,
    workers,
    tau,
    device,
):
    ds = XrayDataset(files, res=img_res, channels=img_channels)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)
    real_feats, cf_feats, flips = [], [], []

    for x_m11 in loader:
        x_m11 = x_m11.to(device)
        xc_m11 = generate_counterfactual(
            G, E, agent, x_m11, target_idx=target_idx, target_prob=target_prob,
            mode=mode, blackbox=blackbox, **opt_cfg,
        )
        with torch.no_grad():
            p_x = blackbox_prob(blackbox, x_m11, target_idx)
            p_xc = blackbox_prob(blackbox, xc_m11, target_idx)
            flips.append(((p_x - p_xc).abs() > tau).cpu())
            real_feats.append(inception_features(fid_net, x_m11).cpu())
            cf_feats.append(inception_features(fid_net, xc_m11).cpu())

    return (
        torch.cat(flips),
        torch.cat(real_feats).numpy().astype(np.float64),
        torch.cat(cf_feats).numpy().astype(np.float64),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description="Đánh giá CV và FID cho toàn hệ thống StyleGAN2 + StyleSpaceAgent.")
    p.add_argument("--agent-ckpt", default=None, help="Checkpoint StyleSpaceAgent (bỏ trống nếu dùng --direct-blackbox)")
    p.add_argument("--data", required=True, help="Thư mục ảnh hoặc file .csv tập kiểm thử")
    p.add_argument("--sg2-ckpt", default=None, help="Ghi đè checkpoint StyleGAN2+Encoder")
    p.add_argument("--blackbox-ckpt", default=None, help="Ghi đè checkpoint hộp đen (mặc định lấy từ agent.pt)")
    p.add_argument("--mode", default="bernoulli", choices=["bernoulli", "softmax"], help="Chế độ đầu ra của hộp đen khi không dùng agent.pt")
    p.add_argument("--direct-blackbox", action="store_true", help="Tối ưu trực tiếp bằng gradient của blackbox(G(s)) thay vì qua Agent")
    p.add_argument("--target", default="Cardiomegaly", help="Tên nhãn hoặc index mục tiêu")
    p.add_argument("--csv-path-col", default="path")
    p.add_argument("--csv-filter", default=None, help="Lọc dòng CSV, ví dụ split=cgan_eval")
    p.add_argument("--csv-root", default="")
    p.add_argument("--fid-net", default=None, help="InceptionV3 đã fine-tune; bỏ trống = ImageNet")
    p.add_argument("--max-images", type=int, default=3000, help="Số ảnh tối đa mỗi nhóm âm/dương")
    p.add_argument("--tau", type=float, default=0.8, help="Ngưỡng xác định phản thực thành công")
    p.add_argument("--steps", type=int, default=50, help="Số bước tối ưu trong StyleSpace")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--min-res", type=int, default=32, help="Khóa các tầng có độ phân giải < min_res")
    p.add_argument("--space", default="stylespace", choices=["stylespace", "wplus"], help="Không gian tối ưu phản thực")
    p.add_argument("--ws-start", type=int, default=6, help="Tầng ws đầu tiên được sửa khi --space wplus")
    p.add_argument("--l1-weight", type=float, default=0.01)
    p.add_argument("--l2-weight", type=float, default=0.01)
    p.add_argument("--preserve-other-weight", type=float, default=0.1)
    p.add_argument("--noise-mode", default="const", choices=["const", "random"])
    p.add_argument("--early-stop-tol", type=float, default=0.02, help="Ngưỡng dừng sớm khi |p - target_prob| < tol (<= 0 để tắt)")
    p.add_argument("--max-delta", type=float, default=None, help="Chặn |delta| mỗi tọa độ (nên khớp --max-delta lúc train agent)")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", default="results_explainer.json")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)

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
    score_loader = DataLoader(XrayDataset(files, img_res, img_channels), batch_size=a.batch_size, num_workers=a.workers)
    with torch.no_grad():
        scores = torch.cat([blackbox_prob(blackbox, x.to(device), target_idx).cpu() for x in score_loader]).numpy()

    neg_files = [f for f, s in zip(files, scores) if s < 0.2]
    pos_files = [f for f, s in zip(files, scores) if s > 0.8]
    rng = random.Random(a.seed)
    if len(neg_files) > a.max_images:
        neg_files = rng.sample(neg_files, a.max_images)
    if len(pos_files) > a.max_images:
        pos_files = rng.sample(pos_files, a.max_images)

    print(f"Nhóm âm: {len(neg_files)} ảnh | nhóm dương: {len(pos_files)} ảnh", flush=True)
    for name, grp in [("âm", neg_files), ("dương", pos_files)]:
        if len(grp) < 2048:
            print(f"CẢNH BÁO: nhóm {name} chỉ có {len(grp)} ảnh (<2048) nên FID kém tin cậy.")
    if not neg_files or not pos_files:
        raise RuntimeError("Cần có cả nhóm âm (<0.2) và nhóm dương (>0.8) để tính CV và FID.")

    fid_net = build_fid_net(a.fid_net, device=device)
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
        max_delta=a.max_delta,
        space=a.space,
        ws_start=a.ws_start,
    )

    flip_n, real_n, cf_n = _run_group(
        neg_files, 0.99, G, E, agent, blackbox, fid_net, target_idx, mode,
        opt_cfg, img_res, img_channels, a.batch_size, a.workers, a.tau, device,
    )
    flip_p, real_p, cf_p = _run_group(
        pos_files, 0.0, G, E, agent, blackbox, fid_net, target_idx, mode,
        opt_cfg, img_res, img_channels, a.batch_size, a.workers, a.tau, device,
    )

    real_target_all = np.concatenate([real_p, real_n], axis=0)
    cf_all = np.concatenate([cf_n, cf_p], axis=0)
    results = {
        "target": a.target,
        "target_idx": target_idx,
        "n_total": len(real_target_all),
        "n_neg": len(neg_files),
        "n_pos": len(pos_files),
        "tau": a.tau,
        "CV": float(torch.cat([flip_n, flip_p]).float().mean()),
        "CV_neg_to_pos": float(flip_n.float().mean()),
        "CV_pos_to_neg": float(flip_p.float().mean()),
        "FID_total": fid_from_features(real_target_all, cf_all),
        "FID_neg_to_pos": fid_from_features(real_p, cf_n),
        "FID_pos_to_neg": fid_from_features(real_n, cf_p),
        "fid_net": a.fid_net or "ImageNet",
    }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if a.out_json:
        out_dir = os.path.dirname(a.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
