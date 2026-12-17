import argparse
import json
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .agent import build_layer_mask, load_agent_from_checkpoint, load_ge_from_checkpoint
from ..data import XrayDataset, list_images
from ..losses import ClassifierKL


def _safe_f1_kappa(pred_bin, target_bin):
    tp = ((pred_bin == 1) & (target_bin == 1)).sum().item()
    fp = ((pred_bin == 1) & (target_bin == 0)).sum().item()
    fn = ((pred_bin == 0) & (target_bin == 1)).sum().item()
    tn = ((pred_bin == 0) & (target_bin == 0)).sum().item()
    n = tp + fp + fn + tn
    if n == 0:
        return None, None

    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    p_o = (tp + tn) / n
    p_e = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (n * n)
    kappa = (p_o - p_e) / (1.0 - p_e) if abs(1.0 - p_e) > 1e-12 else 0.0
    return f1, kappa


def _pearson_per_class(p_ag, p_bb):
    vals = []
    for c in range(p_bb.shape[1]):
        x = p_ag[:, c] - p_ag[:, c].mean()
        y = p_bb[:, c] - p_bb[:, c].mean()
        denom = x.norm() * y.norm()
        if denom > 1e-8:
            vals.append((x * y).sum().item() / denom.item())
    return sum(vals) / len(vals) if vals else 0.0


def compute_fidelity_metrics(logits_ag, p_bb, mode):
    if mode == "softmax":
        p_ag = torch.softmax(logits_ag, dim=1)
        kl = (p_bb * (p_bb.clamp_min(1e-7).log() - F.log_softmax(logits_ag, dim=1))).sum(dim=1).mean().item()

        pred_ag = p_ag.argmax(dim=1)
        pred_bb = p_bb.argmax(dim=1)
        agreement = (pred_ag == pred_bb).float().mean().item()

        f1s, kappas = [], []
        for c in range(p_bb.shape[1]):
            if (pred_bb == c).sum().item() == 0 and (pred_ag == c).sum().item() == 0:
                continue
            f1, kp = _safe_f1_kappa(pred_ag == c, pred_bb == c)
            if f1 is not None:
                f1s.append(f1)
                kappas.append(kp)
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
        cohen_kappa = sum(kappas) / len(kappas) if kappas else 0.0
        exact_match = agreement
    else:
        p_ag = torch.sigmoid(logits_ag)
        bce = F.binary_cross_entropy_with_logits(logits_ag, p_bb, reduction="none")
        ent = F.binary_cross_entropy(p_bb.clamp(1e-7, 1 - 1e-7), p_bb, reduction="none")
        kl = (bce - ent).mean().item()

        bin_ag = p_ag > 0.5
        bin_bb = p_bb > 0.5
        agreement = (bin_ag == bin_bb).float().mean().item()
        exact_match = (bin_ag == bin_bb).all(dim=1).float().mean().item()

        f1s, kappas = [], []
        for c in range(p_bb.shape[1]):
            f1, kp = _safe_f1_kappa(bin_ag[:, c], bin_bb[:, c])
            if f1 is not None:
                f1s.append(f1)
                kappas.append(kp)
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
        cohen_kappa = sum(kappas) / len(kappas) if kappas else 0.0

    diff = p_ag - p_bb
    mae = diff.abs().mean().item()
    rmse = diff.square().mean().sqrt().item()
    pearson_r = _pearson_per_class(p_ag, p_bb)

    return {
        "kl_div": kl,
        "agreement": agreement,
        "exact_match": exact_match,
        "macro_f1": macro_f1,
        "cohen_kappa": cohen_kappa,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson_r,
    }


def compute_gradient_alignment(G, E, blackbox, agent, loader, mode, max_samples, device, min_res=16):
    cos_list, cos_mask_list, norm_ag_list, norm_bb_list = [], [], [], []
    infer_mask = build_layer_mask(G.synthesis, min_res=min_res, device=device)
    if hasattr(agent, "active_mask"):
        infer_mask = infer_mask * agent.active_mask
    seen = 0
    for imgs in loader:
        if seen >= max_samples:
            break
        imgs = imgs[: max_samples - seen].to(device)
        seen += len(imgs)

        with torch.no_grad():
            ws, _ = E(imgs)
            base_styles = G.synthesis.compute_styles(ws)
            s_det = G.synthesis.styles_to_vector(base_styles)
            rec0 = G.synthesis.render(base_styles, noise_mode="const")
            logits0 = blackbox.net(blackbox._prep(rec0))
            if mode == "softmax":
                target_cls = logits0.argmax(dim=1)
            else:
                p0 = torch.sigmoid(logits0)
                target_cls = p0.argmax(dim=1)
                for j in range(len(p0)):
                    pos_c = (p0[j] > 0.3).nonzero(as_tuple=True)[0]
                    if len(pos_c) > 0:
                        target_cls[j] = pos_c[torch.randint(0, len(pos_c), (1,)).item()]

        if hasattr(agent, "predict_grad"):
            with torch.no_grad():
                grad_ag = agent.predict_grad(s_det, target_cls)
        else:
            s = s_det.detach().requires_grad_(True)
            logits_ag = agent(s)
            idx = torch.arange(len(s), device=device)
            out_ag = logits_ag[idx, target_cls].sum()
            grad_ag = torch.autograd.grad(out_ag, s)[0]

        s2 = s_det.detach().requires_grad_(True)
        rec = G.synthesis.render(G.synthesis.vector_to_styles(s2, base_styles), noise_mode="const")
        logits_bb = blackbox.net(blackbox._prep(rec))
        out_bb = logits_bb[idx, target_cls].sum()
        grad_bb = torch.autograd.grad(out_bb, s2)[0]

        cos = F.cosine_similarity(grad_ag, grad_bb, dim=1)
        cos_mask = F.cosine_similarity(grad_ag * infer_mask, grad_bb * infer_mask, dim=1)
        cos_list.append(cos.detach().cpu())
        cos_mask_list.append(cos_mask.detach().cpu())
        norm_ag_list.append(grad_ag.detach().norm(dim=1).cpu())
        norm_bb_list.append(grad_bb.detach().norm(dim=1).cpu())

    if not cos_list:
        return {}
    return {
        "grad_cosine": torch.cat(cos_list).mean().item(),
        "grad_cosine_masked": torch.cat(cos_mask_list).mean().item(),
        "grad_norm_agent": torch.cat(norm_ag_list).mean().item(),
        "grad_norm_blackbox": torch.cat(norm_bb_list).mean().item(),
    }


def main():
    p = argparse.ArgumentParser(description="Đánh giá độ trung thành và chất lượng gradient của StyleSpaceAgent")
    p.add_argument("--agent-ckpt", required=True, help="Checkpoint agent.pt từ train_agent.py")
    p.add_argument("--data", required=True, help="Thư mục ảnh hoặc file .csv tập kiểm thử")
    p.add_argument("--csv-path-col", default="path")
    p.add_argument("--csv-filter", default=None)
    p.add_argument("--csv-root", default="")
    p.add_argument("--sg2-ckpt", default=None, help="Ghi đè đường dẫn checkpoint StyleGAN2")
    p.add_argument("--blackbox-ckpt", default=None, help="Ghi đè đường dẫn checkpoint hộp đen")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--grad-samples", type=int, default=64, help="Số mẫu đo độ tương đồng gradient (0 để bỏ qua)")
    p.add_argument("--out-json", default=None, help="Lưu kết quả đánh giá ra file JSON")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.agent_ckpt, map_location=device, weights_only=False)
    mode = ck["mode"]
    sg2_ckpt = args.sg2_ckpt or ck["sg2_ckpt"]
    blackbox_ckpt = args.blackbox_ckpt or ck["blackbox_ckpt"]

    G, E, sg2_args = load_ge_from_checkpoint(sg2_ckpt, device)
    blackbox = ClassifierKL(blackbox_ckpt, mode=mode).to(device).eval()

    agent = load_agent_from_checkpoint(ck, device)

    files = list_images(args.data, args.csv_path_col, args.csv_filter, args.csv_root)
    ds = XrayDataset(files, sg2_args["img_res"], sg2_args["img_channels"])
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)

    all_logits_ag, all_p_bb = [], []
    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device)
            ws, _ = E(imgs)
            styles = G.synthesis.compute_styles(ws)
            s = G.synthesis.styles_to_vector(styles)
            rec = G.synthesis.render(styles, noise_mode="const")
            logits_bb = blackbox.net(blackbox._prep(rec))
            p_bb = torch.softmax(logits_bb, dim=1) if mode == "softmax" else torch.sigmoid(logits_bb)
            logits_ag = agent(s)
            all_logits_ag.append(logits_ag.cpu())
            all_p_bb.append(p_bb.cpu())

    logits_ag = torch.cat(all_logits_ag, dim=0)
    p_bb = torch.cat(all_p_bb, dim=0)
    metrics = compute_fidelity_metrics(logits_ag, p_bb, mode)
    metrics["num_samples"] = len(ds)
    metrics["mode"] = mode

    if args.grad_samples > 0:
        grad_loader = DataLoader(ds, batch_size=min(args.batch, 8), shuffle=False, num_workers=2)
        metrics.update(compute_gradient_alignment(
            G, E, blackbox, agent, grad_loader, mode, args.grad_samples, device, min_res=ck.get("min_res", 16)
        ))

    print("=== Kết quả đánh giá StyleSpaceAgent ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    if args.out_json:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Đã lưu kết quả tại {args.out_json}")


if __name__ == "__main__":
    main()
