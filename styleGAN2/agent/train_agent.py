import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .agent import (
    SparseFeatureAgent,
    build_layer_mask,
    extract_blackbox_features_and_logits,
    load_ge_from_checkpoint,
)
from ..data import XrayDataset, list_images
from ..losses import ClassifierKL


def _sample_targeted_mixup_ws(ws_tr_real, p_tr_real, cur_b, mode):
    num_classes = p_tr_real.shape[1]
    n_real = len(ws_tr_real)
    idx1 = torch.empty(cur_b, dtype=torch.long)
    idx2 = torch.empty(cur_b, dtype=torch.long)

    for i in range(cur_b):
        c = int(torch.randint(0, num_classes, (1,)).item())
        if mode == "softmax":
            pred = p_tr_real.argmax(dim=1)
            pos_pool = (pred == c).nonzero(as_tuple=True)[0]
            neg_pool = (pred != c).nonzero(as_tuple=True)[0]
        else:
            pos_pool = (p_tr_real[:, c] > 0.8).nonzero(as_tuple=True)[0]
            neg_pool = (p_tr_real[:, c] < 0.2).nonzero(as_tuple=True)[0]

        i1 = pos_pool[torch.randint(0, len(pos_pool), (1,)).item()] if len(pos_pool) > 0 else torch.randint(0, n_real, (1,)).item()
        i2 = neg_pool[torch.randint(0, len(neg_pool), (1,)).item()] if len(neg_pool) > 0 else torch.randint(0, n_real, (1,)).item()
        idx1[i] = i1
        idx2[i] = i2

    alpha = torch.distributions.Beta(0.5, 0.5).sample((cur_b, 1, 1))
    return alpha * ws_tr_real[idx1] + (1.0 - alpha) * ws_tr_real[idx2]


@torch.no_grad()
def collect_stylespace_dataset(G, E, blackbox, loader, n_syn, n_mix, mode, device):
    s_real_list, ws_real_list, p_real_list, h_real_list = [], [], [], []
    for imgs in loader:
        imgs = imgs.to(device)
        ws, _ = E(imgs)
        styles = G.synthesis.compute_styles(ws)
        s = G.synthesis.styles_to_vector(styles)
        imgs_rec = G.synthesis.render(styles, noise_mode="const")
        h_bb, logits = extract_blackbox_features_and_logits(blackbox, imgs_rec)
        probs = torch.softmax(logits, dim=1) if mode == "softmax" else torch.sigmoid(logits)
        s_real_list.append(s.cpu())
        ws_real_list.append(ws.cpu())
        p_real_list.append(probs.cpu())
        h_real_list.append(h_bb.cpu())

    s_real = torch.cat(s_real_list, dim=0)
    ws_real = torch.cat(ws_real_list, dim=0)
    p_real = torch.cat(p_real_list, dim=0)
    h_real = torch.cat(h_real_list, dim=0)

    # Tách tập val từ ảnh thật trước khi tạo Mixup để tránh rò rỉ dữ liệu
    n_real = len(s_real)
    perm = torch.randperm(n_real)
    n_val = max(int(0.1 * n_real), 1) if n_real > 1 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    s_tr_real, ws_tr_real = s_real[tr_idx], ws_real[tr_idx]
    p_tr_real, h_tr_real = p_real[tr_idx], h_real[tr_idx]
    if n_val > 0:
        s_val, p_val, h_val = s_real[val_idx], p_real[val_idx], h_real[val_idx]
    else:
        s_val, p_val, h_val = s_real, p_real, h_real

    s_mean = s_tr_real.mean(dim=0)
    s_std = s_tr_real.std(dim=0) if len(s_tr_real) > 1 else torch.ones_like(s_mean)

    all_s, all_p, all_h = [s_tr_real], [p_tr_real], [h_tr_real]
    all_ws = [ws_tr_real]
    bs = loader.batch_size

    # Targeted Mixup trong W+ (ghép cặp âm/dương theo từng bệnh, đồng bộ ToRGB)
    if n_mix > 0 and len(s_tr_real) >= 2:
        for i in range(0, n_mix, bs):
            cur_b = min(bs, n_mix - i)
            ws_m = _sample_targeted_mixup_ws(ws_tr_real, p_tr_real, cur_b, mode).to(device)
            styles_m = G.synthesis.compute_styles(ws_m)
            s_m = G.synthesis.styles_to_vector(styles_m)
            imgs_m = G.synthesis.render(styles_m, noise_mode="const")
            h_m, logits_m = extract_blackbox_features_and_logits(blackbox, imgs_m)
            probs_m = torch.softmax(logits_m, dim=1) if mode == "softmax" else torch.sigmoid(logits_m)
            all_s.append(s_m.cpu())
            all_p.append(probs_m.cpu())
            all_h.append(h_m.cpu())
            all_ws.append(ws_m.cpu())

    # Mẫu tổng hợp từ nhiễu z
    if n_syn > 0:
        for i in range(0, n_syn, bs):
            cur_b = min(bs, n_syn - i)
            z = torch.randn(cur_b, G.z_dim, device=device)
            ws_z = G.broadcast(G.mapping(z))
            styles_z = G.synthesis.compute_styles(ws_z)
            s_z = G.synthesis.styles_to_vector(styles_z)
            imgs_z = G.synthesis.render(styles_z, noise_mode="const")
            h_z, logits_z = extract_blackbox_features_and_logits(blackbox, imgs_z)
            probs_z = torch.softmax(logits_z, dim=1) if mode == "softmax" else torch.sigmoid(logits_z)
            all_s.append(s_z.cpu())
            all_p.append(probs_z.cpu())
            all_h.append(h_z.cpu())
            all_ws.append(ws_z.cpu())

    return (
        torch.cat(all_s, dim=0),
        torch.cat(all_p, dim=0),
        torch.cat(all_h, dim=0),
        s_val,
        p_val,
        h_val,
        s_mean,
        s_std,
        torch.cat(all_ws, dim=0),
    )


def precompute_gradient_dataset(G, blackbox, ws_all, p_all, n_grad, mode, device, grad_batch=8):
    total = len(ws_all)
    n_take = min(n_grad, total)
    sel = torch.randperm(total)[:n_take]
    num_classes = p_all.shape[1]

    s_list, c_list, g_list = [], [], []
    for i in range(0, n_take, grad_batch):
        idx_b = sel[i:i + grad_batch]
        ws_b = ws_all[idx_b].to(device)
        p_b = p_all[idx_b]

        c_b = torch.empty(len(idx_b), dtype=torch.long)
        for j in range(len(idx_b)):
            if mode == "softmax":
                c_b[j] = p_b[j].argmax()
            else:
                pos_c = (p_b[j] > 0.3).nonzero(as_tuple=True)[0]
                if len(pos_c) > 0:
                    c_b[j] = pos_c[torch.randint(0, len(pos_c), (1,)).item()]
                else:
                    c_b[j] = torch.randint(0, num_classes, (1,)).item()

        with torch.no_grad():
            base_styles = [st.detach() for st in G.synthesis.compute_styles(ws_b)]
            s_det = G.synthesis.styles_to_vector(base_styles).detach()

        s_req = s_det.requires_grad_(True)
        imgs_b = G.synthesis.render(G.synthesis.vector_to_styles(s_req, base_styles), noise_mode="const")
        logits_bb = blackbox.net(blackbox._prep(imgs_b))
        row_idx = torch.arange(len(s_req), device=device)
        out = logits_bb[row_idx, c_b.to(device)].sum()
        grad_bb = torch.autograd.grad(out, s_req)[0]

        s_list.append(s_det.detach().cpu())
        c_list.append(c_b)
        g_list.append(grad_bb.detach().cpu())

    return torch.cat(s_list, dim=0), torch.cat(c_list, dim=0), torch.cat(g_list, dim=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sg2-ckpt", required=True, help="Đường dẫn weights-*.pt từ Giai đoạn 1")
    p.add_argument("--blackbox-ckpt", required=True, help="Checkpoint mô hình hộp đen cần giải thích")
    p.add_argument("--data", required=True, help="Thư mục ảnh hoặc file .csv tập huấn luyện")
    p.add_argument("--csv-path-col", default="path")
    p.add_argument("--csv-filter", default=None)
    p.add_argument("--csv-root", default="")
    p.add_argument("--out", default="agent.pt", help="Đường dẫn lưu trọng số Agent")
    p.add_argument("--log", default=None, help="Đường dẫn file log (mặc định: log.txt cùng thư mục --out)")
    p.add_argument("--resume", default=None, help="Đường dẫn checkpoint để resume hoặc 'latest'")
    p.add_argument("--mode", default="bernoulli", choices=["bernoulli", "softmax"])
    p.add_argument("--n-syn", type=int, default=4000, help="Số mẫu sinh thêm từ nhiễu z")
    p.add_argument("--n-mix", type=int, default=4000, help="Số mẫu Targeted Mixup trong W+")
    p.add_argument("--n-grad", type=int, default=2000, help="Số mẫu precompute gradient đơn lớp (0 để tắt)")
    p.add_argument("--bottleneck-dim", type=int, default=256)
    p.add_argument("--softplus-beta", type=float, default=5.0)
    p.add_argument("--min-res", type=int, default=16, help="Độ phân giải tối thiểu dùng cho infer_mask trong Gradient Matching")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--grad-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lw-feat", type=float, default=1.0, help="Trọng số Feature Alignment L1 (1024-d)")
    p.add_argument("--lw-grad", type=float, default=0.5, help="Trọng số Gradient Matching cosine (0 để tắt)")
    p.add_argument("--lw-l1", type=float, default=1e-4, help="Trọng số phạt thưa L1 lên trọng số đầu vào")
    p.add_argument("--max-pos-weight", type=float, default=8.0, help="Trần kẹp pos_weight cho lớp hiếm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    log_path = args.log or os.path.join(os.path.dirname(args.out) or ".", "log.txt")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device(args.device)
    G, E, sg2_args = load_ge_from_checkpoint(args.sg2_ckpt, device)
    blackbox = ClassifierKL(args.blackbox_ckpt, mode=args.mode).to(device).eval()

    files = list_images(args.data, args.csv_path_col, args.csv_filter, args.csv_root)
    ds = XrayDataset(files, sg2_args["img_res"], sg2_args["img_channels"])
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    log("Đang trích xuất StyleSpace, đặc trưng 1024-d và nhãn mềm từ ảnh render G(s)...")
    S_tr, P_tr, H_tr, S_val, P_val, H_val, s_mean, s_std, ws_tr_all = collect_stylespace_dataset(
        G, E, blackbox, loader, args.n_syn, args.n_mix, args.mode, device
    )

    grad_loader = None
    if args.lw_grad > 0 and args.n_grad > 0:
        log(f"Đang precompute gradient đơn lớp cho {min(args.n_grad, len(ws_tr_all))} mẫu...")
        S_g, C_g, G_bb = precompute_gradient_dataset(G, blackbox, ws_tr_all, P_tr, args.n_grad, args.mode, device)
        grad_loader = DataLoader(TensorDataset(S_g, C_g, G_bb), batch_size=args.grad_batch, shuffle=True)
    del ws_tr_all

    train_loader = DataLoader(TensorDataset(S_tr, P_tr, H_tr), batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(S_val, P_val, H_val), batch_size=args.batch, shuffle=False)

    feat_dim = H_tr.shape[1]
    agent = SparseFeatureAgent(
        G.synthesis.style_space_dim,
        P_tr.shape[1],
        feat_dim=feat_dim,
        bottleneck_dim=args.bottleneck_dim,
        softplus_beta=args.softplus_beta,
    ).to(device)
    agent.set_stats(s_mean.to(device), s_std.to(device))
    agent.set_frozen_head(blackbox.net.classifier)

    trainable_params = [p_ for p_ in agent.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    if args.mode == "bernoulli":
        p_mean = P_tr.mean(dim=0).clamp(1e-4, 1.0 - 1e-4)
        pos_weight = ((1.0 - p_mean) / p_mean).clamp(1.0, args.max_pos_weight).to(device)
    else:
        pos_weight = None

    infer_mask = agent.active_mask * build_layer_mask(G.synthesis, min_res=args.min_res, device=device)

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    latest_path = f"{stem}-latest{ext or '.pt'}"

    start_ep, best_val = 1, float("inf")
    if args.resume:
        resume_path = latest_path if args.resume == "latest" else args.resume
        if os.path.isfile(resume_path):
            ck = torch.load(resume_path, map_location=device, weights_only=False)
            agent.load_state_dict(ck["agent"])
            if "opt" in ck:
                opt.load_state_dict(ck["opt"])
            start_ep = ck.get("epoch", 0) + 1
            best_val = ck.get("best_val", float("inf"))
            log(f"Resume từ {resume_path} (epoch={start_ep - 1}, best_val={best_val:.4f})")
        else:
            log(f"Không tìm thấy checkpoint resume tại {resume_path}, bắt đầu train từ đầu.")

    for ep in range(start_ep, args.epochs + 1):
        agent.train()
        tr_kl = tr_feat = tr_grad = 0.0
        grad_iter = iter(grad_loader) if grad_loader is not None else None

        for s_b, p_b, h_b in train_loader:
            s_b, p_b, h_b = s_b.to(device), p_b.to(device), h_b.to(device)
            logits, h_hat = agent.forward_with_features(s_b)

            if args.mode == "softmax":
                kl = (p_b * (p_b.clamp_min(1e-7).log() - F.log_softmax(logits, dim=1))).sum(dim=1).mean()
            else:
                bce = F.binary_cross_entropy_with_logits(logits, p_b, reduction="none")
                ent = F.binary_cross_entropy(p_b.clamp(1e-7, 1 - 1e-7), p_b, reduction="none")
                w = 1.0 + (pos_weight - 1.0) * p_b
                kl = (w * (bce - ent)).mean()

            loss_feat = F.l1_loss(h_hat, h_b)
            loss_l1 = agent.l1_weight_penalty()
            loss = kl + args.lw_feat * loss_feat + args.lw_l1 * loss_l1

            if grad_iter is not None:
                try:
                    s_g, c_g, g_bb = next(grad_iter)
                except StopIteration:
                    grad_iter = iter(grad_loader)
                    s_g, c_g, g_bb = next(grad_iter)
                s_g = s_g.to(device).requires_grad_(True)
                c_g, g_bb = c_g.to(device), g_bb.to(device)
                logits_g = agent(s_g)
                row_idx = torch.arange(len(s_g), device=device)
                grad_ag = torch.autograd.grad(logits_g[row_idx, c_g].sum(), s_g, create_graph=True)[0]
                cos = F.cosine_similarity(grad_ag * infer_mask, g_bb * infer_mask, dim=1)
                loss_grad = (1.0 - cos).mean()
                loss = loss + args.lw_grad * loss_grad
                tr_grad += loss_grad.item() * len(s_b)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_kl += kl.item() * len(s_b)
            tr_feat += loss_feat.item() * len(s_b)

        agent.eval()
        val_kl, val_feat, agree, total = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for s_b, p_b, h_b in val_loader:
                s_b, p_b, h_b = s_b.to(device), p_b.to(device), h_b.to(device)
                logits, h_hat = agent.forward_with_features(s_b)
                if args.mode == "softmax":
                    kl = (p_b * (p_b.clamp_min(1e-7).log() - F.log_softmax(logits, dim=1))).sum(dim=1).mean()
                    agree += (logits.argmax(1) == p_b.argmax(1)).sum().item()
                else:
                    bce = F.binary_cross_entropy_with_logits(logits, p_b, reduction="none")
                    ent = F.binary_cross_entropy(p_b.clamp(1e-7, 1 - 1e-7), p_b, reduction="none")
                    kl = (bce - ent).mean()
                    agree += ((torch.sigmoid(logits) > 0.5) == (p_b > 0.5)).float().mean().item() * len(s_b)
                val_kl += kl.item() * len(s_b)
                val_feat += F.l1_loss(h_hat, h_b).item() * len(s_b)
                total += len(s_b)

        val_kl /= total
        val_feat /= total
        val_score = val_kl + args.lw_feat * val_feat
        n_tr = len(S_tr)
        log(
            f"Epoch {ep:02d}/{args.epochs} | train_KL={tr_kl/n_tr:.4f} | feat_L1={tr_feat/n_tr:.4f}"
            + (f" | grad_loss={tr_grad/n_tr:.4f}" if grad_loader is not None else "")
            + f" | val_KL={val_kl:.4f} | val_feat={val_feat:.4f} | agree={agree/total:.3f}"
        )

        meta = {
            "arch": "sparse_feature",
            "agent": agent.state_dict(),
            "style_dim": G.synthesis.style_space_dim,
            "num_classes": P_tr.shape[1],
            "feat_dim": feat_dim,
            "bottleneck_dim": args.bottleneck_dim,
            "softplus_beta": args.softplus_beta,
            "min_res": args.min_res,
            "mode": args.mode,
            "sg2_ckpt": args.sg2_ckpt,
            "blackbox_ckpt": args.blackbox_ckpt,
        }
        if val_score < best_val:
            best_val = val_score
            torch.save(meta, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
        torch.save({**meta, "opt": opt.state_dict(), "epoch": ep, "best_val": best_val}, latest_path + ".tmp")
        os.replace(latest_path + ".tmp", latest_path)

    log(f"Đã lưu Agent tốt nhất tại {args.out} (val_score={best_val:.4f})")


if __name__ == "__main__":
    main()
