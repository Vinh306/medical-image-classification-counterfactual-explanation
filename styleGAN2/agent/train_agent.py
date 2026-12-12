import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .agent import StyleSpaceAgent, load_ge_from_checkpoint
from ..data import XrayDataset, list_images
from ..losses import ClassifierKL


@torch.no_grad()
def collect_stylespace_dataset(G, E, blackbox, loader, n_syn, n_mix, mode, device):
    s_real_list, ws_real_list, p_real_list = [], [], []
    for imgs in loader:
        imgs = imgs.to(device)
        ws, _ = E(imgs)
        s = G.synthesis.styles_to_vector(G.synthesis.compute_styles(ws))
        logits = blackbox.net(blackbox._prep(imgs))
        probs = torch.softmax(logits, dim=1) if mode == "softmax" else torch.sigmoid(logits)
        s_real_list.append(s.cpu())
        ws_real_list.append(ws.cpu())
        p_real_list.append(probs.cpu())

    s_real = torch.cat(s_real_list, dim=0)
    ws_real = torch.cat(ws_real_list, dim=0)
    p_real = torch.cat(p_real_list, dim=0)

    # Tách tập val từ ảnh thật trước khi tạo Mixup để tránh rò rỉ dữ liệu
    n_real = len(s_real)
    perm = torch.randperm(n_real)
    n_val = max(int(0.1 * n_real), 1) if n_real > 1 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    s_tr_real, ws_tr_real, p_tr_real = s_real[tr_idx], ws_real[tr_idx], p_real[tr_idx]
    s_val, p_val = (s_real[val_idx], p_real[val_idx]) if n_val > 0 else (s_real, p_real)

    s_mean = s_tr_real.mean(dim=0)
    s_std = s_tr_real.std(dim=0) if len(s_tr_real) > 1 else torch.ones_like(s_mean)

    all_s, all_p = [s_tr_real], [p_tr_real]
    bs = loader.batch_size

    # Mẫu nội suy Mixup trong W+ giúp phủ dày vùng biên quyết định giữa ca bệnh và ca lành
    if n_mix > 0 and len(s_tr_real) >= 2:
        for i in range(0, n_mix, bs):
            cur_b = min(bs, n_mix - i)
            idx1 = torch.randint(0, len(s_tr_real), (cur_b,))
            idx2 = torch.randint(0, len(s_tr_real), (cur_b,))
            alpha = torch.distributions.Beta(0.5, 0.5).sample((cur_b, 1, 1))
            ws_m = (alpha * ws_tr_real[idx1] + (1.0 - alpha) * ws_tr_real[idx2]).to(device)
            styles_m = G.synthesis.compute_styles(ws_m)
            s_m = G.synthesis.styles_to_vector(styles_m)
            imgs_m = G.synthesis.render(styles_m, noise_mode="const")
            logits_m = blackbox.net(blackbox._prep(imgs_m))
            probs_m = torch.softmax(logits_m, dim=1) if mode == "softmax" else torch.sigmoid(logits_m)
            all_s.append(s_m.cpu())
            all_p.append(probs_m.cpu())

    # Mẫu tổng hợp từ nhiễu z giúp mở rộng vùng bao phủ trên đa tạp StyleGAN2
    if n_syn > 0:
        for i in range(0, n_syn, bs):
            cur_b = min(bs, n_syn - i)
            z = torch.randn(cur_b, G.z_dim, device=device)
            ws_z = G.broadcast(G.mapping(z))
            styles_z = G.synthesis.compute_styles(ws_z)
            s_z = G.synthesis.styles_to_vector(styles_z)
            imgs_z = G.synthesis.render(styles_z, noise_mode="const")
            logits_z = blackbox.net(blackbox._prep(imgs_z))
            probs_z = torch.softmax(logits_z, dim=1) if mode == "softmax" else torch.sigmoid(logits_z)
            all_s.append(s_z.cpu())
            all_p.append(probs_z.cpu())

    return torch.cat(all_s, dim=0), torch.cat(all_p, dim=0), s_val, p_val, s_mean, s_std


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
    p.add_argument("--n-mix", type=int, default=4000, help="Số mẫu nội suy mixup trong StyleSpace")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lw-jac", type=float, default=1e-3, help="Trọng số phạt Jacobian làm mượt gradient")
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

    log("Đang trích xuất dữ liệu StyleSpace và nhãn mềm từ hộp đen...")
    S_tr, P_tr, S_val, P_val, s_mean, s_std = collect_stylespace_dataset(
        G, E, blackbox, loader, args.n_syn, args.n_mix, args.mode, device
    )

    train_ds = TensorDataset(S_tr, P_tr)
    val_ds = TensorDataset(S_val, P_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    agent = StyleSpaceAgent(G.synthesis.style_space_dim, P_tr.shape[1]).to(device)
    agent.set_stats(s_mean.to(device), s_std.to(device))
    opt = torch.optim.AdamW(agent.parameters(), lr=args.lr, weight_decay=1e-4)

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
        tr_loss = 0.0
        for s_b, p_b in train_loader:
            s_b, p_b = s_b.to(device).requires_grad_(True), p_b.to(device)
            logits = agent(s_b)
            if args.mode == "softmax":
                kl = (p_b * (p_b.clamp_min(1e-7).log() - F.log_softmax(logits, dim=1))).sum(dim=1).mean()
            else:
                bce = F.binary_cross_entropy_with_logits(logits, p_b, reduction="none")
                ent = F.binary_cross_entropy(p_b.clamp(1e-7, 1 - 1e-7), p_b, reduction="none")
                kl = (bce - ent).mean()

            grad_s = torch.autograd.grad(logits.sum(), s_b, create_graph=True)[0]
            jac = grad_s.square().mean()
            loss = kl + args.lw_jac * jac

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += kl.item() * len(s_b)

        agent.eval()
        val_kl, agree, total = 0.0, 0, 0
        with torch.no_grad():
            for s_b, p_b in val_loader:
                s_b, p_b = s_b.to(device), p_b.to(device)
                logits = agent(s_b)
                if args.mode == "softmax":
                    kl = (p_b * (p_b.clamp_min(1e-7).log() - F.log_softmax(logits, dim=1))).sum(dim=1).mean()
                    agree += (logits.argmax(1) == p_b.argmax(1)).sum().item()
                else:
                    bce = F.binary_cross_entropy_with_logits(logits, p_b, reduction="none")
                    ent = F.binary_cross_entropy(p_b.clamp(1e-7, 1 - 1e-7), p_b, reduction="none")
                    kl = (bce - ent).mean()
                    agree += ((torch.sigmoid(logits) > 0.5) == (p_b > 0.5)).float().mean().item() * len(s_b)
                val_kl += kl.item() * len(s_b)
                total += len(s_b)

        val_kl /= total
        log(f"Epoch {ep:02d}/{args.epochs} | train_KL={tr_loss/len(train_ds):.4f} | val_KL={val_kl:.4f} | agree={agree/total:.3f}")
        meta = {
            "agent": agent.state_dict(),
            "style_dim": G.synthesis.style_space_dim,
            "num_classes": P_tr.shape[1],
            "mode": args.mode,
            "sg2_ckpt": args.sg2_ckpt,
            "blackbox_ckpt": args.blackbox_ckpt,
        }
        if val_kl < best_val:
            best_val = val_kl
            torch.save(meta, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
        torch.save({**meta, "opt": opt.state_dict(), "epoch": ep, "best_val": best_val}, latest_path + ".tmp")
        os.replace(latest_path + ".tmp", latest_path)
    log(f"Đã lưu Agent tốt nhất tại {args.out} (val_KL={best_val:.4f})")


if __name__ == "__main__":
    main()