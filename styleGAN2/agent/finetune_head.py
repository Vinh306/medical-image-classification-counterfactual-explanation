import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .agent import (
    DualHeadGradientAgent,
    build_layer_mask,
    load_agent_from_checkpoint,
    load_ge_from_checkpoint,
)
from ..data import XrayDataset, list_images
from ..losses import ClassifierKL


@torch.no_grad()
def _encode_images_to_ws(E, loader, device):
    ws_list = []
    for imgs in loader:
        ws, _ = E(imgs.to(device))
        ws_list.append(ws.cpu())
    return torch.cat(ws_list, dim=0)


def _collect_agent_trajectories(
    G,
    blackbox,
    agent,
    ws_all,
    base_idx,
    mask,
    steps,
    lr,
    record_every,
    mode,
    device,
    num_classes,
    batch=16,
    max_delta=None,
    focus=None,
    focus_prob=0.5,
    l1_weight=0.01,
    l2_weight=0.05,
    preserve_other_weight=0.1,
):
    S, P, C = [], [], []
    fc = torch.tensor(focus, device=device) if focus else None
    for i in range(0, len(base_idx), batch):
        ws_b = ws_all[base_idx[i:i + batch]].to(device)
        B = len(ws_b)
        with torch.no_grad():
            base_styles = [st.detach() for st in G.synthesis.compute_styles(ws_b)]
            s0 = G.synthesis.styles_to_vector(base_styles).detach()
            logits0 = agent(s0)
            p0 = torch.softmax(logits0, dim=1) if mode == "softmax" else torch.sigmoid(logits0)

        if fc is not None and torch.rand(1, device=device).item() < focus_prob:
            target_idx = int(fc[torch.randint(0, len(fc), (1,), device=device)].item())
        else:
            target_idx = int(torch.randint(0, num_classes, (1,), device=device).item())

        t_prob = torch.empty(B, device=device).uniform_(0.0, 1.0).clamp(1e-4, 1.0 - 1e-4)
        other_cols = [col for col in range(num_classes) if col != target_idx]
        c_tensor = torch.full((B,), target_idx, dtype=torch.long)

        delta = torch.zeros_like(s0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)

        for t in range(steps + 1):
            s_t = s0 + delta.detach() * mask
            if t == 0 or t % record_every == 0:
                with torch.no_grad():
                    imgs = G.synthesis.render(G.synthesis.vector_to_styles(s_t, base_styles), noise_mode="const")
                    logits_bb = blackbox.net(blackbox._prep(imgs))
                    p_bb = torch.softmax(logits_bb, dim=1) if mode == "softmax" else torch.sigmoid(logits_bb)
                S.append(s_t.cpu())
                P.append(p_bb.cpu())
                C.append(c_tensor)

            if t == steps:
                break

            with torch.enable_grad():
                s = s0 + delta * mask
                logits = agent(s)
                prox_loss = l1_weight * delta.abs().mean() + l2_weight * delta.square().mean()
                if mode == "softmax":
                    p_other0 = p0[:, other_cols]
                    p_other_sum = p_other0.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    target_dist = torch.zeros_like(p0)
                    target_dist[:, target_idx] = t_prob
                    if other_cols:
                        target_dist[:, other_cols] = (1.0 - t_prob.unsqueeze(1)) * (p_other0 / p_other_sum)
                    cls_loss = -(target_dist * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                    dL_dlog = torch.autograd.grad(cls_loss, logits, retain_graph=False)[0][:, target_idx].detach()
                    rest_loss = prox_loss
                else:
                    target_cls_loss = F.binary_cross_entropy_with_logits(logits[:, target_idx], t_prob)
                    has_other = preserve_other_weight > 0 and bool(other_cols)
                    dL_dlog = torch.autograd.grad(target_cls_loss, logits, retain_graph=has_other)[0][:, target_idx].detach()
                    rest_loss = prox_loss
                    if has_other:
                        rest_loss = rest_loss + preserve_other_weight * F.binary_cross_entropy_with_logits(
                            logits[:, other_cols], p0[:, other_cols]
                        )

                opt.zero_grad(set_to_none=True)
                rest_loss.backward()
                with torch.no_grad():
                    g_dir = agent.predict_grad(s.detach(), target_idx)
                g_target = (dL_dlog.unsqueeze(1) * g_dir) * mask
                delta.grad = g_target if delta.grad is None else (delta.grad + g_target)
                opt.step()
            if max_delta:
                delta.data.clamp_(-max_delta, max_delta)

    S_all = torch.cat(S, dim=0)
    P_all = torch.cat(P, dim=0)
    C_all = torch.cat(C, dim=0)
    ok = torch.isfinite(S_all).all(dim=1) & torch.isfinite(P_all).all(dim=1)
    if not bool(ok.all()):
        print(f"  [cảnh báo] bỏ {int((~ok).sum())}/{len(ok)} điểm NaN/inf.", flush=True)
        return S_all[ok], P_all[ok], C_all[ok]
    return S_all, P_all, C_all


@torch.no_grad()
def _precompute_hidden(agent, S_cpu, batch_size, device):
    agent.eval()
    hs = []
    for i in range(0, len(S_cpu), batch_size):
        hs.append(agent._encode(S_cpu[i:i + batch_size].to(device)).cpu())
    return torch.cat(hs, dim=0)


def _eval_head(head, val_loader, mode, device):
    head.eval()
    mae_all_sum = mae_tgt_sum = mae_mid_sum = 0.0
    n_all = n_tgt = n_mid = 0
    with torch.no_grad():
        for h_b, p_b, c_b in val_loader:
            h_b, p_b, c_b = h_b.to(device), p_b.to(device), c_b.to(device)
            logits = head(h_b)
            p_hat = torch.softmax(logits, dim=1) if mode == "softmax" else torch.sigmoid(logits)
            diff = (p_hat - p_b).abs()
            mae_all_sum += diff.mean(dim=1).sum().item()
            n_all += len(h_b)

            idx = torch.arange(len(h_b), device=device)
            diff_t = diff[idx, c_b]
            p_t = p_b[idx, c_b]
            mae_tgt_sum += diff_t.sum().item()
            n_tgt += len(h_b)

            mid = (p_t > 0.05) & (p_t < 0.95)
            if mid.any():
                mae_mid_sum += diff_t[mid].sum().item()
                n_mid += int(mid.sum().item())

    return (
        mae_all_sum / max(1, n_all),
        mae_tgt_sum / max(1, n_tgt),
        mae_mid_sum / max(1, n_mid) if n_mid > 0 else mae_tgt_sum / max(1, n_tgt),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description="Giai đoạn 2: Đóng băng _encode & grad_mlp từ agent nền, fine-tune riêng đầu logit trên quỹ đạo thực.")
    p.add_argument("--base-agent-ckpt", required=True, help="Checkpoint DualHeadGradientAgent nền (ví dụ 00005)")
    p.add_argument("--data", required=True, help="Thư mục ảnh hoặc file .csv")
    p.add_argument("--sg2-ckpt", default=None, help="Ghi đè checkpoint StyleGAN2+Encoder")
    p.add_argument("--blackbox-ckpt", default=None, help="Ghi đè checkpoint hộp đen")
    p.add_argument("--csv-path-col", default="path")
    p.add_argument("--csv-filter", default=None)
    p.add_argument("--csv-root", default="")
    p.add_argument("--out", default="agent_finetuned.pt")
    p.add_argument("--log", default=None)

    p.add_argument("--head-depth", type=int, default=2, help="Độ sâu đầu logit mới (1 = Linear, >=2 = ResBlock1D + Linear)")
    p.add_argument("--head-dropout", type=float, default=0.1)
    p.add_argument("--n-traj", type=int, default=3000, help="Số ảnh gốc rollout tập train")
    p.add_argument("--n-val-traj", type=int, default=400, help="Số ảnh gốc rollout tập val")
    p.add_argument("--steps", type=int, default=80, help="Số bước rollout mỗi quỹ đạo (tắt early stop)")
    p.add_argument("--lr-roll", type=float, default=0.02, help="Step size khi rollout quỹ đạo")
    p.add_argument("--record-every", type=int, default=2, help="Lưu 1 điểm mỗi N bước")
    p.add_argument("--roll-batch", type=int, default=16)
    p.add_argument("--max-delta", type=float, default=None, help="Chặn |delta| khi rollout (mặc định lấy từ base agent)")
    p.add_argument("--min-res", type=int, default=None, help="Khóa tầng < min_res (mặc định lấy từ base agent)")
    p.add_argument("--l1-weight", type=float, default=0.01)
    p.add_argument("--l2-weight", type=float, default=0.05)
    p.add_argument("--preserve-other-weight", type=float, default=0.1)
    p.add_argument("--focus", default="", help="Tên hoặc index lớp ưu tiên (rỗng = mọi lớp)")
    p.add_argument("--focus-prob", type=float, default=0.5)

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--early-stop-patience", type=int, default=15, help="Số epoch không cải thiện val_prob_mae_mid trước khi dừng (0 = tắt)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--target-weight", type=float, default=4.0, help="Trọng số cho cột lớp mục tiêu")
    p.add_argument("--mid-weight", type=float, default=3.0, help="Hệ số nhân thêm ở vùng chuyển tiếp (0.05 < p < 0.95)")
    p.add_argument("--prob-l1-weight", type=float, default=2.0, help="Trọng số L1 trực tiếp trên xác suất sau sigmoid")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ck_base = torch.load(args.base_agent_ckpt, map_location="cpu", weights_only=False)
    base_agent = load_agent_from_checkpoint(ck_base, device)
    mode = ck_base.get("mode", "bernoulli")
    sg2_ckpt = args.sg2_ckpt or ck_base.get("sg2_ckpt")
    bb_ckpt = args.blackbox_ckpt or ck_base.get("blackbox_ckpt")
    min_res = args.min_res if args.min_res is not None else ck_base.get("min_res", 16)
    max_delta = args.max_delta if args.max_delta is not None else ck_base.get("max_delta", 1.0)
    if not sg2_ckpt or not bb_ckpt:
        raise ValueError("Thiếu --sg2-ckpt hoặc --blackbox-ckpt.")

    G, E, sg2_args = load_ge_from_checkpoint(sg2_ckpt, device)
    blackbox = ClassifierKL(bb_ckpt, mode=mode).to(device).eval()
    for p_bb in blackbox.parameters():
        p_bb.requires_grad_(False)

    log_fp = open(args.log, "w", encoding="utf-8") if args.log else None

    def log(msg):
        print(msg, flush=True)
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()

    files = list_images(args.data, args.csv_path_col, args.csv_filter, args.csv_root)
    img_res = sg2_args.get("img_res", 256)
    img_channels = sg2_args.get("img_channels", 1)
    dl = DataLoader(XrayDataset(files, res=img_res, channels=img_channels), batch_size=32, shuffle=False, num_workers=2)
    ws_all = _encode_images_to_ws(E, dl, device)

    perm = torch.randperm(len(ws_all))
    n_val_img = max(100, int(0.1 * len(ws_all)))
    val_img_idx = perm[:n_val_img]
    tr_img_idx = perm[n_val_img:]

    n_tr_pick = min(args.n_traj, len(tr_img_idx))
    n_val_pick = min(args.n_val_traj, len(val_img_idx))
    tr_pick = tr_img_idx[torch.randperm(len(tr_img_idx))[:n_tr_pick]]
    val_pick = val_img_idx[torch.randperm(len(val_img_idx))[:n_val_pick]]

    mask = build_layer_mask(G.synthesis, min_res=min_res, device=device) * base_agent.active_mask
    num_classes = ck_base["num_classes"]
    focus = None
    if args.focus.strip():
        focus = [int(x.strip()) for x in args.focus.split(",") if x.strip()]

    log(f"Thu thập quỹ đạo phản thực từ base agent ({n_tr_pick} train, {n_val_pick} val, {args.steps} bước, lr={args.lr_roll}, target~U(0,1))...")
    roll_kw = dict(
        max_delta=max_delta,
        focus=focus,
        focus_prob=args.focus_prob,
        l1_weight=args.l1_weight,
        l2_weight=args.l2_weight,
        preserve_other_weight=args.preserve_other_weight,
    )
    S_tr, P_tr, C_tr = _collect_agent_trajectories(
        G, blackbox, base_agent, ws_all, tr_pick, mask, args.steps, args.lr_roll,
        args.record_every, mode, device, num_classes, batch=args.roll_batch, **roll_kw,
    )
    S_val, P_val, C_val = _collect_agent_trajectories(
        G, blackbox, base_agent, ws_all, val_pick, mask, args.steps, args.lr_roll,
        args.record_every, mode, device, num_classes, batch=args.roll_batch, **roll_kw,
    )
    log(f"Số điểm thu được: train={len(S_tr)}, val={len(S_val)}.")

    # Khởi tạo agent mới với head_depth mới, nạp toàn bộ trọng số trừ head (nếu head_depth > 1)
    agent = DualHeadGradientAgent(
        style_dim=ck_base["style_dim"],
        num_classes=num_classes,
        feat_dim=ck_base.get("feat_dim", 1024),
        hidden_dim=ck_base.get("bottleneck_dim", 1024),
        depth=ck_base.get("bottleneck_depth", 3),
        dropout=args.head_dropout,
        head_depth=args.head_depth,
        proj_rank=ck_base.get("proj_rank", None),
        block_ratio=ck_base.get("block_ratio", 1.0),
    ).to(device)
    base_sd = dict(ck_base["agent"])
    if args.head_depth != ck_base.get("head_depth", 1):
        base_sd = {k: v for k, v in base_sd.items() if not k.startswith("head.")}
    agent.load_state_dict(base_sd, strict=False)

    # Đóng băng toàn bộ mạng chung & nhánh gradient, chỉ mở khóa agent.head
    for param in agent.parameters():
        param.requires_grad_(False)
    for param in agent.head.parameters():
        param.requires_grad_(True)

    # Trích xuất sẵn h = _encode(s) vì _encode đóng băng ở chế độ eval
    H_tr = _precompute_hidden(agent, S_tr, 512, device)
    H_val = _precompute_hidden(agent, S_val, 512, device)
    tr_loader = DataLoader(TensorDataset(H_tr, P_tr, C_tr), batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(H_val, P_val, C_val), batch_size=512, shuffle=False)

    opt = torch.optim.AdamW(agent.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    latest_path = os.path.splitext(args.out)[0] + "-latest.pt"

    best_mid = float("inf")
    no_improve = 0
    for ep in range(1, args.epochs + 1):
        agent.head.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for h_b, p_b, c_b in tr_loader:
            h_b, p_b, c_b = h_b.to(device), p_b.to(device), c_b.to(device)
            logits = agent.head(h_b)
            p_hat = torch.softmax(logits, dim=1) if mode == "softmax" else torch.sigmoid(logits)
            prob_l1 = (p_hat - p_b).abs()

            if mode == "softmax":
                cls_err = -(p_b * F.log_softmax(logits, dim=1))
            else:
                cls_err = F.binary_cross_entropy_with_logits(logits, p_b, reduction="none")

            w = torch.ones_like(p_b)
            idx = torch.arange(len(h_b), device=device)
            p_t = p_b[idx, c_b]
            is_mid = (p_t > 0.05) & (p_t < 0.95)
            w[idx, c_b] = torch.where(is_mid, args.target_weight * args.mid_weight, args.target_weight)

            loss = (w * (cls_err + args.prob_l1_weight * prob_l1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            tr_loss_sum += loss.item() * len(h_b)
            n_seen += len(h_b)

        sched.step()
        v_all, v_tgt, v_mid = _eval_head(agent.head, val_loader, mode, device)
        log(f"Epoch {ep:02d}/{args.epochs} | loss={tr_loss_sum/n_seen:.4f} | val_mae_all={v_all:.4f} | val_mae_tgt={v_tgt:.4f} | val_mae_mid={v_mid:.4f}")

        ckpt_data = {
            "arch": "dual_resmlp",
            "agent": agent.state_dict(),
            "style_dim": ck_base["style_dim"],
            "num_classes": num_classes,
            "feat_dim": ck_base.get("feat_dim", 1024),
            "bottleneck_dim": ck_base.get("bottleneck_dim", 1024),
            "bottleneck_depth": ck_base.get("bottleneck_depth", 3),
            "proj_rank": ck_base.get("proj_rank", None),
            "block_ratio": ck_base.get("block_ratio", 1.0),
            "head_depth": args.head_depth,
            "epoch": ep,
            "best_val": best_mid,
            "dropout": args.head_dropout,
            "min_res": min_res,
            "mode": mode,
            "max_delta": max_delta,
            "sg2_ckpt": sg2_ckpt,
            "blackbox_ckpt": bb_ckpt,
            "base_agent_ckpt": args.base_agent_ckpt,
        }
        torch.save(ckpt_data, latest_path)
        if v_mid < best_mid:
            best_mid = v_mid
            no_improve = 0
            torch.save(ckpt_data, args.out)
        else:
            no_improve += 1
            if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                log(f"Early stopping tại epoch {ep} (val_mae_mid tốt nhất = {best_mid:.4f}).")
                break

    log(f"Hoàn tất! Đã lưu model tốt nhất tại {args.out} (best val_mae_mid={best_mid:.4f}).")
    if log_fp is not None:
        log_fp.close()


if __name__ == "__main__":
    main()
