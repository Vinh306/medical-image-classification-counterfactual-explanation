import argparse
import math
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .agent import (
    DualHeadGradientAgent,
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
        ws_val = ws_real[val_idx]
    else:
        s_val, p_val, h_val = s_real, p_real, h_real
        ws_val = ws_real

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
        ws_val,
    )


_CFG = {"max_delta": None}


def _probs(logits, mode):
    return torch.softmax(logits, dim=1) if mode == "softmax" else torch.sigmoid(logits)


def query_teacher(G, blackbox, s, base_styles, c, need_grad=True):
    if not need_grad:
        with torch.no_grad():
            imgs = G.synthesis.render(G.synthesis.vector_to_styles(s.detach(), base_styles), noise_mode="const")
            h, logits = extract_blackbox_features_and_logits(blackbox, imgs)
        return h.detach(), logits.detach(), None
    with torch.enable_grad():
        s_req = s.detach().requires_grad_(True)
        imgs = G.synthesis.render(G.synthesis.vector_to_styles(s_req, base_styles), noise_mode="const")
        h, logits = extract_blackbox_features_and_logits(blackbox, imgs)
        idx = torch.arange(len(s_req), device=s_req.device)
        g = torch.autograd.grad(logits[idx, c].sum(), s_req)[0]
    return h.detach(), logits.detach(), g.detach()


def _sample_classes(B, num_classes, focus, focus_prob, device):
    c = torch.randint(0, num_classes, (B,), device=device)
    if focus:
        fc = torch.tensor(focus, device=device)
        pick = torch.rand(B, device=device) < focus_prob
        c = torch.where(pick, fc[torch.randint(0, len(fc), (B,), device=device)], c)
    return c


def _agent_grad(agent, s_t, c, idx):
    if hasattr(agent, "predict_grad"):
        with torch.no_grad():
            return agent.predict_grad(s_t, c).detach()
    with torch.enable_grad():
        s_req = s_t.detach().requires_grad_(True)
        return torch.autograd.grad(agent(s_req)[idx, c].sum(), s_req)[0].detach()


def rollout_and_label(G, blackbox, ws_all, base_idx, mask, n_steps, lr, record_every, mode, device,
                      num_classes, agent=None, batch=8, grad_every=1, focus=None, focus_prob=0.5, max_delta=None,
                      return_pairs=False):
    if max_delta is None:
        max_delta = _CFG["max_delta"]
    S, H, P, GM, C, GR = [], [], [], [], [], []
    P0s, P1s, P0h, P1h, Pc = [], [], [], [], []
    for i in range(0, len(base_idx), batch):
        ws_b = ws_all[base_idx[i:i + batch]].to(device)
        B = len(ws_b)
        with torch.no_grad():
            base_styles = [st.detach() for st in G.synthesis.compute_styles(ws_b)]
            s0 = G.synthesis.styles_to_vector(base_styles).detach()
        c = _sample_classes(B, num_classes, focus, focus_prob, device)
        sign = torch.randint(0, 2, (B, 1), device=device).float() * 2.0 - 1.0
        idx = torch.arange(B, device=device)
        delta = torch.zeros_like(s0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        rec_idx = 0
        prev_s = prev_h = prev_ok = None

        for t in range(n_steps):
            s_t = s0 + delta.detach() * mask
            record = t >= 1 and t % record_every == 0
            if agent is None:
                h_t, lg_t, g_t = query_teacher(G, blackbox, s_t, base_styles, c, need_grad=True)
                drive, has_g = g_t, True
            else:
                drive = _agent_grad(agent, s_t, c, idx)
                has_g = False
                if record:
                    has_g = (rec_idx % grad_every == 0)
                    h_t, lg_t, g_t = query_teacher(G, blackbox, s_t, base_styles, c, need_grad=has_g)
            if record:
                S.append(s_t.detach().cpu())
                H.append(h_t.cpu())
                P.append(_probs(lg_t, mode).cpu())
                GM.append(torch.full((B,), has_g, dtype=torch.bool))
                if has_g:
                    C.append(c.cpu())
                    GR.append(g_t.cpu())
                if return_pairs:
                    ok_st = torch.isfinite(s_t).all(1) & torch.isfinite(h_t).all(1)
                    if prev_s is not None:
                        both = prev_ok & ok_st
                        if bool(both.any()):
                            P0s.append(prev_s[both].cpu())
                            P1s.append(s_t[both].detach().cpu())
                            P0h.append(prev_h[both].cpu())
                            P1h.append(h_t[both].cpu())
                            Pc.append(c[both].cpu())
                    prev_s, prev_h, prev_ok = s_t.detach(), h_t, ok_st
                rec_idx += 1
            delta.grad = -(sign * drive) * mask
            opt.step()
            if max_delta:
                delta.data.clamp_(-max_delta, max_delta)  # vùng tin cậy: tránh s quá xa làm G tràn số (NaN)

    S_all, H_all, P_all = torch.cat(S, 0), torch.cat(H, 0), torch.cat(P, 0)
    gm, C_all, GR_all = torch.cat(GM, 0), torch.cat(C, 0), torch.cat(GR, 0)
    ok = torch.isfinite(H_all).all(1) & torch.isfinite(P_all).all(1) & torch.isfinite(S_all).all(1)
    ok_g = ok[gm] & torch.isfinite(GR_all).all(1)
    pairs = tuple(torch.cat(x, 0) for x in (P0s, P1s, P0h, P1h, Pc)) if (return_pairs and P0s) else None
    if bool(ok.all()) and bool(ok_g.all()):
        S_g = S_all if bool(gm.all()) else S_all[gm]
        res = (S_all, H_all, P_all, S_g, C_all, GR_all)
    else:
        print(f"  [cảnh báo] bỏ {int((~ok).sum())}/{len(ok)} điểm giá trị và {int((~ok_g).sum())}/{len(ok_g)} điểm gradient "
              f"không hữu hạn (NaN/inf).", flush=True)
        S_g = S_all[gm][ok_g]
        res = (S_all[ok], H_all[ok], P_all[ok], S_g, C_all[ok_g], GR_all[ok_g])
    return (*res, pairs) if return_pairs else res


def trajectory_eval(G, blackbox, agent, ws, cs, signs, mask, n_steps, lr, device, batch=8, max_delta=None):
    if max_delta is None:
        max_delta = _CFG["max_delta"]
    gains, beliefs = [], []
    for i in range(0, len(ws), batch):
        ws_b = ws[i:i + batch].to(device)
        c, sign = cs[i:i + batch].to(device), signs[i:i + batch].to(device)
        B = len(ws_b)
        idx = torch.arange(B, device=device)
        with torch.no_grad():
            base_styles = [st.detach() for st in G.synthesis.compute_styles(ws_b)]
            s0 = G.synthesis.styles_to_vector(base_styles).detach()
        delta = torch.zeros_like(s0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        for _ in range(n_steps):
            s_t = s0 + delta.detach() * mask
            if agent is None:
                _, _, drive = query_teacher(G, blackbox, s_t, base_styles, c, need_grad=True)
            else:
                drive = _agent_grad(agent, s_t, c, idx)
            delta.grad = -(sign * drive) * mask
            opt.step()
            if max_delta:
                delta.data.clamp_(-max_delta, max_delta)  # vùng tin cậy: tránh s quá xa làm G tràn số (NaN)
        s_T = s0 + delta.detach() * mask
        _, lg0, _ = query_teacher(G, blackbox, s0, base_styles, c, need_grad=False)
        _, lgT, _ = query_teacher(G, blackbox, s_T, base_styles, c, need_grad=False)
        gains.append((sign.squeeze(1) * (lgT[idx, c] - lg0[idx, c])).cpu())
        if agent is not None:
            with torch.no_grad():
                beliefs.append((sign.squeeze(1) * (agent(s_T)[idx, c] - agent(s0)[idx, c])).cpu())
    return torch.cat(gains), (torch.cat(beliefs) if beliefs else None)


def _fmean(x):
    x = x[torch.isfinite(x)]
    return x.mean().item() if len(x) else float("nan")


def traj_metrics(gain_ag, belief_ag, gain_bb):
    eff = _fmean(gain_ag) / max(_fmean(gain_bb), 1e-6) # hiệu suất so với blackbox dẫn đường
    infl = _fmean(belief_ag) / max(_fmean(gain_ag), 1e-3) # độ tự tin quá mức (1 = chuẩn)
    pos = (gain_ag > 0).float().mean().item() # tỉ lệ mẫu đi đúng chiều
    return eff, infl, pos


def grad_match_loss(grad_ag, g_bb, mask, lw_norm, lw_sign):
    ga, gb = grad_ag * mask, g_bb.float() * mask
    cos = F.cosine_similarity(ga, gb, dim=1)
    # Dùng sqrt(x + eps) thay cho norm()/sqrt(): đạo hàm của norm/sqrt tại 0 là NaN và sẽ làm hỏng toàn bộ trọng số
    na = (ga.pow(2).sum(dim=1) + 1e-12).sqrt()
    nb = (gb.pow(2).sum(dim=1) + 1e-12).sqrt()
    log_ratio = na.log() - nb.log()
    n_active = mask.sum().clamp_min(1.0)
    scale = ((ga.pow(2).sum(dim=1, keepdim=True) + 1e-12) / n_active).sqrt()
    gb_abs = gb.abs().sum(dim=1).clamp_min(1e-8)
    eff_soft = (gb * torch.tanh(3.0 * ga / scale)).sum(dim=1) / gb_abs
    loss = (1.0 - cos).mean() + lw_norm * log_ratio.square().mean() + lw_sign * (1.0 - eff_soft).mean()
    with torch.no_grad():
        eff_hard = (gb * torch.sign(ga)).sum(dim=1) / gb_abs
    return loss, cos.mean().detach(), log_ratio.abs().mean().detach(), eff_hard.mean()


def eval_grad_set(agent, loader, mask, device, single_class=None):
    agent.eval()
    bb_head = getattr(agent, "bb_head", agent.head)
    cos_all, lr_all, mae_all, eff_all = [], [], [], []
    for s_b, c_b, g_b, h_b in loader:
        s_b, c_b, g_b, h_b = (t.to(device) for t in (s_b, c_b, g_b, h_b))
        if hasattr(agent, "predict_grad"):
            with torch.no_grad():
                lg = agent(s_b)
                g_ag = agent.predict_grad(s_b, c_b)
        else:
            s_b = s_b.requires_grad_(True)
            with torch.enable_grad():
                lg = agent(s_b)
                idx = torch.arange(len(s_b), device=device)
                g_ag = torch.autograd.grad(lg[idx, c_b].sum(), s_b)[0]
        ga, gb = g_ag.detach() * mask, g_b * mask
        cos_all.append(F.cosine_similarity(ga, gb, dim=1).cpu())
        lr_all.append((ga.norm(dim=1).clamp_min(1e-6).log() - gb.norm(dim=1).clamp_min(1e-6).log()).abs().cpu())
        eff_all.append(((gb * torch.sign(ga)).sum(dim=1) / gb.abs().sum(dim=1).clamp_min(1e-8)).cpu())
        with torch.no_grad():
            diff_lg = (lg.detach() - bb_head(h_b)).abs()
            mae_all.append((diff_lg[:, single_class] if single_class is not None else diff_lg.mean(dim=1)).cpu())
    return tuple(torch.cat(x).mean().item() for x in (cos_all, lr_all, mae_all, eff_all))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sg2-ckpt", required=True, help="Đường dẫn weights-*.pt từ Giai đoạn 1")
    p.add_argument("--blackbox-ckpt", required=True, help="Checkpoint mô hình hộp đen cần giải thích")
    p.add_argument("--data", required=True, help="Thư mục ảnh hoặc file .csv tập huấn luyện")
    p.add_argument("--csv-path-col", default="path")
    p.add_argument("--csv-filter", default=None)
    p.add_argument("--csv-root", default="")
    p.add_argument("--out", default="agent.pt", help="Đường dẫn lưu trọng số Agent tốt nhất")
    p.add_argument("--log", default=None, help="Đường dẫn file log (mặc định: log.txt cùng thư mục --out)")
    p.add_argument("--resume", default=None, help="Đường dẫn checkpoint để resume hoặc 'latest'")
    p.add_argument("--mode", default="bernoulli", choices=["bernoulli", "softmax"])
    p.add_argument("--n-syn", type=int, default=4000)
    p.add_argument("--n-mix", type=int, default=4000)
    p.add_argument("--n-grad", type=int, default=None, help="(bỏ qua, giữ để tương thích notebook cũ)")
    p.add_argument("--max-delta", type=float, default=1.5, help="Chặn |delta| mỗi tọa độ trong mọi rollout (0 = tắt)")
    p.add_argument("--cache-path", default=None, help="Lưu/nạp dữ liệu sau bước thu thập và rollout teacher (đặt NGOÀI thư mục đồng bộ Hub)")
    # Kiến trúc
    p.add_argument("--arch", default="dual_resmlp", choices=["dual_resmlp", "sparse_feature"])
    p.add_argument("--bottleneck-dim", type=int, default=512)
    p.add_argument("--bottleneck-depth", type=int, default=2, help="Số lớp ẩn của nhánh phi tuyến")
    p.add_argument("--dropout", type=float, default=0.0, help="0 để gradient khớp không bị nhiễu bởi dropout")
    p.add_argument("--softplus-beta", type=float, default=5.0)
    p.add_argument("--min-scale", type=float, default=0.1)
    p.add_argument("--no-cap", action="store_true", help="Tắt trần mềm cho đặc trưng")
    p.add_argument("--cap-pct", type=float, default=0.999)
    p.add_argument("--cap-margin", type=float, default=1.2)
    # Huấn luyện
    p.add_argument("--min-res", type=int, default=32, help="PHẢI bằng --min-res lúc chạy counterfactual")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--grad-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--clip", type=float, default=5.0, help="Cắt chuẩn gradient khi train (double-backward có thể nhảy vọt)")
    p.add_argument("--lw-feat", type=float, default=1.0)
    p.add_argument("--lw-logit", type=float, default=1.0)
    p.add_argument("--lw-grad", type=float, default=1.0)
    p.add_argument("--lw-gnorm", type=float, default=0.5)
    p.add_argument("--lw-gsign", type=float, default=1.0, help="Trọng số hiệu suất dấu gradient (tương ứng bước Adam đầu)")
    p.add_argument("--lw-path", type=float, default=1.0, help="Trọng số nhất quán Δlogit dọc quỹ đạo rollout")
    p.add_argument("--lw-l1", type=float, default=1e-4)
    p.add_argument("--max-pos-weight", type=float, default=8.0)
    # Rollout teacher
    p.add_argument("--n-roll", type=int, default=2000)
    p.add_argument("--roll-steps", type=int, default=30)
    p.add_argument("--roll-lr", type=float, default=0.05, help="PHẢI bằng --lr lúc chạy counterfactual")
    p.add_argument("--roll-every", type=int, default=1, help="Ghi lại một điểm sau mỗi N bước (1 = miễn phí vì đã tính sẵn)")
    p.add_argument("--roll-batch", type=int, default=8)
    p.add_argument("--n-val-roll", type=int, default=100)
    p.add_argument("--focus-classes", default="", help="Danh sách chỉ số lớp ưu tiên, ví dụ '10' hoặc '2,10'")
    p.add_argument("--focus-prob", type=float, default=0.5)
    p.add_argument("--single-class", type=int, default=None, help="Chuyên biệt hóa head & loss cho 1 lớp (vd: 10)")
    # DAgger
    p.add_argument("--dagger-rounds", type=int, default=4)
    p.add_argument("--dagger-start", type=int, default=8)
    p.add_argument("--dagger-every", type=int, default=7)
    p.add_argument("--n-dagger", type=int, default=1000)
    p.add_argument("--dagger-steps", type=int, default=60, help="Độ dài rollout bằng agent, nên gần số bước lúc triển khai")
    p.add_argument("--dagger-record-every", type=int, default=2)
    p.add_argument("--dagger-grad-every", type=int, default=4, help="Lấy gradient thật ở mỗi N điểm được ghi")
    # Đánh giá quỹ đạo (không truy vấn blackbox khi agent dẫn đường)
    p.add_argument("--n-eval-traj", type=int, default=96)
    p.add_argument("--eval-steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    _CFG["max_delta"] = args.max_delta if args.max_delta > 0 else None

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    log_path = args.log or os.path.join(os.path.dirname(args.out) or ".", "log.txt")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if args.n_grad is not None:
        log("Lưu ý: --n-grad đã bị thay bằng --n-roll; tham số --n-grad bị bỏ qua.")

    focus = [int(x) for x in args.focus_classes.split(",") if x.strip()] or None
    tc = args.single_class
    if tc is not None:
        focus = [tc]
        args.focus_prob = 1.0
        log(f"Chế độ chuyên biệt lớp {tc} (100% rollout & loss ưu tiên cho lớp {tc}).")
    device = torch.device(args.device)
    G, E, sg2_args = load_ge_from_checkpoint(args.sg2_ckpt, device)
    blackbox = ClassifierKL(args.blackbox_ckpt, mode=args.mode).to(device).eval()

    files = list_images(args.data, args.csv_path_col, args.csv_filter, args.csv_root)
    ds = XrayDataset(files, sg2_args["img_res"], sg2_args["img_channels"])
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    cache = None
    if args.cache_path and os.path.isfile(args.cache_path):
        log(f"Nạp cache dữ liệu từ {args.cache_path} (bỏ qua bước thu thập và rollout teacher)...")
        cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)

    if cache is None:
        log("Đang trích xuất StyleSpace, đặc trưng 1024-d và nhãn mềm từ ảnh render G(s)...")
        (S_tr, P_tr, H_tr, S_val, P_val, H_val, s_mean, s_std, ws_tr_all, ws_val) = collect_stylespace_dataset(
            G, E, blackbox, loader, args.n_syn, args.n_mix, args.mode, device
        )
    else:
        S_tr, P_tr, H_tr = cache["S_tr"], cache["P_tr"], cache["H_tr"]
        S_val, P_val, H_val = cache["S_val"], cache["P_val"], cache["H_val"]
        s_mean, s_std = cache["s_mean"], cache["s_std"]
        ws_tr_all, ws_val = cache["ws_tr_all"], cache["ws_val"]

    feat_dim = H_tr.shape[1]
    num_classes = P_tr.shape[1]
    if args.arch == "dual_resmlp":
        agent = DualHeadGradientAgent(
            G.synthesis.style_space_dim,
            num_classes,
            feat_dim=feat_dim,
            hidden_dim=args.bottleneck_dim,
            depth=args.bottleneck_depth,
            dropout=args.dropout,
        ).to(device)
    else:
        agent = SparseFeatureAgent(
            G.synthesis.style_space_dim,
            num_classes,
            feat_dim=feat_dim,
            bottleneck_dim=args.bottleneck_dim,
            dropout=args.dropout,
            softplus_beta=args.softplus_beta,
            bottleneck_depth=args.bottleneck_depth,
        ).to(device)
    agent.set_stats(s_mean.to(device), s_std.to(device), min_scale=args.min_scale)
    agent.set_frozen_head(blackbox.net.classifier)

    # Mask các chiều được phép sửa: GIỐNG HỆT lúc chạy counterfactual
    infer_mask = agent.active_mask * build_layer_mask(G.synthesis, min_res=args.min_res, device=device)

    use_grad = args.lw_grad > 0 and args.n_roll > 0
    S_g = C_g = G_g = None
    val_pack = None
    pair_pack = None
    n_ev = min(args.n_eval_traj, len(ws_val))

    def save_cache():
        if not args.cache_path:
            return
        os.makedirs(os.path.dirname(args.cache_path) or ".", exist_ok=True)
        torch.save(dict(S_tr=S_tr, P_tr=P_tr, H_tr=H_tr, S_val=S_val, P_val=P_val, H_val=H_val,
                        s_mean=s_mean, s_std=s_std, ws_tr_all=ws_tr_all, ws_val=ws_val,
                        S_g=S_g, C_g=C_g, G_g=G_g, val_pack=val_pack, pair_pack=pair_pack,
                        ev=(ev_ws, ev_c, ev_sign), gain_bb=gain_bb), args.cache_path + ".tmp")
        os.replace(args.cache_path + ".tmp", args.cache_path)
        log(f"Đã lưu cache dữ liệu tại {args.cache_path}")

    if cache is None:
        if use_grad:
            n_base = min(args.n_roll, len(ws_tr_all))
            log(f"Rollout teacher: {n_base} điểm gốc x {args.roll_steps} bước (ghi mỗi {args.roll_every} bước, gradient thật ở mọi điểm)...")
            base = torch.randperm(len(ws_tr_all))[:args.n_roll]
            S_n, H_n, P_n, S_g, C_g, G_g, pair_pack = rollout_and_label(
                G, blackbox, ws_tr_all, base, infer_mask, args.roll_steps, args.roll_lr, args.roll_every,
                args.mode, device, num_classes, agent=None, batch=args.roll_batch, focus=focus, focus_prob=args.focus_prob,
                return_pairs=True,
            )
            S_tr, P_tr, H_tr = torch.cat([S_tr, S_n]), torch.cat([P_tr, P_n]), torch.cat([H_tr, H_n])
            del S_n, H_n, P_n
            if pair_pack is not None and len(pair_pack[0]) > 25000:
                keep = torch.randperm(len(pair_pack[0]))[:25000]
                pair_pack = tuple(t[keep] for t in pair_pack)
            log(f"  thêm {len(S_g)} điểm ngoài đa tạp (có gradient thật của blackbox).")

            vb = torch.randperm(len(ws_val))[:args.n_val_roll]
            _, H_v, _, S_vg, C_vg, G_vg = rollout_and_label(
                G, blackbox, ws_val, vb, infer_mask, args.roll_steps, args.roll_lr, args.roll_every,
                args.mode, device, num_classes, agent=None, batch=args.roll_batch,
                focus=focus, focus_prob=args.focus_prob,
            )
            # tập val teacher: nếu không có điểm nào bị loại thì H_v thẳng hàng với S_vg
            if len(H_v) == len(S_vg):
                val_pack = (S_vg, C_vg, G_vg, H_v)
            else:
                log("  [cảnh báo] tập val teacher có điểm bị loại, bỏ qua val_gcos/val_geff.")

        # Tập đánh giá quỹ đạo cố định (cùng lớp, cùng chiều) + mức tham chiếu khi blackbox dẫn đường
        ev_idx = torch.randperm(len(ws_val))[:n_ev]
        ev_ws = ws_val[ev_idx]
        gen = torch.Generator().manual_seed(1234)
        ev_c = torch.randint(0, num_classes, (n_ev,), generator=gen)
        if focus:
            fc = torch.tensor(focus)
            pick = torch.rand(n_ev, generator=gen) < args.focus_prob
            ev_c = torch.where(pick, fc[torch.randint(0, len(fc), (n_ev,), generator=gen)], ev_c)
        ev_sign = torch.randint(0, 2, (n_ev, 1), generator=gen).float() * 2.0 - 1.0
        log(f"Đo mức tham chiếu: blackbox dẫn đường {args.eval_steps} bước trên {n_ev} mẫu...")
        gain_bb, _ = trajectory_eval(G, blackbox, None, ev_ws, ev_c, ev_sign, infer_mask, args.eval_steps, args.roll_lr, device)
        save_cache()
    else:
        S_g, C_g, G_g = cache["S_g"], cache["C_g"], cache["G_g"]
        val_pack = cache["val_pack"]
        pair_pack = cache.get("pair_pack")
        ev_ws, ev_c, ev_sign = cache["ev"]
        gain_bb = cache["gain_bb"]
        cache = None
    log(f"  tăng logit thật trung bình khi blackbox dẫn đường: {_fmean(gain_bb):.3f}")
    val_grad_loader = DataLoader(TensorDataset(*val_pack), batch_size=64, shuffle=False) if val_pack is not None else None

    if not args.no_cap and hasattr(agent, "set_h_cap"):
        k = int(args.cap_pct * (len(H_tr) - 1))
        h_cap = torch.sort(H_tr, dim=0).values[k] * args.cap_margin
        agent.set_h_cap(h_cap.to(device))
        log(f"Trần đặc trưng: trung vị h_max={h_cap.median().item():.3f}, lớn nhất={h_cap.max().item():.3f}")

    def make_loaders():
        tl = DataLoader(TensorDataset(S_tr, P_tr, H_tr), batch_size=args.batch, shuffle=True)
        gl = DataLoader(TensorDataset(S_g, C_g, G_g), batch_size=args.grad_batch, shuffle=True) if S_g is not None else None
        pl = DataLoader(TensorDataset(*pair_pack), batch_size=args.grad_batch, shuffle=True) if (pair_pack is not None and args.lw_path > 0) else None
        return tl, gl, pl

    train_loader, grad_loader, pair_loader = make_loaders()
    val_loader = DataLoader(TensorDataset(S_val, P_val, H_val), batch_size=args.batch, shuffle=False)

    trainable_params = [p_ for p_ in agent.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    if args.mode == "bernoulli":
        p_mean = P_tr.mean(dim=0).clamp(1e-4, 1.0 - 1e-4)
        pos_weight = ((1.0 - p_mean) / p_mean).clamp(1.0, args.max_pos_weight).to(device)
    else:
        pos_weight = None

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
            for _ in range(start_ep - 1):
                sched.step()
            log(f"Resume từ {resume_path} (epoch={start_ep - 1}, best_val={best_val:.4f}). "
                f"Lưu ý: dữ liệu DAgger của các vòng trước không được lưu, chỉ các vòng còn lại trong lịch trình sẽ chạy.")
        else:
            log(f"Không tìm thấy checkpoint resume tại {resume_path}, bắt đầu train từ đầu.")

    dagger_epochs = {args.dagger_start + k * args.dagger_every for k in range(args.dagger_rounds)} if use_grad else set()

    for ep in range(start_ep, args.epochs + 1):
        if ep in dagger_epochs:
            log(f"[DAgger] epoch {ep}: rollout {args.dagger_steps} bước bằng agent hiện tại ({args.n_dagger} điểm gốc)...")
            agent.eval()
            base = torch.randperm(len(ws_tr_all))[:args.n_dagger]
            S_n, H_n, P_n, S_gn, C_gn, G_gn, pair_n = rollout_and_label(
                G, blackbox, ws_tr_all, base, infer_mask, args.dagger_steps, args.roll_lr, args.dagger_record_every,
                args.mode, device, num_classes, agent=agent, batch=args.roll_batch, grad_every=args.dagger_grad_every,
                focus=focus, focus_prob=args.focus_prob, return_pairs=True,
            )
            S_tr, P_tr, H_tr = torch.cat([S_tr, S_n]), torch.cat([P_tr, P_n]), torch.cat([H_tr, H_n])
            S_g, C_g, G_g = torch.cat([S_g, S_gn]), torch.cat([C_g, C_gn]), torch.cat([G_g, G_gn])
            if pair_n is not None:
                if len(pair_n[0]) > 12500:
                    kn = torch.randperm(len(pair_n[0]))[:12500]
                    pair_n = tuple(t[kn] for t in pair_n)
                if pair_pack is not None and len(pair_pack[0]) > 12500:
                    ko = torch.randperm(len(pair_pack[0]))[:12500]
                    pair_pack = tuple(t[ko] for t in pair_pack)
                pair_pack = pair_n if pair_pack is None else tuple(torch.cat([a, b], 0) for a, b in zip(pair_pack, pair_n))
            del S_n, H_n, P_n, S_gn, C_gn, G_gn, pair_n
            import gc; gc.collect()
            train_loader, grad_loader, pair_loader = make_loaders()
            log(f"[DAgger] tổng điểm giá trị: {len(S_tr)}; tổng điểm có gradient: {len(S_g)}.")

        agent.train()
        tr_kl = tr_feat = tr_logit = tr_grad = tr_gcos = tr_glr = tr_geff = 0.0
        n_seen = 0
        n_skipped = 0
        dbg = {"n": 0}
        grad_iter = iter(grad_loader) if grad_loader is not None else None
        pair_iter = iter(pair_loader) if pair_loader is not None else None

        for s_b, p_b, h_b in train_loader:
            s_b, p_b, h_b = s_b.to(device), p_b.to(device), h_b.to(device)
            if not (torch.isfinite(p_b).all() and torch.isfinite(h_b).all() and torch.isfinite(s_b).all()):
                n_skipped += 1  # NaN/inf làm binary_cross_entropy kích hoạt device-side assert
                continue
            logits, h_hat = agent.forward_with_features(s_b)
            gstats = None

            if args.mode == "softmax":
                kl = (p_b * (p_b.clamp_min(1e-7).log() - F.log_softmax(logits, dim=1))).sum(dim=1).mean()
            else:
                bce = F.binary_cross_entropy_with_logits(logits, p_b, reduction="none")
                ent = F.binary_cross_entropy(p_b.clamp(1e-7, 1 - 1e-7), p_b, reduction="none")
                w = 1.0 + (pos_weight - 1.0) * p_b
                kl_per = w * (bce - ent)
                kl = (kl_per[:, tc].mean() + 0.05 * kl_per.mean()) if tc is not None else kl_per.mean()

            loss_feat = F.l1_loss(h_hat, h_b) if args.lw_feat > 0 else torch.zeros((), device=device)
            with torch.no_grad():
                lg_bb = getattr(agent, "bb_head", agent.head)(h_b)  # head đóng băng = classifier thật, nên đây chính là logit của blackbox
            loss_logit = (
                (F.smooth_l1_loss(logits[:, tc], lg_bb[:, tc]) + 0.05 * F.smooth_l1_loss(logits, lg_bb))
                if tc is not None else F.smooth_l1_loss(logits, lg_bb)
            )
            loss_l1 = agent.l1_weight_penalty()
            loss = kl + args.lw_feat * loss_feat + args.lw_logit * loss_logit + args.lw_l1 * loss_l1

            if pair_iter is not None:
                try:
                    s0_p, s1_p, h0_p, h1_p, c_p = next(pair_iter)
                except StopIteration:
                    pair_iter = iter(pair_loader)
                    s0_p, s1_p, h0_p, h1_p, c_p = next(pair_iter)
                s0_p, s1_p, h0_p, h1_p, c_p = s0_p.to(device), s1_p.to(device), h0_p.to(device), h1_p.to(device), c_p.to(device)
                lg0_p, lg1_p = agent(s0_p), agent(s1_p)
                with torch.no_grad():
                    bb_h = getattr(agent, "bb_head", agent.head)
                    d_lg_bb = bb_h(h1_p) - bb_h(h0_p)
                loss_path = (
                    F.smooth_l1_loss((lg1_p - lg0_p)[:, tc], d_lg_bb[:, tc])
                    if tc is not None else F.smooth_l1_loss(lg1_p - lg0_p, d_lg_bb)
                )
                if hasattr(agent, "predict_grad"):
                    g_p = agent.predict_grad(s0_p, c_p) * infer_mask
                    ds = (s1_p - s0_p) * infer_mask
                    pred_dl = (g_p * ds).sum(dim=1)
                    rp = torch.arange(len(c_p), device=device)
                    head_dl = (lg1_p - lg0_p)[rp, c_p]
                    loss_path = loss_path + 0.5 * F.smooth_l1_loss(head_dl, pred_dl.detach()) + 0.25 * F.smooth_l1_loss(pred_dl, d_lg_bb[rp, c_p])
                loss = loss + args.lw_path * loss_path

            if grad_iter is not None:
                try:
                    s_g, c_g, g_bb = next(grad_iter)
                except StopIteration:
                    grad_iter = iter(grad_loader)
                    s_g, c_g, g_bb = next(grad_iter)
                if hasattr(agent, "predict_grad"):
                    s_g, c_g, g_bb = s_g.to(device), c_g.to(device), g_bb.to(device)
                    grad_ag = agent.predict_grad(s_g, c_g)
                else:
                    s_g = s_g.to(device).requires_grad_(True)
                    c_g, g_bb = c_g.to(device), g_bb.to(device)
                    logits_g = agent(s_g)
                    row_idx = torch.arange(len(s_g), device=device)
                    grad_ag = torch.autograd.grad(logits_g[row_idx, c_g].sum(), s_g, create_graph=True)[0]
                loss_grad, g_cos, g_lr, g_eff = grad_match_loss(grad_ag, g_bb, infer_mask, args.lw_gnorm, args.lw_gsign)
                loss = loss + args.lw_grad * loss_grad
                gstats = (loss_grad.item(), g_cos.item(), g_lr.item(), g_eff.item())

            def _report(tag, gn=float("nan")):
                if dbg["n"] < 5:  # chỉ in vài lần đầu để biết thành phần nào hỏng
                    dbg["n"] += 1
                    log(f"[NaN] {tag}: kl={kl.item():.4g} feat={loss_feat.item():.4g} logit={loss_logit.item():.4g} "
                        f"grad_loss={(gstats[0] if gstats else float('nan')):.4g} gnorm={gn:.4g} "
                        f"max|s|={s_b.abs().max().item():.3g} max|h|={h_b.abs().max().item():.3g} max|p|={p_b.abs().max().item():.3g}")

            if not torch.isfinite(loss):
                n_skipped += 1
                _report("loss không hữu hạn")
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Kiểm tra gradient TRƯỚC khi cập nhật: loss hữu hạn vẫn có thể cho gradient NaN, và một bước như vậy
            # làm toàn bộ trọng số thành NaN (khi đó mọi batch sau đều bị bỏ)
            gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, args.clip if args.clip > 0 else float("inf"))
            if not torch.isfinite(gnorm):
                n_skipped += 1
                _report("gradient không hữu hạn", float(gnorm))
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            if gstats is not None:
                tr_grad += gstats[0] * len(s_b)
                tr_gcos += gstats[1] * len(s_b)
                tr_glr += gstats[2] * len(s_b)
                tr_geff += gstats[3] * len(s_b)
            tr_kl += kl.item() * len(s_b)
            tr_feat += loss_feat.item() * len(s_b)
            tr_logit += loss_logit.item() * len(s_b)
            n_seen += len(s_b)
        sched.step()

        if n_seen == 0:
            raise RuntimeError(f"Epoch {ep}: mọi batch đều bị bỏ vì không hữu hạn (skipped={n_skipped}). "
                               f"Dừng để không lưu checkpoint hỏng; xem các dòng [NaN] ở trên.")
        if not all(bool(torch.isfinite(p_).all()) for p_ in agent.parameters()):
            raise RuntimeError(f"Epoch {ep}: trọng số agent chứa NaN/inf. Không lưu checkpoint.")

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
                    if tc is not None:
                        kl = (bce - ent)[:, tc].mean()
                        agree += ((torch.sigmoid(logits[:, tc]) > 0.5) == (p_b[:, tc] > 0.5)).float().sum().item()
                    else:
                        kl = (bce - ent).mean()
                        agree += ((torch.sigmoid(logits) > 0.5) == (p_b > 0.5)).float().mean().item() * len(s_b)
                val_kl += kl.item() * len(s_b)
                val_feat += (F.l1_loss(h_hat, h_b).item() if args.lw_feat > 0 else 0.0) * len(s_b)
                total += len(s_b)

        val_kl /= total
        val_feat /= total
        if val_grad_loader is not None:
            v_cos, v_lr, v_mae, v_eff = eval_grad_set(agent, val_grad_loader, infer_mask, device, single_class=tc)
        else:
            v_cos, v_lr, v_mae, v_eff = 1.0, 0.0, 0.0, 1.0

        # Thước đo chính: agent TỰ dẫn đường (không truy vấn blackbox), rồi đo logit thật
        gain_ag, bel_ag = trajectory_eval(G, blackbox, agent, ev_ws, ev_c, ev_sign, infer_mask,
                                          args.eval_steps, args.roll_lr, device)
        t_eff, t_infl, t_pos = traj_metrics(gain_ag, bel_ag, gain_bb)
        val_score = (1.0 - t_eff) + 0.1 * abs(math.log(max(t_infl, 1e-3)))

        log(
            f"Epoch {ep:02d}/{args.epochs} | train_KL={tr_kl/n_seen:.4f} | feat_L1={tr_feat/n_seen:.4f} | logit={tr_logit/n_seen:.4f}"
            + (f" | grad_loss={tr_grad/n_seen:.4f} | gcos={tr_gcos/n_seen:.3f} | glogratio={tr_glr/n_seen:.3f}" if grad_loader is not None else "")
            + f" | val_KL={val_kl:.4f} | val_feat={val_feat:.4f} | agree={agree/total:.3f}"
            + (f" | val_gcos={v_cos:.3f} | val_glogratio={v_lr:.3f} | val_logit_mae={v_mae:.3f}" if val_grad_loader is not None else "")
            + (f" | geff={tr_geff/n_seen:.3f} | val_geff={v_eff:.3f}" if grad_loader is not None else "")
            + f" | traj_eff={t_eff:.3f} | traj_infl={t_infl:.2f} | traj_pos={t_pos:.2f}"
            + (f" | skipped={n_skipped}" if n_skipped else "")
        )

        meta = {
            "arch": args.arch,
            "agent": agent.state_dict(),
            "style_dim": G.synthesis.style_space_dim,
            "num_classes": num_classes,
            "feat_dim": feat_dim,
            "bottleneck_dim": args.bottleneck_dim,
            "bottleneck_depth": args.bottleneck_depth,
            "dropout": args.dropout,
            "use_cap": bool(getattr(agent, "use_cap", False)),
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

    log(f"Đã lưu Agent tốt nhất tại {args.out} (val_score={best_val:.4f}); epoch cuối ở {latest_path}")


if __name__ == "__main__":
    main()