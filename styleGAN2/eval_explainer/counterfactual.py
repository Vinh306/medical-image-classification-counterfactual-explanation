import math

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from ..agent.agent import build_layer_mask, load_agent_from_checkpoint, load_ge_from_checkpoint

CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]


def resolve_target_idx(target, num_classes):
    if num_classes == 1:
        return 0
    if isinstance(target, int) or str(target).isdigit():
        idx = int(target)
        if not 0 <= idx < num_classes:
            raise ValueError(f"Chỉ số nhãn {idx} nằm ngoài [0, {num_classes - 1}].")
        return idx
    if target not in CHEXPERT_LABELS:
        raise ValueError(f"Nhãn '{target}' không hợp lệ. Chọn index 0..{num_classes - 1} hoặc một trong: {CHEXPERT_LABELS}")
    idx = CHEXPERT_LABELS.index(target)
    if idx >= num_classes:
        raise ValueError(f"Nhãn '{target}' (index {idx}) vượt quá num_classes={num_classes}.")
    return idx


def load_explainer(agent_ckpt=None, device="cpu", sg2_ckpt=None, use_ema=True, mode="bernoulli"):
    if agent_ckpt is not None:
        ck = torch.load(agent_ckpt, map_location="cpu", weights_only=False)
        sg2_path = sg2_ckpt or ck["sg2_ckpt"]
        mode = ck.get("mode", mode)
        blackbox_ckpt = ck.get("blackbox_ckpt")
        G, E, sg2_args = load_ge_from_checkpoint(sg2_path, device, use_ema=use_ema)
        agent = load_agent_from_checkpoint(ck, device)
        return G, E, agent, mode, sg2_args, blackbox_ckpt

    if not sg2_ckpt:
        raise ValueError("Cần truyền --sg2-ckpt khi không dùng --agent-ckpt.")
    G, E, sg2_args = load_ge_from_checkpoint(sg2_ckpt, device, use_ema=use_ema)
    return G, E, None, mode, sg2_args, None


@torch.no_grad()
def blackbox_prob(blackbox, x_m11, target_idx):
    logits = blackbox.net(blackbox._prep(x_m11))
    probs = torch.softmax(logits, dim=1) if blackbox.mode == "softmax" else torch.sigmoid(logits)
    return probs[:, target_idx]


def _predict_logits(G, base_styles, s, agent, blackbox, direct_blackbox, noise_mode):
    if direct_blackbox:
        img = G.synthesis.render(G.synthesis.vector_to_styles(s, base_styles), noise_mode=noise_mode)
        return blackbox.net(blackbox._prep(img))
    return agent(s)


def _random_aug(img):
    """EOT: biến đổi ngẫu nhiên khả vi (blur, resize xuống rồi lên, nhiễu nhỏ, dịch nhỏ) trước khi vào blackbox."""
    sigma = float(torch.empty(1).uniform_(0.5, 3.0))
    k = int(2 * math.ceil(3 * sigma) + 1)
    out = TF.gaussian_blur(img, [k, k], [sigma, sigma])
    f = float(torch.empty(1).uniform_(0.5, 1.0))
    if f < 0.99:
        h, w = out.shape[-2:]
        out = F.interpolate(out, scale_factor=f, mode="bilinear", antialias=True, align_corners=False)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
    out = out + 0.02 * torch.randn_like(out)
    dx, dy = torch.randint(-4, 5, (2,)).tolist()
    return torch.roll(out, shifts=(dy, dx), dims=(-2, -1))


def generate_counterfactual(
    G,
    E,
    agent,
    x_m11,
    target_idx,
    target_prob,
    mode="bernoulli",
    steps=50,
    lr=0.05,
    min_res=32,
    l1_weight=0.01,
    l2_weight=0.01,
    preserve_other_weight=0.1,
    noise_mode="const",
    blackbox=None,
    direct_blackbox=False,
    early_stop_tol=0.02,
    eot=False,
    residual=False,
    calibrate_every=0,
    max_delta=None,
    init_delta=None,
    return_delta=False,
    space="stylespace",
    ws_start=6,
):
    """eot: tối ưu với blur/resize/nhiễu/dịch ngẫu nhiên để buộc thay đổi bền (cần direct_blackbox, nên tăng steps).
    residual: ảnh đầu ra = x + G(s_cf) - G(s_0), giữ nguyên chi tiết ảnh gốc mà bản tái tạo làm mất (cần direct_blackbox).
    calibrate_every (chế độ agent, cần blackbox): cứ mỗi N bước hỏi blackbox thật (chỉ forward) để cộng offset hiệu chuẩn
    vào logit của agent, và chỉ dừng sớm khi blackbox thật xác nhận đã đạt mục tiêu. 0 = tắt.
    max_delta: chặn |delta| mỗi tọa độ (nên bằng --max-delta lúc huấn luyện agent) để không đi ra ngoài miền agent đã học."""
    if direct_blackbox and blackbox is None:
        raise ValueError("direct_blackbox=True yêu cầu truyền blackbox.")
    if not direct_blackbox and agent is None:
        raise ValueError("Cần truyền agent khi direct_blackbox=False.")
    if space == "wplus" and not direct_blackbox:
        raise ValueError("Chế độ space='wplus' hiện yêu cầu direct_blackbox=True.")
    if (eot or residual) and not direct_blackbox:
        raise ValueError("eot/residual chỉ hỗ trợ direct_blackbox=True (agent được huấn luyện trên ảnh tái tạo).")

    if calibrate_every > 0 and not direct_blackbox and blackbox is None:
        raise ValueError("calibrate_every > 0 yêu cầu truyền blackbox.")
    if direct_blackbox:
        calibrate_every = 0

    device = x_m11.device
    g_channels = getattr(G.synthesis, "img_channels", x_m11.shape[1])
    if x_m11.shape[1] == 1 and g_channels == 3:
        x_in = x_m11.repeat(1, 3, 1, 1)
    elif x_m11.shape[1] == 3 and g_channels == 1:
        x_in = x_m11.mean(dim=1, keepdim=True)
    else:
        x_in = x_m11

    with torch.no_grad():
        ws, _ = E(x_in)
        if space == "wplus":
            s0 = ws.detach()
            base_styles = None
            rec0 = G.synthesis.render(G.synthesis.compute_styles(s0), noise_mode=noise_mode) if residual else None
        else:
            base_styles = [st.detach() for st in G.synthesis.compute_styles(ws)]
            s0 = G.synthesis.styles_to_vector(base_styles).detach()
            rec0 = G.synthesis.render(base_styles, noise_mode=noise_mode) if residual else None

    def _img(s):
        styles = G.synthesis.compute_styles(s) if space == "wplus" else G.synthesis.vector_to_styles(s, base_styles)
        img = G.synthesis.render(styles, noise_mode=noise_mode)
        return (x_in + img - rec0).clamp(-1.0, 1.0) if residual else img

    def _logits(s, augment=False):
        if not direct_blackbox:
            return agent(s)
        img = _img(s)
        if augment:
            img = _random_aug(img)
        return blackbox.net(blackbox._prep(img))

    def _bb_logits(s):
        with torch.no_grad():
            return blackbox.net(blackbox._prep(_img(s)))

    offset = None
    with torch.no_grad():
        logits0 = _logits(s0)
        if calibrate_every > 0:
            offset = _bb_logits(s0) - logits0
            logits0 = logits0 + offset
        p0 = torch.softmax(logits0, dim=1) if mode == "softmax" else torch.sigmoid(logits0)

    if space == "wplus":
        mask = torch.zeros_like(s0)
        mask[:, ws_start:] = 1.0
    else:
        mask = build_layer_mask(G.synthesis, min_res=min_res, device=device)
        if not direct_blackbox and hasattr(agent, "active_mask"):
            mask = mask * agent.active_mask

    if isinstance(target_prob, (int, float)):
        t_prob = torch.full((x_in.shape[0],), float(target_prob), device=device)
    else:
        t_prob = target_prob.to(device).float()
    t_prob = t_prob.clamp(1e-4, 1.0 - 1e-4)

    if init_delta is None:
        delta = torch.zeros_like(s0, requires_grad=True)
    else:
        delta = init_delta.detach().to(device).clone().requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=lr)

    num_classes = p0.shape[1]
    other_cols = [c for c in range(num_classes) if c != target_idx]

    with torch.enable_grad():
        for step in range(steps):
            s = s0 + delta * mask
            if calibrate_every > 0 and step > 0 and step % calibrate_every == 0:
                with torch.no_grad():
                    offset = _bb_logits(s.detach()) - agent(s.detach())
            logits = _logits(s, augment=eot)
            if offset is not None:
                logits = logits + offset

            # Với EOT, logits bị nhiễu ngẫu nhiên nên không dùng để dừng sớm
            if early_stop_tol > 0 and not eot:
                with torch.no_grad():
                    cur_p = torch.softmax(logits, dim=1)[:, target_idx] if mode == "softmax" else torch.sigmoid(logits[:, target_idx])
                    reached = (cur_p - t_prob).abs().max().item() < early_stop_tol
                    stop = False
                    if reached:
                        if offset is None:
                            stop = True
                        else:
                            # agent hay tự tin quá mức: xác minh bằng blackbox thật trước khi dừng
                            offset = _bb_logits(s.detach()) - agent(s.detach())
                            chk = agent(s.detach()) + offset
                            true_p = torch.softmax(chk, dim=1)[:, target_idx] if mode == "softmax" else torch.sigmoid(chk[:, target_idx])
                            stop = (true_p - t_prob).abs().max().item() < early_stop_tol
                if stop:
                    break
                if reached and offset is not None:
                    logits = _logits(s, augment=False) + offset  # offset vừa cập nhật, tính lại có gradient

            if mode == "softmax":
                p_other0 = p0[:, other_cols]
                p_other_sum = p_other0.sum(dim=1, keepdim=True).clamp_min(1e-6)
                target_dist = torch.zeros_like(p0)
                target_dist[:, target_idx] = t_prob
                if other_cols:
                    target_dist[:, other_cols] = (1.0 - t_prob.unsqueeze(1)) * (p_other0 / p_other_sum)
                cls_loss = -(target_dist * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            else:
                cls_loss = F.binary_cross_entropy_with_logits(logits[:, target_idx], t_prob)
                if preserve_other_weight > 0 and other_cols:
                    other_loss = F.binary_cross_entropy_with_logits(logits[:, other_cols], p0[:, other_cols])
                    cls_loss = cls_loss + preserve_other_weight * other_loss

            prox_loss = l1_weight * delta.abs().mean() + l2_weight * delta.square().mean()

            if (not direct_blackbox) and hasattr(agent, "predict_grad"):
                if mode == "softmax":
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
            else:
                loss = cls_loss + prox_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
            opt.step()
            if max_delta:
                delta.data.clamp_(-max_delta, max_delta)  # vùng tin cậy, khớp với miền huấn luyện của agent

    with torch.no_grad():
        s_final = s0 + delta.detach() * mask
        img_out = _img(s_final).clamp(-1.0, 1.0)
        return (img_out, delta.detach()) if return_delta else img_out
