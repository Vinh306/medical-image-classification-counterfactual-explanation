import torch
import torch.nn.functional as F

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
):
    if direct_blackbox and blackbox is None:
        raise ValueError("direct_blackbox=True yêu cầu truyền blackbox.")
    if not direct_blackbox and agent is None:
        raise ValueError("Cần truyền agent khi direct_blackbox=False.")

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
        base_styles = [st.detach() for st in G.synthesis.compute_styles(ws)]
        s0 = G.synthesis.styles_to_vector(base_styles).detach()
        logits0 = _predict_logits(G, base_styles, s0, agent, blackbox, direct_blackbox, noise_mode)
        p0 = torch.softmax(logits0, dim=1) if mode == "softmax" else torch.sigmoid(logits0)

    mask = build_layer_mask(G.synthesis, min_res=min_res, device=device)
    if not direct_blackbox and hasattr(agent, "active_mask"):
        mask = mask * agent.active_mask

    if isinstance(target_prob, (int, float)):
        t_prob = torch.full((x_in.shape[0],), float(target_prob), device=device)
    else:
        t_prob = target_prob.to(device).float()
    t_prob = t_prob.clamp(1e-4, 1.0 - 1e-4)

    delta = torch.zeros_like(s0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    num_classes = p0.shape[1]
    other_cols = [c for c in range(num_classes) if c != target_idx]

    with torch.enable_grad():
        for _ in range(steps):
            s = s0 + delta * mask
            logits = _predict_logits(G, base_styles, s, agent, blackbox, direct_blackbox, noise_mode)

            if early_stop_tol > 0:
                with torch.no_grad():
                    cur_p = torch.softmax(logits, dim=1)[:, target_idx] if mode == "softmax" else torch.sigmoid(logits[:, target_idx])
                    if (cur_p - t_prob).abs().max().item() < early_stop_tol:
                        break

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
            loss = cls_loss + prox_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        s_final = s0 + delta.detach() * mask
        styles_cf = G.synthesis.vector_to_styles(s_final, base_styles)
        return G.synthesis.render(styles_cf, noise_mode=noise_mode).clamp(-1.0, 1.0)
