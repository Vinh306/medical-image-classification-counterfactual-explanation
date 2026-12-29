import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .counterfactual import blackbox_prob, generate_counterfactual

DEFAULT_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def _densify_trajectory(traj, sub_steps=2):
    if sub_steps <= 1 or traj.shape[0] < 2:
        return traj
    alphas = torch.linspace(0.0, 1.0, sub_steps + 1, device=traj.device, dtype=traj.dtype)[:-1]
    parts = [traj[:-1].unsqueeze(1) + alphas.view(1, -1, 1) * (traj[1:] - traj[:-1]).unsqueeze(1)]
    return torch.cat([parts[0].reshape(-1, traj.shape[1]), traj[-1:]], dim=0)


def _render_styles(G, base_styles, s_batch, noise_mode="const"):
    b = s_batch.shape[0]
    base_b = [st.expand(b, -1) if st.shape[0] == 1 else st for st in base_styles]
    return G.synthesis.render(G.synthesis.vector_to_styles(s_batch, base_b), noise_mode=noise_mode).clamp(-1.0, 1.0)


def _score_trajectory(G, blackbox, base_styles, traj, target_idx, noise_mode="const", batch_size=32):
    probs = []
    with torch.no_grad():
        for i in range(0, traj.shape[0], batch_size):
            imgs = _render_styles(G, base_styles, traj[i:i + batch_size], noise_mode=noise_mode)
            probs.append(blackbox_prob(blackbox, imgs, target_idx))
    return torch.cat(probs, dim=0)


def _score_trajectory_agent(agent, traj, target_idx, mode="bernoulli", batch_size=256):
    probs = []
    with torch.no_grad():
        for i in range(0, traj.shape[0], batch_size):
            logits = agent(traj[i:i + batch_size])
            p = torch.softmax(logits, dim=1) if mode == "softmax" else torch.sigmoid(logits)
            probs.append(p[:, target_idx])
    return torch.cat(probs, dim=0)


def progressive_counterfactuals(G, E, agent, blackbox, x_m11, target_idx, mode="bernoulli", levels=None, opt_cfg=None, selection_mode="per_level"):
    """Sinh phản thực theo từng mốc levels: 'per_level' (tối ưu trực tiếp từ s_0 tới từng mốc c), '2pole_bb', hoặc '2pole_agent'."""
    if selection_mode not in ("per_level", "2pole_bb", "2pole_agent"):
        raise ValueError(f"selection_mode không hợp lệ: '{selection_mode}'. Chọn 'per_level', '2pole_bb' hoặc '2pole_agent'.")
    if selection_mode == "2pole_agent" and agent is None:
        raise ValueError("selection_mode='2pole_agent' yêu cầu truyền agent.")

    levels = levels or DEFAULT_LEVELS
    opt_cfg = opt_cfg or {}

    if selection_mode == "per_level":
        xcs, preds = [], []
        with torch.no_grad():
            fx = blackbox_prob(blackbox, x_m11, target_idx)
        for c in levels:
            xc = generate_counterfactual(
                G, E, agent, x_m11, target_idx=target_idx, target_prob=float(c),
                mode=mode, blackbox=blackbox, **opt_cfg,
            )
            with torch.no_grad():
                p = blackbox_prob(blackbox, xc, target_idx)
            xcs.append((xc + 1.0) * 0.5)
            preds.append(p)
        return torch.stack(xcs, dim=1), torch.stack(preds, dim=1), fx
    traj_cfg = dict(opt_cfg)
    traj_cfg["early_stop_tol"] = 0.0
    noise_mode = traj_cfg.get("noise_mode", "const")

    all_xcs, all_preds, all_fx = [], [], []
    for b in range(x_m11.shape[0]):
        xb = x_m11[b:b + 1]
        _, traj_neg, base_styles = generate_counterfactual(
            G, E, agent, xb, target_idx=target_idx, target_prob=0.0,
            mode=mode, blackbox=blackbox, return_trajectory=True, **traj_cfg,
        )
        _, traj_pos, _ = generate_counterfactual(
            G, E, agent, xb, target_idx=target_idx, target_prob=1.0,
            mode=mode, blackbox=blackbox, return_trajectory=True, **traj_cfg,
        )

        cand_neg = _densify_trajectory(traj_neg[0], sub_steps=2)
        cand_pos = _densify_trajectory(traj_pos[0], sub_steps=2)

        with torch.no_grad():
            fx = blackbox_prob(blackbox, xb, target_idx)
            if selection_mode == "2pole_bb":
                probs_neg = _score_trajectory(G, blackbox, base_styles, cand_neg, target_idx, noise_mode=noise_mode)
                probs_pos = _score_trajectory(G, blackbox, base_styles, cand_pos, target_idx, noise_mode=noise_mode)
                split_val = fx[0].item()
            else:
                probs_neg = _score_trajectory_agent(agent, cand_neg, target_idx, mode=mode)
                probs_pos = _score_trajectory_agent(agent, cand_pos, target_idx, mode=mode)
                split_val = probs_neg[0].item()

            chosen_s = []
            for c in levels:
                if c <= split_val:
                    idx = torch.argmin((probs_neg - c).abs())
                    chosen_s.append(cand_neg[idx])
                else:
                    idx = torch.argmin((probs_pos - c).abs())
                    chosen_s.append(cand_pos[idx])

            s_chosen = torch.stack(chosen_s, dim=0)
            imgs_chosen = _render_styles(G, base_styles, s_chosen, noise_mode=noise_mode)
            preds = blackbox_prob(blackbox, imgs_chosen, target_idx)
            all_xcs.append((imgs_chosen + 1.0) * 0.5)
            all_preds.append(preds)
            all_fx.append(fx[0])

    return torch.stack(all_xcs, dim=0), torch.stack(all_preds, dim=0), torch.stack(all_fx, dim=0)


def difference_map(xcs01, blur_kernel=17, blur_sigma=5.0):
    import torchvision.transforms.functional as TF
    d = (xcs01[:, 0] - xcs01[:, -1]).abs().mean(dim=1, keepdim=True)
    if blur_kernel > 1 and blur_sigma > 0:
        d = TF.gaussian_blur(d, [blur_kernel, blur_kernel], [blur_sigma, blur_sigma])
    return d / d.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)


def _heat(d):
    import matplotlib
    cmap = matplotlib.colormaps["magma"]
    rgba = cmap(d.squeeze(0).cpu().numpy())
    return torch.from_numpy(rgba[..., :3]).permute(2, 0, 1).float()


def _to_rgb(t):
    t = t.detach().cpu()
    return t.repeat(3, 1, 1) if t.shape[0] == 1 else t


def save_strip_png(path: str, x01, xcs01, preds, fx, levels=None):
    save_grid_png(path, x01, xcs01, preds, fx, levels=levels, ncols=12)


def save_grid_png(path: str, x01, xcs01, preds, fx, levels=None, ncols=6, gap=8):
    levels = levels or DEFAULT_LEVELS
    d = difference_map(xcs01[None])[0]
    tiles = [_to_rgb(x01)] + [_to_rgb(t) for t in xcs01] + [0.4 * _to_rgb(x01) + 0.6 * _heat(d)]
    names = [f"Input f={fx:.2f}"] + [f"c={c:.2f} f={p:.2f}" for c, p in zip(levels, preds.tolist())]
    names.append("|x(c=0)-x(c=1)|")

    H, W = x01.shape[-2:]
    font_size = max(18, H // 12)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()
    text_h = font_size + 12
    nrows = (len(tiles) + ncols - 1) // ncols

    canvas_w = ncols * W + (ncols + 1) * gap
    canvas_h = nrows * (H + text_h) + (nrows + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 15, 15))
    draw = ImageDraw.Draw(canvas)

    for idx, (tile, title) in enumerate(zip(tiles, names)):
        r = idx // ncols
        c = idx % ncols
        tile_np = (tile.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        tile_img = Image.fromarray(tile_np)

        x_pos = gap + c * (W + gap)
        y_pos = gap + r * (H + text_h + gap)
        canvas.paste(tile_img, (x_pos, y_pos))
        draw.text((x_pos + 6, y_pos + H + 5), title, fill=(255, 255, 255), font=font)

    canvas.save(path, dpi=(300, 300))
