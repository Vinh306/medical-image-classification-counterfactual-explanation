import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader
from torchvision.models import inception_v3

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from styleGAN2.data import XrayDataset, list_images
from styleGAN2.encoder import Encoder
from styleGAN2.generator import Generator
from styleGAN2.losses import ClassifierKL, Perceptual

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def build_fid_net(ckpt_path=None, device="cpu"):
    if ckpt_path:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        num_classes = state["fc.weight"].shape[0]
        m = inception_v3(weights=None, aux_logits=False, num_classes=num_classes, transform_input=True)
        m.load_state_dict(state)
    else:
        m = inception_v3(weights="DEFAULT")
        m.aux_logits, m.AuxLogits = False, None
    m.fc = nn.Identity()
    return m.to(device).eval().requires_grad_(False)


def prepare_for_inception(x_m11):
    x01 = (x_m11.float().clamp(-1, 1) + 1.0) * 0.5
    if x01.shape[1] == 1:
        x01 = x01.repeat(1, 3, 1, 1)
    x = F.interpolate(x01, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor(_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def inception_features(net, x_m11):
    return net(prepare_for_inception(x_m11))


def activation_stats(feats):
    return feats.mean(axis=0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2, eps=1e-6):
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean))


def fid_from_features(real_feats, fake_feats):
    return frechet_distance(*activation_stats(real_feats), *activation_stats(fake_feats))


def _gaussian_window(channels, win_size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(win_size, device=device, dtype=dtype) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = torch.outer(g, g).view(1, 1, win_size, win_size)
    return w2d.repeat(channels, 1, 1, 1)


def compute_psnr(x_m11, rec_m11):
    x01 = (x_m11.float().clamp(-1, 1) + 1.0) * 0.5
    r01 = (rec_m11.float().clamp(-1, 1) + 1.0) * 0.5
    mse = (r01 - x01).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def compute_ssim(x_m11, rec_m11, win_size=11, sigma=1.5):
    x01 = (x_m11.float().clamp(-1, 1) + 1.0) * 0.5
    r01 = (rec_m11.float().clamp(-1, 1) + 1.0) * 0.5
    c = x01.shape[1]
    win = _gaussian_window(c, win_size, sigma, device=x01.device, dtype=x01.dtype)
    pad = win_size // 2
    mu_x = F.conv2d(x01, win, padding=pad, groups=c)
    mu_r = F.conv2d(r01, win, padding=pad, groups=c)
    mu_x2, mu_r2, mu_xr = mu_x * mu_x, mu_r * mu_r, mu_x * mu_r
    sig_x2 = F.conv2d(x01 * x01, win, padding=pad, groups=c) - mu_x2
    sig_r2 = F.conv2d(r01 * r01, win, padding=pad, groups=c) - mu_r2
    sig_xr = F.conv2d(x01 * r01, win, padding=pad, groups=c) - mu_xr
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu_xr + c1) * (2.0 * sig_xr + c2)
    den = (mu_x2 + mu_r2 + c1) * (sig_x2 + sig_r2 + c2)
    return (num / den).mean(dim=(1, 2, 3))


@torch.no_grad()
def eval_classifier_consistency(blackbox, x_m11, rec_m11):
    logits_x = blackbox.net(blackbox._prep(x_m11))
    logits_r = blackbox.net(blackbox._prep(rec_m11.clamp(-1, 1)))
    if blackbox.mode == "softmax":
        px = F.softmax(logits_x, dim=1)
        pr = F.softmax(logits_r, dim=1)
        kl = (px * (F.log_softmax(logits_x, dim=1) - F.log_softmax(logits_r, dim=1))).sum(dim=1)
        agree = (logits_r.argmax(1) == logits_x.argmax(1)).float()
        exact = agree
    else:
        px = torch.sigmoid(logits_x)
        pr = torch.sigmoid(logits_r)
        bce = F.binary_cross_entropy_with_logits(logits_r, px, reduction="none")
        ent = F.binary_cross_entropy_with_logits(logits_x, px, reduction="none")
        kl = (bce - ent).mean(dim=1)
        match = (pr > 0.5) == (px > 0.5)
        agree = match.float().mean(dim=1)
        exact = match.all(dim=1).float()
    prob_l1 = (pr - px).abs().mean(dim=1)
    return kl, agree, exact, prob_l1


def load_models(ckpt_path, device, use_ema=True, overrides=None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("args", {}))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
    img_res = cfg.get("img_res", 256)
    img_channels = cfg.get("img_channels", 1)
    common = dict(
        channel_base=cfg.get("channel_base", 32768),
        channel_max=cfg.get("channel_max", 512),
        num_fp16_res=cfg.get("num_fp16_res", 0),
    )
    G = Generator(
        img_res=img_res, img_channels=img_channels,
        mapping_layers=cfg.get("map_layers", 8),
        fused_modconv=cfg.get("fused_modconv", "inference_only"),
        **common,
    ).to(device)
    E = Encoder(img_res=img_res, img_channels=img_channels, num_ws=G.num_ws, **common).to(device)
    g_key = "G_ema" if use_ema and "G_ema" in ck else "G"
    e_key = "E_ema" if use_ema and "E_ema" in ck else "E"
    G.load_state_dict(ck[g_key])
    E.load_state_dict(ck[e_key])
    G.eval().requires_grad_(False)
    E.eval().requires_grad_(False)
    return G, E, img_res, img_channels


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint StyleGAN2+Encoder (snapshot-latest.pt hoặc weights-*.pt)")
    p.add_argument("--data", required=True, help="thư mục ảnh thật hoặc file .csv")
    p.add_argument("--csv-path-col", default="path", help="tên cột đường dẫn ảnh trong csv")
    p.add_argument("--csv-filter", default=None, help="lọc dòng csv, ví dụ split=cgan_eval")
    p.add_argument("--csv-root", default="", help="thư mục gốc nối vào đường dẫn trong csv")
    p.add_argument("--max-images", type=int, default=5000, help="số ảnh thật tối đa để tính FID")
    p.add_argument("--num-gen", type=int, default=None, help="số ảnh sinh từ nhiễu z (mặc định bằng số ảnh thật)")
    p.add_argument("--truncation-psi", type=float, default=1.0, help="truncation psi cho nhánh nhiễu G(z)")
    p.add_argument("--noise-mode", default="const", choices=["const", "random"], help="chế độ nhiễu tổng hợp")
    p.add_argument("--fid-net", default=None, help="checkpoint InceptionV3 đã fine-tune; bỏ trống = ImageNet")
    p.add_argument("--lpips", action="store_true", help="tính thêm LPIPS giữa ảnh thật và ảnh tái tạo")
    p.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"], help="backbone cho LPIPS")
    p.add_argument("--blackbox-ckpt", default=None, help="checkpoint mô hình hộp đen để đánh giá độ bảo toàn nhãn")
    p.add_argument("--mode", default="bernoulli", choices=["bernoulli", "softmax"], help="chế độ đầu ra của hộp đen")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--no-ema", action="store_true", help="dùng G/E thay vì G_ema/E_ema")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", default=None, help="lưu kết quả JSON ra file")
    p.add_argument("--img-res", type=int, default=None, help="ghi đè img_res nếu checkpoint không có args")
    p.add_argument("--img-channels", type=int, default=None, choices=[1, 3], help="ghi đè img_channels")
    return p


@torch.no_grad()
def main(argv=None):
    a = get_parser().parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    use_cuda = torch.cuda.is_available() if a.device == "auto" else a.device.startswith("cuda")
    device = torch.device("cuda" if use_cuda else "cpu")

    G, E, img_res, img_channels = load_models(
        a.ckpt, device, use_ema=not a.no_ema,
        overrides=dict(img_res=a.img_res, img_channels=a.img_channels),
    )
    fid_net = build_fid_net(a.fid_net, device=device)
    lpips_net = Perceptual(net=a.lpips_net).to(device) if a.lpips else None
    blackbox = ClassifierKL(a.blackbox_ckpt, mode=a.mode).to(device).eval() if a.blackbox_ckpt else None

    files = list_images(a.data, a.csv_path_col, a.csv_filter, a.csv_root, a.max_images)
    if len(files) < 2048:
        print(f"CẢNH BÁO: chỉ có {len(files)} ảnh (<2048) nên FID có thể kém tin cậy.", flush=True)
    ds = XrayDataset(files, img_res, img_channels)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                        pin_memory=device.type == "cuda")

    real_feats, rec_feats = [], []
    l1_sum = psnr_sum = ssim_sum = lpips_sum = 0.0
    kl_sum = agree_sum = exact_sum = prob_l1_sum = 0.0
    n_real = 0

    for x in loader:
        x = x.to(device, non_blocking=True)
        rec = G.synthesis(E(x)[0], noise_mode=a.noise_mode)
        real_feats.append(inception_features(fid_net, x).cpu())
        rec_feats.append(inception_features(fid_net, rec).cpu())
        l1_sum += (rec - x).abs().sum().item()
        psnr_sum += compute_psnr(x, rec).sum().item()
        ssim_sum += compute_ssim(x, rec).sum().item()
        if lpips_net is not None:
            lpips_sum += lpips_net(x, rec.clamp(-1, 1)).sum().item()
        if blackbox is not None:
            kl, agree, exact, prob_l1 = eval_classifier_consistency(blackbox, x, rec)
            kl_sum += kl.sum().item()
            agree_sum += agree.sum().item()
            exact_sum += exact.sum().item()
            prob_l1_sum += prob_l1.sum().item()
        n_real += x.shape[0]
    real_feats = torch.cat(real_feats).numpy().astype(np.float64)
    rec_feats = torch.cat(rec_feats).numpy().astype(np.float64)

    n_gen = a.num_gen or n_real
    gen_feats = []
    done = 0
    while done < n_gen:
        bs = min(a.batch_size, n_gen - done)
        z = torch.randn(bs, G.z_dim, device=device)
        fake = G(z, truncation_psi=a.truncation_psi, noise_mode=a.noise_mode)
        gen_feats.append(inception_features(fid_net, fake).cpu())
        done += bs
    gen_feats = torch.cat(gen_feats).numpy().astype(np.float64)

    results = {
        "ckpt": a.ckpt,
        "use_ema": not a.no_ema,
        "n_real": n_real,
        "n_gen": n_gen,
        "truncation_psi": a.truncation_psi,
        "fid_net": a.fid_net or "ImageNet",
        "FID_gen": fid_from_features(real_feats, gen_feats),
        "FID_rec": fid_from_features(real_feats, rec_feats),
        "L1_rec": l1_sum / (n_real * img_channels * img_res * img_res),
        "PSNR_rec": psnr_sum / n_real,
        "SSIM_rec": ssim_sum / n_real,
    }
    if lpips_net is not None:
        results["LPIPS_rec"] = lpips_sum / n_real
    if blackbox is not None:
        results.update({
            "blackbox_ckpt": a.blackbox_ckpt,
            "blackbox_mode": a.mode,
            "KL_rec": kl_sum / n_real,
            "Label_agree": agree_sum / n_real,
            "Prob_L1_rec": prob_l1_sum / n_real,
        })
        if a.mode == "bernoulli":
            results["Exact_match"] = exact_sum / n_real

    print(json.dumps(results, indent=2, ensure_ascii=False))
    if a.out_json:
        with open(a.out_json, "w") as fp:
            json.dump(results, fp, indent=2, ensure_ascii=False)
    return results


if __name__ == "__main__":
    main()
