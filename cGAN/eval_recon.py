import argparse
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader

from classifier import load_target_classifier
from common import DEVICE, seed_everything, to_bin
from data import CXRDataset
from metrics import build_lpips_net, compute_lpips, compute_psnr
from models import load_explainer


@torch.no_grad()
def evaluate_reconstruction(df, X, f, lpips_net, bs, num_workers):
    loader = DataLoader(CXRDataset(df), batch_size=bs, shuffle=False, num_workers=num_workers)
    l1_sum = psnr_sum = lpips_sum = agree_sum = 0.0
    n_real = 0
    total_pixels = 0

    for x01, _ in loader:
        x01 = x01.to(DEVICE)
        x_m11 = x01 * 2.0 - 1.0
        logits_x = f.forward_all_logits(x01)
        fx = torch.sigmoid(logits_x[:, f.k])
        bin_x = to_bin(fx)
        rec_m11 = X(x_m11, bin_x).clamp(-1.0, 1.0)
        rec01 = (rec_m11 + 1.0) * 0.5
        logits_r = f.forward_all_logits(rec01)

        match = (torch.sigmoid(logits_r) > 0.5) == (torch.sigmoid(logits_x) > 0.5)
        agree_sum += match.float().mean(dim=1).sum().item()

        l1_sum += (rec_m11 - x_m11).abs().sum().item()
        psnr_sum += compute_psnr(x_m11, rec_m11).sum().item()
        if lpips_net is not None:
            lpips_sum += compute_lpips(lpips_net, x_m11, rec_m11).sum().item()

        n_real += x01.shape[0]
        total_pixels += x01.numel()

    results = {
        "n_real": n_real,
        "L1_rec": l1_sum / total_pixels,
        "PSNR_rec": psnr_sum / n_real,
        "Label_agree": agree_sum / n_real,
    }
    if lpips_net is not None:
        results["LPIPS_rec"] = lpips_sum / n_real
    return results


def main():
    p = argparse.ArgumentParser(description="Đánh giá chất lượng ảnh tái tạo của cGAN (L1, PSNR, LPIPS, Label_agree).")
    p.add_argument("--csv_path", required=True, help="File CSV chứa đường dẫn ảnh.")
    p.add_argument("--classifier_path", required=True, help="Checkpoint mô hình phân loại.")
    p.add_argument("--explainer_path", required=True, help="Checkpoint mô hình explainer cGAN.")
    p.add_argument("--target", default="covid19", help="Tên nhãn mục tiêu.")
    p.add_argument("--max_images", type=int, default=5000, help="Số ảnh tối đa để đánh giá.")
    p.add_argument("--lpips", action="store_true", help="Tính thêm LPIPS giữa ảnh thật và ảnh tái tạo.")
    p.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"], help="Backbone cho LPIPS.")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out_json", default="recon_results.json")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    seed_everything(a.seed)

    df = pd.read_csv(a.csv_path)
    if len(df) > a.max_images:
        df = df.sample(a.max_images, random_state=a.seed)

    f = load_target_classifier(a.classifier_path, a.target)
    X = load_explainer(a.explainer_path)
    lpips_net = build_lpips_net(a.lpips_net, device=DEVICE) if a.lpips else None

    results = evaluate_reconstruction(df, X, f, lpips_net, a.batch_size, a.num_workers)
    results["target"] = a.target
    print(json.dumps(results, indent=2, ensure_ascii=False))
    with open(a.out_json, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
