import csv, glob, os, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
tmp = tempfile.mkdtemp()
rng = np.random.RandomState(0)
rows = []
os.makedirs(f"{tmp}/imgs")
for i in range(40):
    h, w = rng.randint(40, 70, size=2)
    yy, xx = np.mgrid[0:h, 0:w]
    a = 120 + 80 * np.exp(-(((yy - h / 2) / (h / 4)) ** 2 + ((xx - w / 2) / (w / 3)) ** 2)) + rng.randn(h, w) * 8
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f"{tmp}/imgs/{i:03d}.png")
    rows.append(dict(path=f"imgs/{i:03d}.png", split="cgan_train" if i < 30 else "cgan_eval"))
with open(f"{tmp}/images.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["path", "split"]); wr.writeheader(); wr.writerows(rows)

base = [sys.executable, f"{ROOT}/train.py", "--data", f"{tmp}/images.csv", "--csv-filter", "split=cgan_train",
        "--csv-root", tmp, "--img-res", "32", "--channel-base", "256", "--channel-max", "16", "--map-layers", "2",
        "--tick-kimg", "0.1", "--grid-ticks", "1", "--snap-ticks", "2", "--workers", "0", "--device", "cpu",
        "--lw-lpips", "0", "--batch", "8"]
def run(out, *extra):
    r = subprocess.run(base + ["--outdir", out, *extra], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout

out = f"{tmp}/run"
o = run(out, "--kimg", "0.4")
assert "ảnh huấn luyện: 30" in o, "lọc CSV sai"          # chỉ 30 ảnh cgan_train, không lẫn 10 ảnh cgan_eval
assert glob.glob(f"{out}/snapshot-latest.pt") and glob.glob(f"{out}/fakes*.png") and glob.glob(f"{out}/recon*.png")
print("huấn luyện + lọc CSV + lưu snapshot và ảnh: đạt")
o = run(out, "--kimg", "0.6", "--resume", "latest")
assert "Nối tiếp từ" in o and "0.4 kimg" in o and "kimg 0.6" in o
print("nối tiếp checkpoint: đạt")
o = run(f"{tmp}/acc", "--kimg", "0.2", "--batch-gpu", "4")
assert "1 GPU x 2 x 4" in o
print("cộng dồn gradient: đạt")
print("TẤT CẢ test_train ĐẠT")
