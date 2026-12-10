import csv
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# Đọc và tiền xử lý ảnh về dải [-1.0, 1.0] cho StyleGAN2
def load_image(path, res=256, channels=1):
    mode = "L" if channels == 1 else "RGB"
    img = Image.open(path).convert(mode)
    if img.size != (res, res):
        w, h = img.size
        s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        img = img.crop((l, t, l + s, t + s)).resize((res, res), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)
    return x.unsqueeze(0) if channels == 1 else x.permute(2, 0, 1)


# Lấy danh sách đường dẫn ảnh từ thư mục hoặc file .csv
def list_images(data, csv_path_col="path", csv_filter=None, csv_root="", limit=None):
    if os.path.isdir(data):
        files = []
        for root, _, names in os.walk(data):
            for name in names:
                if os.path.splitext(name)[1].lower() in IMG_EXTS:
                    files.append(os.path.join(root, name))
        files.sort()
    elif data.lower().endswith(".csv"):
        with open(data, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if csv_filter:
            col, vals = csv_filter.split("=", 1)
            val_set = set(vals.split(","))
            rows = [r for r in rows if r[col] in val_set]
        files = [os.path.join(csv_root, r[csv_path_col]) for r in rows]
    else:
        raise ValueError(f"--data phải là thư mục hoặc file .csv: {data}")

    if limit:
        files = files[:limit]
    if not files:
        raise RuntimeError("Không tìm thấy ảnh nào. Kiểm tra --data, --csv-filter, --csv-root.")
    return files


class XrayDataset(Dataset):
    def __init__(self, files, res=256, channels=1):
        self.files = files
        self.res = res
        self.channels = channels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return load_image(self.files[i], self.res, self.channels)


# Lặp vô hạn và xáo trộn ngẫu nhiên qua từng vòng (hỗ trợ DDP theo rank/world)
class InfiniteSampler(Sampler):
    def __init__(self, n, rank=0, world=1, seed=0):
        self.n = n
        self.rank = rank
        self.world = world
        self.seed = seed

    def __iter__(self):
        rng = np.random.RandomState(self.seed)
        order = np.arange(self.n)
        rng.shuffle(order)
        idx = 0
        while True:
            i = idx % self.n
            if idx % self.world == self.rank:
                yield int(order[i])
            if i == self.n - 1:
                rng.shuffle(order)
            idx += 1