import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from styleGAN2 import distributed as dst
from styleGAN2.trainer import Trainer


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("đầu ra và dữ liệu")
    g.add_argument("--outdir", required=True, help="thư mục lưu kết quả (checkpoint, ảnh, log)")
    g.add_argument("--data", required=True, help="thư mục ảnh hoặc file .csv")
    g.add_argument("--csv-path-col", default="path", help="tên cột đường dẫn ảnh trong csv [path]")
    g.add_argument("--csv-filter", default=None, help="lọc dòng csv, ví dụ split=cgan_train (không dùng ảnh đánh giá!)")
    g.add_argument("--csv-root", default="", help="thư mục gốc nối vào đường dẫn trong csv")
    g.add_argument("--limit", type=int, default=None, help="chỉ dùng N ảnh đầu (để chạy thử)")
    g.add_argument("--img-res", type=int, default=256)
    g.add_argument("--img-channels", type=int, default=1, choices=[1, 3])

    g = p.add_argument_group("quy mô huấn luyện")
    g.add_argument("--batch", type=int, default=32, help="batch tổng trên mọi GPU [32]")
    g.add_argument("--batch-gpu", type=int, default=None, help="batch cho mỗi lượt trên mỗi GPU (nhỏ hơn để tiết kiệm bộ nhớ, tự cộng dồn gradient)")
    g.add_argument("--kimg", type=float, default=1280, help="tổng độ dài huấn luyện, đơn vị nghìn ảnh [1280]")
    g.add_argument("--tick-kimg", type=float, default=4, help="độ dài một tick [4]")
    g.add_argument("--snap-ticks", type=int, default=10, help="lưu weights-*.pt mỗi N tick [10]")
    g.add_argument("--grid-ticks", type=int, default=2, help="lưu ảnh mẫu mỗi N tick [2]")
    g.add_argument("--keep-snaps", type=int, default=3, help="giữ lại N file weights-*.pt mới nhất (0 = giữ hết) [3]")
    g.add_argument("--resume", default=None, help="đường dẫn checkpoint hoặc 'latest'")
    g.add_argument("--max-hours", type=float, default=0, help="tự dừng và lưu sau N giờ (0 = không giới hạn)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--device", default="auto", help="auto | cpu | cuda")
    g.add_argument("--backend", default=None, help="nccl | gloo (mặc định tự chọn)")
    g.add_argument("--dry-run", action="store_true", help="in cấu hình, đếm tham số rồi thoát")

    g = p.add_argument_group("kiến trúc")
    g.add_argument("--map-layers", type=int, default=8)
    g.add_argument("--channel-base", type=int, default=32768)
    g.add_argument("--channel-max", type=int, default=512)
    g.add_argument("--num-fp16-res", type=int, default=0, help="số độ phân giải cao nhất chạy fp16 (0 = tắt; repo NVIDIA dùng 4) [0]")
    g.add_argument("--fused-modconv", default="inference_only", choices=["inference_only", "true", "false"])

    g = p.add_argument_group("tối ưu hóa")
    g.add_argument("--glr", type=float, default=0.0016, help="lr generator (Bài CheXplaining: 0.0016)")
    g.add_argument("--dlr", type=float, default=0.0018, help="lr discriminator (0.0018)")
    g.add_argument("--elr", type=float, default=0.002, help="lr encoder (0.002)")
    g.add_argument("--r1-gamma", type=float, default=1.0, help="trọng số R1; docs của repo gợi ý ~1 cho 256x256, nên thử x2, /2 [1]")
    g.add_argument("--r1-interval", type=int, default=16)
    g.add_argument("--pl-weight", type=float, default=2.0, help="path length regularization (0 = tắt)")
    g.add_argument("--pl-interval", type=int, default=4)
    g.add_argument("--pl-batch-shrink", type=int, default=2)
    g.add_argument("--pl-decay", type=float, default=0.01)
    g.add_argument("--ema-kimg", type=float, default=None, help="nửa đời EMA, mặc định batch*10/32")
    g.add_argument("--ema-rampup", type=float, default=0.05)

    g = p.add_argument_group("trọng số các loss của luồng mã hóa")
    g.add_argument("--lw-adv-rec", type=float, default=0.5, help="adversarial trên ảnh tái tạo [0.5]")
    g.add_argument("--lw-l1", type=float, default=1.0)
    g.add_argument("--lw-lpips", type=float, default=1.0, help="0 = tắt (không cần cài lpips)")
    g.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"])
    g.add_argument("--lw-w", type=float, default=1.0, help="||E(x') - E(x)||_1 trong không gian W+")
    g.add_argument("--lw-w-noise", type=float, default=1.0, help="||w_base(E(sg(fake))) - sg(M(z))||_1 [1.0]")
    g.add_argument("--lw-delta", type=float, default=0.01, help="phạt độ lệch delta giữa các lớp")
    g.add_argument("--lw-cls", type=float, default=0.0, help="KL(P_C(x) || P_C(x')) bảo toàn phân phối chẩn đoán [0 = tắt]")
    g.add_argument("--cls-ckpt", default=None, help="đường dẫn checkpoint DenseNet121 khi --lw-cls > 0")
    g.add_argument("--cls-mode", default="bernoulli", choices=["bernoulli", "softmax"],
                   help="kiểu đầu ra classifier cho KL loss [bernoulli]")
    return p


def main(argv=None):
    a = get_parser().parse_args(argv)
    a.fused_modconv = {"true": True, "false": False}.get(a.fused_modconv, a.fused_modconv)
    if a.ema_kimg is None:
        a.ema_kimg = a.batch * 10 / 32
    device, rank, world = dst.init(a.backend, a.device)
    trainer = Trainer(a, device, rank, world)
    if a.dry_run:
        trainer.log("--dry-run: dừng tại đây.")
        return
    trainer.run()


if __name__ == "__main__":
    main()
