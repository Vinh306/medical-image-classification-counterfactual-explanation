import numpy as np
import torch
import torch.nn.functional as F


def g_adv(logits): # -log(sigmoid(logits))
    return F.softplus(-logits)


def d_fake(logits): # -log(1 - sigmoid(logits))
    return F.softplus(logits)


def d_real(logits): # -log(sigmoid(logits))
    return F.softplus(-logits)


def r1_penalty(D, real):
    real = real.detach().requires_grad_(True)
    grad, = torch.autograd.grad(D(real).sum(), real, create_graph=True)
    return grad.square().sum([1, 2, 3])


def path_length_penalty(G, z, pl_mean, decay=0.01, shrink=2):
    z = z[: max(z.shape[0] // shrink, 1)]
    ws = G.broadcast(G.mapping(z))
    img = G.synthesis(ws)
    noise = torch.randn_like(img) / np.sqrt(img.shape[2] * img.shape[3])
    grads, = torch.autograd.grad((img * noise).sum(), ws, create_graph=True)
    lengths = grads.square().sum(2).mean(1).sqrt()
    new_mean = pl_mean.lerp(lengths.mean().detach(), decay)
    return (lengths - new_mean).square(), new_mean


class Perceptual(torch.nn.Module):
    def __init__(self, net="alex"):
        super().__init__()
        try:
            import lpips
        except ImportError as e:
            raise SystemExit("Thiếu gói lpips. Cài bằng `pip install lpips` hoặc chạy với --lw-lpips 0.") from e
        self.net = lpips.LPIPS(net=net, verbose=False).eval()
        self.net.requires_grad_(False)

    def forward(self, a, b):
        if a.shape[1] == 1:
            a, b = a.repeat(1, 3, 1, 1), b.repeat(1, 3, 1, 1)
        return self.net(a, b).flatten()


class ClassifierKL(torch.nn.Module):
    def __init__(self, ckpt_path, mode="bernoulli"):
        super().__init__()
        from torchvision.models import densenet121
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        num_classes = state["classifier.weight"].shape[0]
        net = densenet121(weights=None)
        net.classifier = torch.nn.Linear(net.classifier.in_features, num_classes)
        net.load_state_dict(state)
        self.net = net.eval().requires_grad_(False)
        self.mode = mode
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def _prep(self, img):
        x01 = (img.float() + 1) * 0.5
        if x01.shape[1] == 1:
            x01 = x01.repeat(1, 3, 1, 1)
        return (x01 - self.mean) / self.std

    def forward(self, x, rec):
        with torch.no_grad():
            logits_x = self.net(self._prep(x))
        logits_rec = self.net(self._prep(rec))
        if self.mode == "softmax":
            p = F.softmax(logits_x, dim=1)
            return (p * (F.log_softmax(logits_x, dim=1) - F.log_softmax(logits_rec, dim=1))).sum(dim=1)
        p = torch.sigmoid(logits_x)
        bce = F.binary_cross_entropy_with_logits(logits_rec, p, reduction="none")
        ent = F.binary_cross_entropy_with_logits(logits_x, p, reduction="none")
        return (bce - ent).mean(dim=1)
