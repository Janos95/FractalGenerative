from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim
from torchvision import datasets, transforms


IMG_SIZE = 28
DOMAIN_SIZE = 4
RANGE_SIZE = 2
N_DOMAIN = (IMG_SIZE // DOMAIN_SIZE) ** 2
N_RANGE = (IMG_SIZE // RANGE_SIZE) ** 2

EMBED_DIM = 256
ATTN_DIM = 128
SCALE_MAX = 1.5
TEMP = 0.0001
TRAIN_STEPS = 200
LR = 1e-3
SEED = 42
DATA_DIR = Path("data")

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    else "cpu"
)

class PIFSModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.range_embed = nn.Parameter(0.01 * torch.randn(N_RANGE, EMBED_DIM))
        self.domain_embed = nn.Parameter(0.01 * torch.randn(N_DOMAIN, EMBED_DIM))
        self.range_q = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.domain_k = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.range_a = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.domain_a = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.range_b = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.domain_b = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        batch_size, _, h, w = img.shape
        assert h == IMG_SIZE and w == IMG_SIZE, "Only 28x28 images are supported."

        domain_tokens = F.unfold(img, kernel_size=DOMAIN_SIZE, stride=DOMAIN_SIZE)
        domain_tokens = domain_tokens.transpose(1, 2)

        domain_view = domain_tokens.contiguous().view(
            batch_size * N_DOMAIN, 1, DOMAIN_SIZE, DOMAIN_SIZE
        )
        pool_kernel = DOMAIN_SIZE // RANGE_SIZE
        domain_down = F.avg_pool2d(domain_view, kernel_size=pool_kernel, stride=pool_kernel)
        domain_down = domain_down.view(batch_size, N_DOMAIN, RANGE_SIZE * RANGE_SIZE)

        range_proj = self.range_q(self.range_embed)
        domain_proj = self.domain_k(self.domain_embed)
        gamma_logits = torch.matmul(range_proj, domain_proj.T) / (
            math.sqrt(ATTN_DIM) * TEMP
        )
        gamma = torch.softmax(gamma_logits, dim=1)

        a_logits = torch.matmul(
            self.range_a(self.range_embed), self.domain_a(self.domain_embed).T
        ) / (math.sqrt(ATTN_DIM) * TEMP)
        a = torch.tanh(a_logits) * SCALE_MAX

        b_logits = torch.matmul(
            self.range_b(self.range_embed), self.domain_b(self.domain_embed).T
        ) / (math.sqrt(ATTN_DIM) * TEMP)
        b_shift = torch.tanh(b_logits)

        domain_transformed = (
            a.view(1, N_RANGE, N_DOMAIN, 1) * domain_down.view(batch_size, 1, N_DOMAIN, -1)
            + b_shift.view(1, N_RANGE, N_DOMAIN, 1)
        )

        gamma_batched = gamma.view(1, N_RANGE, N_DOMAIN, 1)
        range_blocks = (gamma_batched * domain_transformed).sum(dim=2)
        range_blocks = range_blocks.permute(0, 2, 1)

        recon = F.fold(
            range_blocks,
            output_size=(IMG_SIZE, IMG_SIZE),
            kernel_size=RANGE_SIZE,
            stride=RANGE_SIZE,
        )
        return recon


def psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(recon, target)
    if mse.item() == 0:
        return float("inf")
    return float(10 * torch.log10(1.0 / (mse + 1e-8)).item())


def main() -> None:
    torch.manual_seed(SEED)

    transform = transforms.ToTensor()
    dataset = datasets.MNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    idx = torch.randint(len(dataset), (1,)).item()
    target_img, _ = dataset[idx]
    target = target_img.unsqueeze(0).to(DEVICE)

    model = PIFSModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for step in range(1, TRAIN_STEPS + 1):
        recon = model(target)
        loss = F.mse_loss(recon, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == 1:
            print(f"step {step:02d} - loss {loss.item():.6f}")

    with torch.no_grad():
        noise_img = torch.rand_like(target)
        iter_img = noise_img
        for _ in range(16):
            iter_img = model(iter_img)

        final_psnr = psnr(iter_img, target)
        print(f"PSNR after 16 iterations from noise: {final_psnr:.2f} dB")


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    main()
