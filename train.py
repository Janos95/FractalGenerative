from __future__ import annotations

import math
from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


IMG_SIZE = 28
DOMAIN_SIZE = 4
RANGE_SIZE = 2
N_DOMAIN = (IMG_SIZE // DOMAIN_SIZE) ** 2
N_RANGE = (IMG_SIZE // RANGE_SIZE) ** 2

EMBED_DIM = 256
ATTN_DIM = 128
SCALE_MAX = 1.5
TEMP = 1.0
TRAIN_STEPS = 2000
LR = 1e-3
SEED = 42
DATA_DIR = Path("data")
LATENT_DIM = 128
DECODER_HIDDEN = 256
NUM_XBLOCKS = 2
NUM_HEADS = 4
BATCH_SIZE = 512
NUM_PROJECTIONS = 512
CLAMP_B = False

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    else "cpu"
)


class EmbedDecoder(nn.Module):
    def __init__(self, out_tokens: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(LATENT_DIM, DECODER_HIDDEN),
            nn.ReLU(),
            nn.Linear(DECODER_HIDDEN, out_tokens * EMBED_DIM),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.mlp(z)
        return out.view(z.shape[0], -1, EMBED_DIM)


class CrossBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn_r = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn_d = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ff_r = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
        )
        self.ff_d = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm_r1 = nn.LayerNorm(dim)
        self.norm_r2 = nn.LayerNorm(dim)
        self.norm_d1 = nn.LayerNorm(dim)
        self.norm_d2 = nn.LayerNorm(dim)

    def forward(
        self, range_emb: torch.Tensor, domain_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r, _ = self.attn_r(range_emb, domain_emb, domain_emb)
        range_out = self.norm_r1(range_emb + r)
        range_ff = self.ff_r(range_out)
        range_out = self.norm_r2(range_out + range_ff)

        d, _ = self.attn_d(domain_emb, range_emb, range_emb)
        domain_out = self.norm_d1(domain_emb + d)
        domain_ff = self.ff_d(domain_out)
        domain_out = self.norm_d2(domain_out + domain_ff)

        return range_out, domain_out


class PIFSModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.range_decoder = EmbedDecoder(N_RANGE)
        self.domain_decoder = EmbedDecoder(N_DOMAIN)
        self.range_norm = nn.LayerNorm(EMBED_DIM)
        self.domain_norm = nn.LayerNorm(EMBED_DIM)
        self.cross_blocks = nn.ModuleList(
            [CrossBlock(EMBED_DIM, NUM_HEADS) for _ in range(NUM_XBLOCKS)]
        )
        self.range_q = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.domain_k = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.range_a = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.domain_a = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.range_b = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)
        self.domain_b = nn.Linear(EMBED_DIM, ATTN_DIM, bias=False)

    def embeddings_from_z(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        range_embed = self.range_norm(self.range_decoder(z))
        domain_embed = self.domain_norm(self.domain_decoder(z))
        for block in self.cross_blocks:
            range_embed, domain_embed = block(range_embed, domain_embed)
        return range_embed, domain_embed

    def apply_map(
        self,
        img: torch.Tensor,
        range_embed: torch.Tensor,
        domain_embed: torch.Tensor,
    ) -> torch.Tensor:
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

        range_proj = self.range_q(range_embed)
        domain_proj = self.domain_k(domain_embed)
        gamma_logits = torch.matmul(range_proj, domain_proj.transpose(1, 2)) / (
            math.sqrt(ATTN_DIM) * TEMP
        )
        gamma = torch.softmax(gamma_logits, dim=2)

        a_logits = torch.matmul(
            self.range_a(range_embed), self.domain_a(domain_embed).transpose(1, 2)
        ) / (math.sqrt(ATTN_DIM) * TEMP)
        a = torch.tanh(a_logits) * SCALE_MAX

        b_logits = torch.matmul(
            self.range_b(range_embed), self.domain_b(domain_embed).transpose(1, 2)
        ) / (math.sqrt(ATTN_DIM) * TEMP)
        b_shift = torch.tanh(b_logits) if CLAMP_B else b_logits

        domain_down_exp = domain_down.unsqueeze(1)
        domain_transformed = a.unsqueeze(-1) * domain_down_exp + b_shift.unsqueeze(-1)

        gamma_exp = gamma.unsqueeze(-1)
        range_blocks = (gamma_exp * domain_transformed).sum(dim=2)
        range_blocks = range_blocks.permute(0, 2, 1)

        recon = F.fold(
            range_blocks,
            output_size=(IMG_SIZE, IMG_SIZE),
            kernel_size=RANGE_SIZE,
            stride=RANGE_SIZE,
        )
        return recon

    def forward(self, img: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        range_embed, domain_embed = self.embeddings_from_z(z)
        return self.apply_map(img, range_embed, domain_embed)


def psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(recon, target)
    if mse.item() == 0:
        return float("inf")
    return float(10 * torch.log10(1.0 / (mse + 1e-8)).item())


class SlicedWassersteinDistance:
    def __init__(
        self, num_projections: int, dim: int, device: torch.device
    ) -> None:
        self.num_projections = num_projections
        self.dim = dim
        self.device = device
        
        projections = torch.randn(num_projections, dim, device=device)
        self._projections = projections / (projections.norm(dim=1, keepdim=True) + 1e-8)

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert x.shape == y.shape, "Inputs must have the same shape for Sliced Wasserstein."
        batch, channels, height, width = x.shape
        x_flat = x.view(batch, -1)
        y_flat = y.view(batch, -1)
        
        x_proj = x_flat @ self._projections.transpose(0, 1)
        y_proj = y_flat @ self._projections.transpose(0, 1)

        x_sorted, _ = x_proj.sort(dim=0)
        y_sorted, _ = y_proj.sort(dim=0)

        return (x_sorted - y_sorted).pow(2).mean()


def main() -> None:
    torch.manual_seed(SEED)

    transform = transforms.ToTensor()
    dataset = datasets.MNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    data_iter = cycle(loader)

    model = PIFSModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    swd = SlicedWassersteinDistance(
        num_projections=NUM_PROJECTIONS, dim=1 * IMG_SIZE * IMG_SIZE, device=DEVICE
    )

    for step in range(1, TRAIN_STEPS + 1):
        input_batch, _ = next(data_iter)
        compare_batch, _ = next(data_iter)
        input_batch = input_batch.to(DEVICE)
        compare_batch = compare_batch.to(DEVICE)

        z = torch.randn(input_batch.size(0), LATENT_DIM, device=DEVICE)

        recon = model(input_batch, z)
        loss = swd(recon, compare_batch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 1:
            print(f"step {step:04d} - swd {loss.item():.6f}")

    with torch.no_grad():
        iter_img = torch.rand(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
        for _ in range(16):
            z_sample = torch.randn(1, LATENT_DIM, device=DEVICE)
            range_emb, domain_emb = model.embeddings_from_z(z_sample)
            iter_img = model.apply_map(iter_img, range_emb, domain_emb)

        out_path = Path("iter_reconstruction.png")
        save_image(iter_img.clamp(0, 1), out_path)
        print(f"Saved 16-step reconstruction to {out_path.resolve()}")


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    main()
