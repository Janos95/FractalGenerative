from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

IMG_SIZE = 28
DOMAIN_SIZE = 4
RANGE_SIZE = 2
MAX_CONTRAST = 1.8
SEED = 42
DATA_DIR = Path("data")


def get_blocks(image: np.ndarray, block_size: int) -> np.ndarray:
    blocks = []
    for y in range(0, IMG_SIZE, block_size):
        for x in range(0, IMG_SIZE, block_size):
            blocks.append(image[y : y + block_size, x : x + block_size])
    return np.stack(blocks, axis=0)


def downsample_domains(domain_blocks: np.ndarray) -> np.ndarray:
    # Average-pool DOMAIN_SIZE -> RANGE_SIZE (assumes integer factor).
    factor = DOMAIN_SIZE // RANGE_SIZE
    reshaped = domain_blocks.reshape(
        domain_blocks.shape[0],
        RANGE_SIZE,
        factor,
        RANGE_SIZE,
        factor,
    )
    return reshaped.mean(axis=(2, 4))


def reassemble(blocks: np.ndarray, block_size: int) -> np.ndarray:
    blocks_per_side = IMG_SIZE // block_size
    image = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for idx, block in enumerate(blocks):
        y = (idx // blocks_per_side) * block_size
        x = (idx % blocks_per_side) * block_size
        image[y : y + block_size, x : x + block_size] = block
    return image


def encode(image: np.ndarray) -> dict[str, np.ndarray]:
    domain_blocks = get_blocks(image, DOMAIN_SIZE)  # (N_domain, 4, 4)
    domain_down = downsample_domains(domain_blocks)  # (N_domain, 2, 2)
    range_blocks = get_blocks(image, RANGE_SIZE)  # (N_range, 2, 2)

    domain_flat = domain_down.reshape(domain_down.shape[0], -1)  # (N_d, 4)
    range_flat = range_blocks.reshape(range_blocks.shape[0], -1)  # (N_r, 4)

    domain_mean = domain_flat.mean(axis=1, keepdims=True)
    range_mean = range_flat.mean(axis=1, keepdims=True)

    domain_center = domain_flat - domain_mean
    range_center = range_flat - range_mean

    numerator = domain_center @ range_center.T  # (N_d, N_r)
    denom = (domain_center * domain_center).sum(axis=1, keepdims=True)  # (N_d, 1)
    denom_safe = np.where(denom > 1e-8, denom, np.inf)

    a_all = numerator / denom_safe  # (N_d, N_r)
    a_all = np.clip(a_all, -MAX_CONTRAST, MAX_CONTRAST)
    b_all = range_mean.T - a_all * domain_mean  # broadcast to (N_d, N_r)

    pred = a_all[:, :, None] * domain_flat[:, None, :] + b_all[:, :, None]
    errors = ((pred - range_flat[None, :, :]) ** 2).mean(axis=2)  # (N_d, N_r)

    best_domain = errors.argmin(axis=0)  # (N_r,)
    r_idx = np.arange(range_flat.shape[0])
    a_best = a_all[best_domain, r_idx]
    b_best = b_all[best_domain, r_idx]

    return {
        "domain_indices": best_domain.astype(np.int32),
        "a": a_best.astype(np.float32),
        "b": b_best.astype(np.float32),
    }


def apply_code(image: np.ndarray, code: dict[str, np.ndarray]) -> np.ndarray:
    domain_blocks = get_blocks(image, DOMAIN_SIZE)
    domain_down = downsample_domains(domain_blocks).reshape(-1, RANGE_SIZE * RANGE_SIZE)

    selected = domain_down[code["domain_indices"]]  # (N_r, 4)
    out_flat = code["a"][:, None] * selected + code["b"][:, None]
    out_blocks = out_flat.reshape(-1, RANGE_SIZE, RANGE_SIZE)
    return reassemble(out_blocks, RANGE_SIZE)


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = np.mean((pred - target) ** 2, dtype=np.float64)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(1.0 / mse))


def load_target() -> np.ndarray:
    torch.manual_seed(SEED)
    transform = transforms.ToTensor()
    dataset = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=transform)
    idx = torch.randint(len(dataset), (1,)).item()
    img, _ = dataset[idx]
    return img.squeeze(0).numpy()


def main() -> None:
    target = load_target()
    code = encode(target)

    once = apply_code(target, code)
    mse_once = float(np.mean((once - target) ** 2))
    print(f"MSE after one iteration: {mse_once:.6f}")

    rng = np.random.default_rng(SEED)
    current = rng.random((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for _ in range(16):
        current = apply_code(current, code)

    final_psnr = psnr(current, target)
    print(f"PSNR after 16 iterations: {final_psnr:.2f} dB")


if __name__ == "__main__":
    main()
