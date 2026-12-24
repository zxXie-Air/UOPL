"""Standalone PyTorch implementation of UOPL's P2O box-guided pooling."""

import torch
from torch import Tensor
from torch.nn import functional as F


def box_guided_pooling(pixels: Tensor, boxes: Tensor, pool_size: int = 3) -> Tensor:
    """Pool one feature level [B,C,H,W] into per-query vectors [B,Q,C].

    boxes: [B,Q,4] normalized (cx, cy, width, height) predicted before P2O.
    UOPL uses the same boxes at strides 4, 8, 16 and 32 before scale fusion.
    """
    if pixels.ndim != 4 or boxes.ndim != 3 or boxes.shape[-1] != 4:
        raise ValueError("Expected pixels [B,C,H,W] and boxes [B,Q,4]")
    batch, channels, _, _ = pixels.shape
    if boxes.shape[0] != batch or pool_size < 1:
        raise ValueError("Batch sizes must match and pool_size must be positive")
    queries = boxes.shape[1]

    # The 3x3 grid spans the corners, edge midpoints and center of each box.
    offsets = torch.linspace(-0.5, 0.5, pool_size, dtype=boxes.dtype, device=boxes.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    centers, sizes = boxes[..., :2], boxes[..., 2:].clamp_min(0.0)
    x = centers[..., 0, None, None] + sizes[..., 0, None, None] * dx
    y = centers[..., 1, None, None] + sizes[..., 1, None, None] * dy
    grid = torch.stack((x, y), dim=-1).clamp(0.0, 1.0)

    # Convert normalized image coordinates to grid_sample coordinates.
    grid = grid.reshape(batch, queries * pool_size, pool_size, 2)
    sampled = F.grid_sample(
        pixels, grid.mul(2.0).sub(1.0), mode="bilinear",
        padding_mode="border", align_corners=False,
    )
    sampled = sampled.reshape(batch, channels, queries, pool_size, pool_size)
    return sampled.mean(dim=(-1, -2)).transpose(1, 2)


if __name__ == "__main__":
    # Example for a 512x512 input, 300 queries and four 256-channel maps.
    torch.manual_seed(42)
    boxes = torch.rand(1, 300, 4)
    for stride in (4, 8, 16, 32):
        side = 512 // stride
        feature = torch.randn(1, 256, side, side)
        pooled = box_guided_pooling(feature, boxes)
        print(f"Stride {stride:2d}: {tuple(pooled.shape)}")
