import random

import torch

from ema import update_target_encoder
from loss import ijepa_loss
from masking import sample_masks


GRID_H = 8
GRID_W = 8


def train_step(
    images: torch.Tensor,
    context_encoder: torch.nn.Module,
    target_encoder: torch.nn.Module,
    predictor: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    momentum: float,
    rng: random.Random,
) -> float:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_blocks, context_indices = sample_masks(GRID_H, GRID_W, rng)
    context_idx = torch.tensor(context_indices, device=device)
    flat_target = [item for block in target_blocks for item in block]
    target_idx = torch.tensor(flat_target, device=device)

    context_tokens = context_encoder(images, patch_indices=context_idx) # (B, Nc, 192)

    with torch.no_grad():
        target_tokens = target_encoder(images)                          # (B, 64, 192)




 
    return float(context_idx.numel() + target_idx.numel())


if __name__ == "__main__":
    rng = random.Random(0)
    print(train_step(torch.randn(8, 3, 32, 32), None, None, None, None, 0.996, rng))