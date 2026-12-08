import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from loss import ijepa_loss
from masking import sample_masks
from predictor import Predictor
from vit_encoder import ViTEncoder
from ema import make_target_encoder, update_target_encoder, ema_momentum


GRID_H = 8
GRID_W = 8

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_cifar10_loader(batch_size: int, train: bool = True) -> DataLoader:
    """Builds a CIFAR-10 DataLoader with no augmentation (I-JEPA pretraining uses none).

    Args:
        batch_size: Batch size.
        train: Whether to load the train split (vs. test split).

    Returns:
        A DataLoader yielding (images, labels) batches, images normalized
        but not augmented.
    """

    transform = transforms.Compose([
        transforms.ToTensor(),                           # uint8 0-255 -> float 0-1, shape (3, 32, 32)
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD), # (x - mean) / std per channel
    ])
    dataset = datasets.CIFAR10(root=str(DATA_DIR), train=train, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, drop_last=train)


def train_step(
    images: torch.Tensor,
    context_encoder: torch.nn.Module,
    target_encoder: torch.nn.Module,
    predictor: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    momentum: float,
    rng: random.Random,
) -> float:
    """Runs one I-JEPA training step on a batch of images.

    One random mask (1 context block + 4 target blocks) is sampled per call and
    shared by every image in the batch. The context encoder sees only the visible
    patches, the target encoder sees the whole image without gradients, and the
    predictor guesses the target encoder's outputs at the hidden patches. The
    context encoder and predictor are updated by backprop, then the target
    encoder is updated by EMA.

    Args:
        images: Image batch of shape (batch, 3, 32, 32), on the same device as the models.
        context_encoder: The encoder trained by backprop.
        target_encoder: The EMA copy of the context encoder (never backpropagated).
        predictor: Predicts target embeddings from context embeddings.
        optimizer: Optimizer over the context encoder and predictor parameters.
        momentum: EMA momentum for this step, typically from ema_momentum().
        rng: Random source used to sample the masks.

    Returns:
        The loss value for this step as a Python float.

    Raises:
        RuntimeError: If no valid mask can be sampled (raised by sample_masks).
    """

    device = images.device

    target_blocks, context_indices = sample_masks(GRID_H, GRID_W, rng)
    context_idx = torch.tensor(context_indices, device=device)
    flat_target = [item for block in target_blocks for item in block]
    target_idx = torch.tensor(flat_target, device=device)

    context_tokens = context_encoder(images, patch_indices=context_idx) # (B, Nc, 192)
    with torch.no_grad():
        target_tokens = target_encoder(images)                          # (B, 64, 192)
    targets = target_tokens[:, target_idx, :]                           # (B, Nt, 192)

    predictions = predictor(context_tokens, context_idx, target_idx)
    loss = ijepa_loss(predictions, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    update_target_encoder(target_encoder, context_encoder, momentum)

    return loss.item()


def train(num_steps: int = 200, batch_size: int = 64, log_every: int = 20, seed: int = 0) -> dict:
    """Runs I-JEPA pretraining on CIFAR-10.

    Builds the models and optimizer, then runs num_steps training steps on
    unlabeled CIFAR-10 batches (restarting the loader whenever it runs out),
    with EMA momentum ramping linearly from 0.996 to 1.0.

    Args:
        num_steps: Number of training steps (batches) to run.
        batch_size: Number of images per batch.
        log_every: Print the loss every this many steps.
        seed: Random seed for mask sampling.

    Returns:
        A dict with keys "context_encoder", "target_encoder", "predictor"
        (the trained modules) and "losses" (the loss of every step).
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(seed)
    loader = get_cifar10_loader(batch_size=batch_size)

    context_encoder = ViTEncoder().to(device)
    target_encoder = make_target_encoder(context_encoder).to(device)
    predictor = Predictor(encoder_dim=192, num_patches=(GRID_H*GRID_W)).to(device)

    optimizer = torch.optim.AdamW(list(context_encoder.parameters()) + list(predictor.parameters()), lr=1e-3)

    data_iter = iter(loader)

    losses = []
    for step in range(num_steps):

        try:
            images, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, _ = next(data_iter)
        images = images.to(device)

        momentum = ema_momentum(step, num_steps)

        loss = train_step(images, context_encoder, target_encoder, predictor, optimizer, momentum, rng)
        losses.append(loss)

        if step % log_every == 0:
            print(f"step {step}/{num_steps}  loss={loss:.3f}  momentum={momentum:.4f}")

    return {"context_encoder": context_encoder,
            "target_encoder": target_encoder,
            "predictor": predictor,
            "losses": losses}



if __name__ == "__main__":
    context_encoder = ViTEncoder()
    target_encoder = make_target_encoder(context_encoder)
    predictor = Predictor(encoder_dim=192, num_patches=64)
    optimizer = torch.optim.AdamW(
        list(context_encoder.parameters()) + list(predictor.parameters()), lr=1e-3
    )
    rng = random.Random(0)
    images = torch.randn(8, 3, 32, 32)

    target_before = {n: p.clone() for n, p in target_encoder.named_parameters()}
    context_before = {n: p.clone() for n, p in context_encoder.named_parameters()}

    losses = [train_step(images, context_encoder, target_encoder, predictor, optimizer, 0.996, rng)
              for _ in range(30)]
    print(f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}")

    assert any(not torch.equal(p, context_before[n]) for n, p in context_encoder.named_parameters())
    assert any(not torch.equal(p, target_before[n]) for n, p in target_encoder.named_parameters())
    assert all(p.grad is None for p in target_encoder.parameters())
    print("train_step passed")


    loader = get_cifar10_loader(batch_size=64)
    images, labels = next(iter(loader))
    assert images.shape == (64, 3, 32, 32)
    assert labels.shape == (64,)
    print("mean per channel:", images.mean(dim=(0, 2, 3)))   # expect close to 0
    print("loader passed")


    result = train(num_steps=40, batch_size=64, log_every=10)
    assert result["losses"][-1] < result["losses"][0]
    print("train passed")