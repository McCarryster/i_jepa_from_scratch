import torch


def ijepa_loss(predictions, targets) -> torch.Tensor:
    """Computes the mean squared L2 distance between predicted and target embeddings.

    Args:
        predictions: Predicted patch embeddings, shape (batch, num_target, dim).
        targets: Target patch embeddings, same shape as predictions. Must come
            from the target encoder with no gradient tracking (see ema.py -
            its parameters already have requires_grad=False, so this holds by
            construction as long as targets is produced by that encoder).

    Returns:
        A scalar tensor: the mean squared L2 distance, averaged over the
        batch dimension and every target patch.

    Raises:
        ValueError: If predictions and targets have different shapes.
    """

    if predictions.shape != targets.shape:
        raise ValueError(
            f"shape mismatch: predictions {tuple(predictions.shape)} "
            f"vs targets {tuple(targets.shape)}"
        )

    squared_l2_per_patch = (predictions - targets).pow(2).sum(dim=-1)
    return squared_l2_per_patch.mean()


if __name__ == "__main__":
    pred = torch.tensor([[[1.0, 2.0, 3.0]]])     # (1, 1, 3)
    tgt = torch.tensor([[[1.0, 0.0, 5.0]]])
    assert ijepa_loss(pred, tgt).item() == 8.0
    assert ijepa_loss(tgt, tgt).item() == 0.0

    # mean over patches: one perfect patch + one with distance 8 -> 4
    pred2 = torch.cat([pred, tgt], dim=1)
    tgt2 = torch.cat([tgt, tgt], dim=1)
    assert ijepa_loss(pred2, tgt2).item() == 4.0

    # gradient flows to predictions
    p = pred.clone().requires_grad_(True)
    ijepa_loss(p, tgt).backward()
    assert p.grad is not None

    try:
        ijepa_loss(pred, torch.zeros(1, 2, 3))
        raise AssertionError("should have raised")
    except ValueError:
        pass
    print("loss passed")