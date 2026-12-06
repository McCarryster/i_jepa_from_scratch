import torch
import torch.nn as nn
import copy


def make_target_encoder(context_encoder: nn.Module) -> nn.Module:
    """Creates the target encoder as a frozen copy of the context encoder.

    Args:
        context_encoder: The encoder being trained by backprop.

    Returns:
        A deep copy of context_encoder, in eval mode, with every parameter's
        requires_grad set to False so autograd never tracks it.
    """

    target_encoder = copy.deepcopy(context_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    target_encoder.eval()
    return target_encoder


def ema_momentum(step: int, total_steps: int, start: float = 0.996, end: float = 1.0) -> float:
    """Computes the EMA momentum for the current training step via linear ramp.

    Args:
        step: Current training step, 0-indexed.
        total_steps: Total number of training steps.
        start: Momentum at step 0.
        end: Momentum at the final step.

    Returns:
        The momentum value for this step, linearly interpolated between
        start and end.

    Raises:
        ValueError: If total_steps is not positive.

    Examples:
        diff = end - start = 1.0 - 0.996 = 0.004
        step 0: 0.996 + (0.004 * (0 / 100)) = 0.996 + 0.0 = 0.996
        step 50: 0.996 + (0.004 * (50 / 100)) = 0.996 + 0.002 = 0.998
    """

    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")

    diff = end - start
    progress = min(step / total_steps, 1.0)
    momentum = start + (diff * progress)

    return momentum


def update_target_encoder(target_encoder: nn.Module, context_encoder: nn.Module, momentum: float) -> None:
    """Updates the target encoder's weights in place via EMA of the context encoder.

    Formula:
        target = momentum * target + (1 - momentum) * context

    Args:
        target_encoder: The frozen target encoder to update (modified in place).
        context_encoder: The context encoder currently being trained by backprop.
        momentum: EMA momentum for this step, typically from ema_momentum().
    """

    target_params = dict(target_encoder.named_parameters())
    with torch.no_grad():
        for name, context_param in context_encoder.named_parameters():
            target_param = target_params[name]
            target_param.mul_(momentum)                        # momentum * target
            target_param.add_(context_param, alpha=1-momentum) # (1-momentum) * context



if __name__ == "__main__":
    from vit_encoder import ViTEncoder

    context = ViTEncoder()
    target = make_target_encoder(context)

    assert target is not context
    assert all(not p.requires_grad for p in target.parameters())
    assert all(p.requires_grad for p in context.parameters())
    images = torch.randn(2, 3, 32, 32)
    assert torch.allclose(context(images), target(images), atol=1e-5)
    with torch.no_grad():
        for p in context.parameters():
            p.add_(1.0)
    assert not torch.allclose(context(images), target(images))  # copy is independent
    print("make_target_encoder passed")


    assert ema_momentum(0, 100) == 0.996
    assert abs(ema_momentum(50, 100) - 0.998) < 1e-9
    assert ema_momentum(100, 100) == 1.0
    assert ema_momentum(500, 100) == 1.0   # clamped
    try:
        ema_momentum(0, 0)
        raise AssertionError("should have raised")
    except ValueError:
        pass
    print("ema_momentum passed")


    ctx, tgt = ViTEncoder(), ViTEncoder()
    old = {n: p.clone() for n, p in tgt.named_parameters()}
    update_target_encoder(tgt, ctx, momentum=0.9)
    ctx_params = dict(ctx.named_parameters())
    for n, p in tgt.named_parameters():
        assert torch.allclose(p, 0.9 * old[n] + 0.1 * ctx_params[n], atol=1e-6), n

    before = {n: p.clone() for n, p in tgt.named_parameters()}
    update_target_encoder(tgt, ctx, momentum=1.0)   # m=1 means "never change"
    assert all(torch.equal(p, before[n]) for n, p in tgt.named_parameters())
    print("update_target_encoder passed")