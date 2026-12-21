"""Inference selection adapted from Baby Arcus's BoeNet-derived depth budget."""

from numbers import Real

import torch


def validate_capacity(capacity: float) -> float:
    if (
        isinstance(capacity, bool)
        or not isinstance(capacity, Real)
        or not 0.0 < capacity <= 1.0
    ):
        raise ValueError("Depth capacity must be a number in (0, 1]")
    return float(capacity)


def _prefix_ranks(scores: torch.Tensor) -> torch.Tensor:
    """Count strictly greater earlier scores in each sequence."""
    batch, length = scores.shape
    size = 1 << (length - 1).bit_length()
    values = scores.new_full((batch, size), -torch.inf)
    invalid = torch.isnan(scores)
    values[:, :length] = scores.masked_fill(invalid, -torch.inf)
    ranks = torch.zeros((batch, size), device=scores.device, dtype=torch.long)

    # At each merge level, count greater values in the preceding left half.
    # A right insertion point excludes ties from the rank.
    width = 1
    while width < size:
        blocks = values.reshape(batch, -1, 2 * width)
        left = blocks[:, :, :width].sort(-1).values.contiguous()
        right = blocks[:, :, width:].contiguous()
        ranks.reshape(batch, -1, 2 * width)[:, :, width:] += (
            width - torch.searchsorted(left, right, right=True)
        )
        width *= 2
    return ranks[:, :length].masked_fill(invalid, 0)


@torch.no_grad()
def select_capacity(scores: torch.Tensor, capacity: float) -> torch.Tensor:
    """Select feed-forward slots from scores shaped [batch, sequence].

    A token qualifies when its prefix rank is below its position's rounded
    budget. The earliest qualifying tokens fill the sequence's total budget.
    The total budget depends on sequence length, so extending a sequence can
    change earlier selections. Run this selector on complete sequences.
    """
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("Depth scores must be a floating-point [batch, sequence] tensor")
    capacity = validate_capacity(capacity)
    if not scores.numel() or capacity == 1.0:
        return torch.ones_like(scores, dtype=torch.bool)

    length = scores.shape[1]
    positions = torch.arange(1, length + 1, device=scores.device)
    budget = torch.ceil(capacity * positions.float()).clamp_min(1).long()
    eligible = _prefix_ranks(scores) < budget

    # Preserve Baby Arcus's packed budget, including its near-integer tolerance.
    max_slots = max(1, int(capacity * length + 1.0 - 1e-9))
    return eligible & (eligible.long().cumsum(dim=1) <= max_slots)
