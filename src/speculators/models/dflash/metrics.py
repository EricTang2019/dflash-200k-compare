"""Metrics and loss functions for DFlash draft model."""

from typing import Any

import torch

LOSS_TYPE_CE = "ce"
LOSS_TYPE_FORWARD_KL = "forward_kl"
LOSS_TYPE_TVD = "tvd"
START_WEIGHT_NONE = "none"
START_WEIGHT_DRAFT_REJECT = "draft_reject"
START_WEIGHT_MIXED_DRAFT_REJECT = "mixed_draft_reject"
START_WEIGHT_MIXED_CLIPPED_DRAFT_REJECT = "mixed_clipped_draft_reject"
START_WEIGHT_PREV_TOKEN_REJECT = "prev_token_reject"
START_WEIGHT_MIXED_PREV_TOKEN_REJECT = "mixed_prev_token_reject"
START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT = "mixed_clipped_prev_token_reject"
START_WEIGHT_PREV_TOKEN_REJECT_REUSE = "prev_token_reject_reuse"
START_WEIGHT_MIXED_PREV_TOKEN_REJECT_REUSE = "mixed_prev_token_reject_reuse"
START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT_REUSE = (
    "mixed_clipped_prev_token_reject_reuse"
)

PREV_TOKEN_START_WEIGHT_TYPES = (
    START_WEIGHT_PREV_TOKEN_REJECT,
    START_WEIGHT_MIXED_PREV_TOKEN_REJECT,
    START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT,
    START_WEIGHT_PREV_TOKEN_REJECT_REUSE,
    START_WEIGHT_MIXED_PREV_TOKEN_REJECT_REUSE,
    START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT_REUSE,
)

HELPER_PREV_TOKEN_START_WEIGHT_TYPES = (
    START_WEIGHT_PREV_TOKEN_REJECT,
    START_WEIGHT_MIXED_PREV_TOKEN_REJECT,
    START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT,
)

REUSE_PREV_TOKEN_START_WEIGHT_TYPES = (
    START_WEIGHT_PREV_TOKEN_REJECT_REUSE,
    START_WEIGHT_MIXED_PREV_TOKEN_REJECT_REUSE,
    START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT_REUSE,
)


def _position_weights(
    loss_mask: torch.Tensor,
    block_size: int,
    gamma: float,
    dtype: torch.dtype,
    start_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build loss weights from in-block position and optional start weights."""
    B, T = loss_mask.shape  # noqa: N806
    in_block_idx = torch.arange(T, device=loss_mask.device) % block_size
    if gamma <= 0:
        w = torch.ones(T, device=loss_mask.device, dtype=dtype)
    else:
        w = torch.exp(-((in_block_idx - 1).clamp(min=0)).to(dtype) / gamma)
    w = (w * (in_block_idx != 0).to(dtype)).view(1, T)

    if start_weights is not None:
        if start_weights.shape != (B, T // block_size):
            raise ValueError(
                f"Expected start_weights shape {(B, T // block_size)}, "
                f"got {start_weights.shape}"
            )
        w = w * start_weights.to(dtype).repeat_interleave(block_size, dim=1)

    m = loss_mask.to(dtype).view(B, T)
    return w, m


@torch.no_grad()
def compute_draft_reject_start_weights(
    logits: torch.Tensor,
    start_target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Score each anchor by target rejection probability of the first draft token.

    For a block starting at s, the first proposed token is position 1 in the block.
    The score is:
        1 - p_target(argmax draft_logits)
    This is detached by construction and used only as a per-start loss weight.
    """
    first_logits = logits[:, 1::block_size, :]
    if first_logits.shape != start_target_logits.shape:
        raise ValueError(
            f"first-position logits and start_target_logits must have the same "
            f"shape, got {first_logits.shape} and {start_target_logits.shape}"
        )
    if logits.shape[1] % block_size != 0:
        raise ValueError(
            f"Sequence dimension {logits.shape[1]} must be divisible by "
            f"block_size={block_size}"
        )

    draft_tokens = torch.argmax(first_logits, dim=-1)
    target_probs = torch.nn.functional.softmax(
        start_target_logits,
        dim=-1,
    )
    target_prob_of_draft = torch.gather(
        target_probs,
        dim=-1,
        index=draft_tokens.unsqueeze(-1),
    ).squeeze(-1)
    start_weights = 1.0 - target_prob_of_draft

    # Padded/invalid anchor blocks should not contribute to the denominator.
    start_valid = loss_mask[:, 1::block_size].to(torch.bool)
    return start_weights.masked_fill(~start_valid, 0.0)


@torch.no_grad()
def compute_prev_token_reject_start_weights(
    prev_token_logits: torch.Tensor,
    anchor_target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    prev_token_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score each anchor by fixed-rollout miss probability at the previous token.

    For a main anchor at t, prev_token_logits must come from helper anchor t-1
    at offset 1, which predicts y_t from prefix t-1. The returned raw weight is
    1 - q_draft_from_prefix(t-1)(y_t).
    """
    if prev_token_logits.shape[:2] != anchor_target_ids.shape:
        raise ValueError(
            "prev_token_logits and anchor_target_ids must agree on batch/anchor "
            f"shape, got {prev_token_logits.shape[:2]} and {anchor_target_ids.shape}"
        )

    start_valid = loss_mask[:, 1::block_size].to(torch.bool)
    if prev_token_valid is None:
        prev_token_valid = torch.ones_like(start_valid)
    else:
        prev_token_valid = prev_token_valid.to(torch.bool)
        if prev_token_valid.shape != start_valid.shape:
            raise ValueError(
                f"Expected prev_token_valid shape {start_valid.shape}, "
                f"got {prev_token_valid.shape}"
            )

    target_valid = anchor_target_ids >= 0
    gather_ids = anchor_target_ids.clamp_min(0)
    prev_token_probs = torch.nn.functional.softmax(prev_token_logits, dim=-1)
    q_prev = torch.gather(
        prev_token_probs,
        dim=-1,
        index=gather_ids.unsqueeze(-1),
    ).squeeze(-1)
    q_prev = q_prev.masked_fill(~target_valid, 0.0)

    raw_weights = 1.0 - q_prev
    raw_weights = torch.where(prev_token_valid, raw_weights, torch.ones_like(raw_weights))
    raw_weights = raw_weights.masked_fill(~start_valid, 0.0)

    stat_valid = start_valid & prev_token_valid
    return raw_weights, q_prev.masked_fill(~stat_valid, 0.0), stat_valid


def _mean_normalize_start_weights(
    start_weights: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Normalize valid start weights to mean 1 within each sample."""
    start_valid = loss_mask[:, 1::block_size].to(torch.bool)
    valid = start_valid.to(start_weights.dtype)
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (start_weights * valid).sum(dim=1, keepdim=True) / denom
    normalized = start_weights / mean.clamp_min(1e-5)
    return normalized.masked_fill(~start_valid, 0.0)


def mix_with_unit_start_weights(
    start_weights: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    alpha: float,
) -> torch.Tensor:
    """Mix mean-normalized start weights with ordinary CE block weights."""
    start_valid = loss_mask[:, 1::block_size].to(torch.bool)
    normalized = _mean_normalize_start_weights(start_weights, loss_mask, block_size)
    mixed = (1.0 - float(alpha)) + float(alpha) * normalized
    return mixed.masked_fill(~start_valid, 0.0)


def mix_with_clipped_unit_start_weights(
    start_weights: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    alpha: float,
    clip_min: float = 0.75,
    clip_max: float = 1.25,
) -> torch.Tensor:
    """Mix unit weights with narrowly clipped, mean-normalized start weights."""
    if clip_min > clip_max:
        raise ValueError(
            f"start weight clip min must be <= max, got {clip_min} > {clip_max}"
        )
    start_valid = loss_mask[:, 1::block_size].to(torch.bool)
    normalized = _mean_normalize_start_weights(start_weights, loss_mask, block_size)
    clipped = normalized.clamp(min=float(clip_min), max=float(clip_max))
    clipped = _mean_normalize_start_weights(clipped, loss_mask, block_size)
    mixed = (1.0 - float(alpha)) + float(alpha) * clipped
    return mixed.masked_fill(~start_valid, 0.0)


@torch.no_grad()
def compute_accuracy(
    logits: torch.Tensor,  # shape: [1, num_anchors * block_size, vocab_size]
    targets: torch.Tensor,  # shape: [1, num_anchors * block_size]
    loss_mask: torch.Tensor,  # shape: [1, num_anchors * block_size]
    block_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute token prediction accuracy with block-wise breakdown.

    Compares predicted tokens (argmax of logits) against ground truth targets,
    masked by loss_mask. Computes per-position accuracy within each block
    (useful for analyzing positional biases in block-based draft models
    like DFlash).

    Args:
        logits: Model predictions [1, num_anchors * block_size, vocab_size]
        targets: Ground truth token IDs [1, num_anchors * block_size]
        loss_mask: Binary mask for positions to include
            [1, num_anchors * block_size]
        block_size: Size of blocks for positional accuracy breakdown (default: 1)

    Returns:
        tuple: (overall_accuracy, per_position_accuracies)
            - overall_accuracy: Scalar float tensor, fraction correct
            - per_position_accuracies: Float tensor of shape [block_size]
              with accuracy at each position within the block
    """
    predicted_tokens = torch.argmax(
        logits, dim=-1
    )  # shape: [1, num_anchors * block_size]
    correct = predicted_tokens == targets
    correct = torch.logical_and(correct, loss_mask)

    correct = correct.reshape(1, -1, block_size)  # shape: [1, num_anchors, block_size]
    loss_mask = loss_mask.reshape(
        1, -1, block_size
    )  # shape: [1, num_anchors, block_size]

    per_block_idx_sum = correct.float().sum(dim=1)  # shape: [1, block_size]
    per_block_idx_denom = loss_mask.float().sum(dim=1)  # shape: [1, block_size]

    total_sum = per_block_idx_sum.sum()  # shape: [1]
    total_denom = per_block_idx_denom.sum()  # shape: [1]

    return total_sum / (total_denom + 1e-5), (
        per_block_idx_sum / (per_block_idx_denom + 1e-5)
    ).reshape(-1)
    # shape: [1], [block_size]


@torch.no_grad()
def compute_offline_prefix_acceptance(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact-match prefix acceptance on fixed rollout targets.

    For each anchor block, position i is accepted only if every speculative
    token from positions 1..i matches the fixed rollout target. Anchor position
    0 is the clean token and is counted by convention in the returned length.
    """
    if block_size <= 1:
        return logits.new_tensor(1.0), logits.new_zeros((0,), dtype=torch.float32)

    B, T, _ = logits.shape  # noqa: N806
    if T % block_size != 0:
        raise ValueError(
            f"Sequence dimension {T} must be divisible by block_size={block_size}"
        )

    predicted_tokens = torch.argmax(logits, dim=-1)
    correct = (predicted_tokens == targets).view(B, T // block_size, block_size)
    valid = loss_mask.to(torch.bool).view(B, T // block_size, block_size)

    correct = correct[:, :, 1:]
    valid = valid[:, :, 1:]
    prefix_valid = torch.cumprod(valid.to(torch.int32), dim=-1).to(torch.float32)
    prefix_correct = torch.cumprod(
        (correct & valid).to(torch.int32),
        dim=-1,
    ).to(torch.float32)

    per_position = prefix_correct.sum(dim=(0, 1)) / (
        prefix_valid.sum(dim=(0, 1)) + 1e-5
    )
    accept_len = 1.0 + per_position.sum()
    return accept_len, per_position


def loss_function(
    logits,  # shape: [1, num_anchors*block_size, vocab_size]
    target_ids,  # shape: [1, num_anchors*block_size]
    loss_mask,  # shape: [1, num_anchors*block_size]
    block_size=8,
    gamma=4.0,
    start_weights: torch.Tensor | None = None,
):
    """Compute weighted cross-entropy loss for DFlash draft model.

    Applies exponential decay weighting based on position within blocks,
    with anchor positions (first in each block) weighted to zero.

    Args:
        logits: Model logits [B, T, V]
        target_ids: Target token IDs [B, T], -100 for ignore
        loss_mask: Binary mask [B, T]
        block_size: Size of blocks for position weighting (default: 8)
        gamma: Temperature for exponential decay (default: 4.0)

    Returns:
        Scalar loss tensor
    """
    B, T, V = logits.shape  # noqa: N806

    ce = torch.nn.functional.cross_entropy(
        logits.reshape(B * T, V),
        target_ids.reshape(B * T),
        reduction="none",
        ignore_index=-100,
    ).view(B, T)

    w, m = _position_weights(
        loss_mask,
        block_size,
        gamma,
        logits.dtype,
        start_weights=start_weights,
    )

    ce = ce * w * m

    denom = (m * w).sum(dim=1) + 1e-5
    return (ce.sum(dim=1) / denom).mean()


def soft_forward_kl_loss_function(
    logits: torch.Tensor,  # shape: [1, num_anchors*block_size, vocab_size]
    target_logits: torch.Tensor,  # shape: [1, num_anchors*block_size, vocab_size]
    loss_mask: torch.Tensor,  # shape: [1, num_anchors*block_size]
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute soft forward-KL training loss for DFlash.

    This uses the cross-entropy term of KL(target || draft), matching the
    training objective used by SpecForge forward_kl:
        -sum softmax(target_logits) * log_softmax(draft_logits)
    The target entropy is constant with respect to draft weights, so skipping it
    keeps the objective fast without changing gradients.
    """
    B, T, _ = logits.shape  # noqa: N806

    log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    with torch.no_grad():
        target_probs = torch.nn.functional.softmax(target_logits.float(), dim=-1)
    elementwise_loss = -(target_probs * log_probs).sum(dim=-1)

    w, m = _position_weights(
        loss_mask,
        block_size,
        gamma,
        logits.dtype,
        start_weights=start_weights,
    )
    weighted_loss = elementwise_loss * w * m

    denom = (m * w).sum(dim=1) + 1e-5
    return (weighted_loss.sum(dim=1) / denom).mean()


def soft_tvd_loss_function(
    logits: torch.Tensor,  # shape: [1, num_anchors*block_size, vocab_size]
    target_logits: torch.Tensor,  # shape: [1, num_anchors*block_size, vocab_size]
    loss_mask: torch.Tensor,  # shape: [1, num_anchors*block_size]
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact total variation distance to verifier probabilities.

    TVD(target, draft) = 0.5 * sum_i |p_target(i) - p_draft(i)|.
    This uses the same dense teacher logits as forward_kl, but avoids
    log_softmax and the elementwise multiply/reduce from KL.
    """
    B, T, _ = logits.shape  # noqa: N806

    draft_probs = torch.nn.functional.softmax(logits, dim=-1)
    with torch.no_grad():
        target_probs = torch.nn.functional.softmax(target_logits, dim=-1)
    elementwise_loss = 0.5 * torch.sum(
        torch.abs(draft_probs - target_probs),
        dim=-1,
        dtype=torch.float32,
    )

    w, m = _position_weights(
        loss_mask,
        block_size,
        gamma,
        logits.dtype,
        start_weights=start_weights,
    )
    weighted_loss = elementwise_loss * w * m

    denom = (m * w).sum(dim=1) + 1e-5
    return (weighted_loss.sum(dim=1) / denom).mean()


@torch.no_grad()
def compute_acceptance_rate(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor | None,
    block_size: int = 1,
):
    """Compute acceptance rate using EAGLE 3 criteria.

    EAGLE 3 acceptance formula: acceptance_prob = min(1, p / p_draft)
    where p is the target model's probability and p_draft is the draft
    model's probability.
    TODO: Properly refactor this function to be more modular and reusable

    Args:
        draft_logits: Logits from the draft model [1, seq_len, vocab_size]
        target_logits: Logits from the target/verifier model [1, seq_len, vocab_size]
        loss_mask: Mask indicating which positions to include [1, seq_len]
        block_size: Size of each block for position-wise calculation

    Returns:
        If block_size == 1: overall acceptance rate
        Otherwise: (overall acceptance rate, list of per-position acceptance rates)
    """
    draft_probs = torch.nn.functional.softmax(draft_logits, dim=-1)
    target_probs = torch.nn.functional.softmax(target_logits, dim=-1)

    draft_tokens = torch.argmax(draft_logits, dim=-1)

    draft_token_probs_from_draft = torch.gather(
        draft_probs, dim=-1, index=draft_tokens.unsqueeze(-1)
    ).squeeze(-1)

    draft_token_probs_from_target = torch.gather(
        target_probs, dim=-1, index=draft_tokens.unsqueeze(-1)
    ).squeeze(-1)

    acceptance_prob = torch.clamp(
        draft_token_probs_from_target / (draft_token_probs_from_draft + 1e-10),
        max=1.0,
    )
    accepted = acceptance_prob

    if block_size != 1:
        acc_rates = []
        assert loss_mask is not None  # noqa: S101
        for i in range(1, block_size):
            pos_accepted = torch.masked_select(
                accepted[:, i::block_size],
                loss_mask.to(torch.bool)[:, i::block_size],
            )
            acc_rates.append(pos_accepted.float().mean())

    if loss_mask is not None:
        accepted = torch.masked_select(accepted, loss_mask.to(torch.bool))

    overall_acceptance = accepted.float().mean()

    if block_size == 1:
        return overall_acceptance
    else:
        return overall_acceptance, acc_rates


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int = 1,
    target_logits: torch.Tensor | None = None,
    start_target_logits: torch.Tensor | None = None,
    prev_token_logits: torch.Tensor | None = None,
    anchor_target_ids: torch.Tensor | None = None,
    prev_token_valid: torch.Tensor | None = None,
    loss_type: str = LOSS_TYPE_CE,
    position_weight_gamma: float = 4.0,
    start_weight_type: str = START_WEIGHT_NONE,
    start_weight_alpha: float = 0.5,
    start_weight_clip_min: float = 0.75,
    start_weight_clip_max: float = 1.25,
) -> tuple[torch.Tensor, dict]:
    """Compute loss and accuracy metrics for draft model predictions.

    Args:
        logits: Model logits [B, T, V]
        targets: Target token IDs [B, T]
        loss_mask: Binary mask [B, T]
        block_size: Block size for per-position metrics

    Returns:
        Tuple of (loss, metrics_dict) where metrics_dict contains:
            - loss: Scalar loss value
            - full_acc: Overall accuracy
            - position {i} acc: Accuracy at position i within blocks
    """
    start_weights = None
    prev_reject_stats = None
    if start_weight_type in (
        START_WEIGHT_DRAFT_REJECT,
        START_WEIGHT_MIXED_DRAFT_REJECT,
        START_WEIGHT_MIXED_CLIPPED_DRAFT_REJECT,
    ):
        if start_target_logits is None:
            if target_logits is None:
                raise ValueError(
                    "target_logits or start_target_logits is required for "
                    "draft_reject start weights"
                )
            start_target_logits = target_logits[:, 1::block_size, :]
        start_weights = compute_draft_reject_start_weights(
            logits,
            start_target_logits,
            loss_mask,
            block_size,
        )
        if start_weight_type == START_WEIGHT_MIXED_DRAFT_REJECT:
            start_weights = mix_with_unit_start_weights(
                start_weights,
                loss_mask,
                block_size,
                start_weight_alpha,
            )
        elif start_weight_type == START_WEIGHT_MIXED_CLIPPED_DRAFT_REJECT:
            start_weights = mix_with_clipped_unit_start_weights(
                start_weights,
                loss_mask,
                block_size,
                start_weight_alpha,
                start_weight_clip_min,
                start_weight_clip_max,
            )
    elif start_weight_type in PREV_TOKEN_START_WEIGHT_TYPES:
        if prev_token_logits is None or anchor_target_ids is None:
            raise ValueError(
                "prev_token_logits and anchor_target_ids are required for "
                "prev_token_reject start weights"
            )
        raw_start_weights, q_prev, stat_valid = compute_prev_token_reject_start_weights(
            prev_token_logits,
            anchor_target_ids,
            loss_mask,
            block_size,
            prev_token_valid=prev_token_valid,
        )
        start_weights = raw_start_weights
        if start_weight_type in (
            START_WEIGHT_MIXED_PREV_TOKEN_REJECT,
            START_WEIGHT_MIXED_PREV_TOKEN_REJECT_REUSE,
        ):
            start_weights = mix_with_unit_start_weights(
                raw_start_weights,
                loss_mask,
                block_size,
                start_weight_alpha,
            )
        elif start_weight_type in (
            START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT,
            START_WEIGHT_MIXED_CLIPPED_PREV_TOKEN_REJECT_REUSE,
        ):
            start_weights = mix_with_clipped_unit_start_weights(
                raw_start_weights,
                loss_mask,
                block_size,
                start_weight_alpha,
                start_weight_clip_min,
                start_weight_clip_max,
            )

        stat_valid_float = stat_valid.to(raw_start_weights.dtype)
        stat_denom = stat_valid_float.sum() + 1e-5
        weight_for_min = raw_start_weights.masked_fill(~stat_valid, float("inf"))
        weight_for_max = raw_start_weights.masked_fill(~stat_valid, float("-inf"))
        has_valid = stat_valid.any()
        prev_reject_stats = {
            "prev_reject_weight_mean": (
                raw_start_weights * stat_valid_float
            ).sum()
            / stat_denom,
            "prev_reject_weight_min": torch.where(
                has_valid,
                weight_for_min.min(),
                raw_start_weights.new_zeros(()),
            ),
            "prev_reject_weight_max": torch.where(
                has_valid,
                weight_for_max.max(),
                raw_start_weights.new_zeros(()),
            ),
            "prev_reject_q_mean": (q_prev * stat_valid_float).sum() / stat_denom,
        }
    elif start_weight_type != START_WEIGHT_NONE:
        raise ValueError(f"Unknown DFlash start_weight_type: {start_weight_type}")

    if loss_type == LOSS_TYPE_CE:
        loss = loss_function(
            logits,
            targets,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
        )
    elif loss_type == LOSS_TYPE_FORWARD_KL:
        if target_logits is None:
            raise ValueError("target_logits is required for forward_kl loss")
        loss = soft_forward_kl_loss_function(
            logits,
            target_logits,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
        )
    elif loss_type == LOSS_TYPE_TVD:
        if target_logits is None:
            raise ValueError("target_logits is required for tvd loss")
        loss = soft_tvd_loss_function(
            logits,
            target_logits,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
        )
    else:
        raise ValueError(f"Unknown DFlash loss_type: {loss_type}")

    full_acc, per_position_acc = compute_accuracy(
        logits, targets, loss_mask, block_size
    )
    offline_prefix_accept_len, offline_prefix_pos = compute_offline_prefix_acceptance(
        logits,
        targets,
        loss_mask,
        block_size,
    )

    metrics: dict[str, Any] = {}
    metrics["loss"] = loss.detach().clone()
    metrics["full_acc"] = full_acc
    metrics["offline_prefix_accept_len"] = offline_prefix_accept_len
    if start_weights is not None:
        valid_starts = loss_mask[:, 1::block_size].to(start_weights.dtype)
        metrics["start_weight_mean"] = (start_weights * valid_starts).sum() / (
            valid_starts.sum() + 1e-5
        )
    if prev_reject_stats is not None:
        metrics.update(prev_reject_stats)

    for pos in range(1, len(per_position_acc)):
        metrics[f"position {pos} acc"] = per_position_acc[pos]
    for pos, value in enumerate(offline_prefix_pos, start=1):
        metrics[f"offline_prefix_pos{pos}"] = value
    return loss, metrics
