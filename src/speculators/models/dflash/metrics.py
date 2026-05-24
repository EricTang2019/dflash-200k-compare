"""Metrics and loss functions for DFlash draft model."""

from typing import Any

import torch

LOSS_TYPE_CE = "ce"
LOSS_TYPE_CE_PROCESSED_FORWARD_KL = "ce_processed_forward_kl"
LOSS_TYPE_CE_PROCESSED_OVERLAP = "ce_processed_overlap"
LOSS_TYPE_FORWARD_KL = "forward_kl"
LOSS_TYPE_PROCESSED_FORWARD_KL = "processed_forward_kl"
LOSS_TYPE_TEACHER_GREEDY_CE = "teacher_greedy_ce"
LOSS_TYPE_TOPK_FORWARD_KL = "topk_forward_kl"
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
START_WEIGHT_DP_START = "dp_start"
START_WEIGHT_MIXED_DP_START = "mixed_dp_start"
START_WEIGHT_MIXED_CLIPPED_DP_START = "mixed_clipped_dp_start"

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

DP_START_WEIGHT_TYPES = (
    START_WEIGHT_DP_START,
    START_WEIGHT_MIXED_DP_START,
    START_WEIGHT_MIXED_CLIPPED_DP_START,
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


@torch._dynamo.disable
@torch.no_grad()
def compute_dp_start_weights(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    anchor_positions: torch.Tensor,
    anchor_valid: torch.Tensor,
    initial_start_valid: torch.Tensor,
    total_valid_starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute block-start visitation probabilities by exact-match DP.

    The DP follows the fixed rollout path. If a block starts at anchor position
    s and accepts k draft tokens, the verifier contributes one target token and
    the next block starts at s + k + 1. For each sampled anchor s, q_{s,i} is the
    draft probability assigned to rollout token y_{s+i}. The recurrence is:

        p_start[next] += p_start[s] * P(accept exactly k | s)

    This is strict when all valid generated starts in the packed sequence are
    included in anchor_positions. If max_anchors subsamples starts, the returned
    weights are the same DP restricted to the sampled anchor graph; the coverage
    metric reports that approximation.
    """
    if logits.shape[:2] != target_ids.shape:
        raise ValueError(
            f"logits and target_ids disagree: {logits.shape[:2]} vs "
            f"{target_ids.shape}"
        )
    if logits.shape[1] % block_size != 0:
        raise ValueError(
            f"Sequence dimension {logits.shape[1]} must be divisible by "
            f"block_size={block_size}"
        )

    batch_size, total_positions, _ = logits.shape
    num_anchors = total_positions // block_size
    gamma = block_size - 1
    device = logits.device

    block_logits = logits.view(batch_size, num_anchors, block_size, -1)
    block_targets = target_ids.view(batch_size, num_anchors, block_size)
    block_mask = loss_mask.view(batch_size, num_anchors, block_size).to(torch.bool)

    token_logits = block_logits[:, :, 1:, :].float()
    token_targets = block_targets[:, :, 1:]
    token_valid = block_mask[:, :, 1:] & (token_targets >= 0)
    gather_ids = token_targets.clamp_min(0).unsqueeze(-1)

    target_logits = torch.gather(token_logits, dim=-1, index=gather_ids).squeeze(-1)
    log_denoms = torch.logsumexp(token_logits, dim=-1)
    target_probs = torch.exp(target_logits - log_denoms)
    target_probs = torch.where(token_valid, target_probs, torch.zeros_like(target_probs))

    # The DP graph is tiny ([num_anchors, block_size - 1]) but sequential.
    # Running it on CPU avoids thousands of tiny serialized GPU kernels in the
    # training hot path while keeping the expensive vocab logsumexp on GPU.
    target_probs = target_probs.detach().cpu()
    anchor_positions = anchor_positions.detach().cpu()
    anchor_valid = anchor_valid.detach().cpu()
    initial_start_valid = initial_start_valid.detach().cpu()
    if total_valid_starts is not None:
        total_valid_starts = total_valid_starts.detach().cpu()
    cpu_device = target_probs.device

    survival = torch.cumprod(target_probs, dim=-1)
    survival_before = torch.cat(
        [
            torch.ones(
                batch_size,
                num_anchors,
                1,
                device=cpu_device,
                dtype=target_probs.dtype,
            ),
            survival[:, :, :-1],
        ],
        dim=-1,
    )
    exact_reject = survival_before * (1.0 - target_probs)
    exact_accept_all = survival[:, :, -1:].clone()
    transition_probs = torch.cat([exact_reject, exact_accept_all], dim=-1)

    sort_order = torch.argsort(anchor_positions)
    sorted_positions = anchor_positions[sort_order]
    transition_probs = transition_probs[:, sort_order, :]
    sorted_start_valid = anchor_valid[sort_order].view(1, num_anchors)
    sorted_start_valid = sorted_start_valid.expand(batch_size, -1)
    sorted_initial = initial_start_valid[sort_order].view(1, num_anchors)
    sorted_initial = sorted_initial.expand(batch_size, -1) & sorted_start_valid

    start_probs = sorted_initial.to(transition_probs.dtype)
    offsets = torch.arange(
        1,
        gamma + 2,
        device=cpu_device,
        dtype=sorted_positions.dtype,
    )

    valid_anchor_count = int(sorted_start_valid.any(dim=0).sum().item())
    for idx in range(valid_anchor_count):
        active_prob = start_probs[:, idx] * sorted_start_valid[:, idx].to(
            transition_probs.dtype
        )
        next_positions = sorted_positions[idx] + offsets
        next_locs = torch.searchsorted(sorted_positions, next_positions)
        next_locs = next_locs.clamp_max(num_anchors - 1)
        matched = sorted_positions[next_locs] == next_positions
        contrib = active_prob.unsqueeze(-1) * transition_probs[:, idx, :]
        contrib = contrib * matched.view(1, -1).to(contrib.dtype)
        start_probs.scatter_add_(
            dim=1,
            index=next_locs.view(1, -1).expand(batch_size, -1),
            src=contrib,
        )

    start_probs = start_probs.masked_fill(~sorted_start_valid, 0.0)
    unsorted_start_probs = torch.empty_like(start_probs)
    unsorted_start_probs[:, sort_order] = start_probs

    valid = anchor_valid.view(1, num_anchors).expand(batch_size, -1)
    valid_float = valid.to(unsorted_start_probs.dtype)
    denom = valid_float.sum() + 1e-5
    has_valid = valid.any()
    stat_values = unsorted_start_probs.masked_fill(~valid, 0.0)
    stat_min_values = unsorted_start_probs.masked_fill(~valid, float("inf"))
    stat_max_values = unsorted_start_probs.masked_fill(~valid, float("-inf"))

    selected_valid = valid_float.sum()
    if total_valid_starts is None:
        coverage = unsorted_start_probs.new_ones(())
    else:
        coverage = selected_valid / total_valid_starts.to(
            device=device, dtype=selected_valid.dtype
        ).clamp_min(1.0)

    stats = {
        "dp_start_weight_mean": (stat_values.sum() / denom).to(device),
        "dp_start_weight_min": torch.where(
            has_valid,
            stat_min_values.min(),
            unsorted_start_probs.new_zeros(()),
        ).to(device),
        "dp_start_weight_max": torch.where(
            has_valid,
            stat_max_values.max(),
            unsorted_start_probs.new_zeros(()),
        ).to(device),
        "dp_start_anchor_coverage": coverage.to(device),
    }
    return unsorted_start_probs.to(device), stats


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
    aux_weight: float = 0.0,
    aux_temperature: float = 1.0,
    aux_top_k: int = 0,
) -> torch.Tensor:
    """Compute soft forward-KL training loss for DFlash.

    This uses the cross-entropy term of KL(target || draft), matching the
    training objective used by SpecForge forward_kl:
        -sum softmax(target_logits / temperature) * log_softmax(draft_logits)
    The target entropy is constant with respect to draft weights, so skipping it
    keeps the objective fast without changing gradients.
    """
    B, T, _ = logits.shape  # noqa: N806

    draft_logits = logits.float()
    teacher_logits = target_logits.float()
    if aux_temperature <= 0.0:
        raise ValueError("aux_temperature must be positive")
    log_probs = torch.nn.functional.log_softmax(draft_logits, dim=-1)
    with torch.no_grad():
        target_probs = torch.nn.functional.softmax(
            teacher_logits / aux_temperature,
            dim=-1,
        )
    elementwise_loss = -(target_probs * log_probs).sum(dim=-1)

    if aux_weight > 0.0:
        if aux_top_k > 0:
            vocab_size = draft_logits.shape[-1]
            top_k = min(aux_top_k, vocab_size)
            with torch.no_grad():
                _teacher_top_values, teacher_top_indices = torch.topk(
                    teacher_logits,
                    k=top_k,
                    dim=-1,
                )
                teacher_top_logits = torch.gather(
                    teacher_logits,
                    dim=-1,
                    index=teacher_top_indices,
                )
                teacher_top_probs = torch.nn.functional.softmax(
                    teacher_top_logits / aux_temperature,
                    dim=-1,
                )
            draft_top_logits = torch.gather(
                draft_logits,
                dim=-1,
                index=teacher_top_indices,
            )
            draft_top_log_probs = torch.nn.functional.log_softmax(
                draft_top_logits / aux_temperature,
                dim=-1,
            )
            aux_elementwise_loss = -(
                teacher_top_probs * draft_top_log_probs
            ).sum(dim=-1)
        else:
            aux_log_probs = torch.nn.functional.log_softmax(
                draft_logits / aux_temperature,
                dim=-1,
            )
            with torch.no_grad():
                aux_target_probs = torch.nn.functional.softmax(
                    teacher_logits / aux_temperature,
                    dim=-1,
                )
            aux_elementwise_loss = -(
                aux_target_probs * aux_log_probs
            ).sum(dim=-1)
        elementwise_loss = elementwise_loss + aux_weight * aux_elementwise_loss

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


def teacher_greedy_ce_loss_function(
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute CE against the verifier greedy token at each position."""
    with torch.no_grad():
        teacher_targets = torch.argmax(target_logits, dim=-1)
    return loss_function(
        logits,
        teacher_targets,
        loss_mask,
        block_size,
        gamma=gamma,
        start_weights=start_weights,
    )


def topk_forward_kl_loss_function(
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
    temperature: float = 1.0,
    top_k: int = 5,
) -> torch.Tensor:
    """Compute forward KL only on the verifier top-k conditional distribution."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive for topk_forward_kl")

    draft_logits = logits.float()
    teacher_logits = target_logits.float()
    vocab_size = draft_logits.shape[-1]
    top_k = min(int(top_k), vocab_size)

    with torch.no_grad():
        _teacher_top_values, teacher_top_indices = torch.topk(
            teacher_logits,
            k=top_k,
            dim=-1,
        )
        teacher_top_logits = torch.gather(
            teacher_logits,
            dim=-1,
            index=teacher_top_indices,
        )
        teacher_top_probs = torch.nn.functional.softmax(
            teacher_top_logits / temperature,
            dim=-1,
        )

    draft_top_logits = torch.gather(
        draft_logits,
        dim=-1,
        index=teacher_top_indices,
    )
    draft_top_log_probs = torch.nn.functional.log_softmax(
        draft_top_logits / temperature,
        dim=-1,
    )
    elementwise_loss = -(teacher_top_probs * draft_top_log_probs).sum(dim=-1)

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


def processed_forward_kl_loss_function(
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
    temperature: float = 0.6,
    top_k: int = 20,
    top_p: float = 0.95,
    match_draft_temperature: bool = False,
) -> torch.Tensor:
    """Match the verifier distribution after rollout sampling truncation."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive for processed_forward_kl")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    draft_logits = logits.float()
    teacher_logits = target_logits.float()
    vocab_size = draft_logits.shape[-1]
    top_k = min(int(top_k), vocab_size)

    with torch.no_grad():
        teacher_top_values, teacher_top_indices = torch.topk(
            teacher_logits,
            k=top_k,
            dim=-1,
        )
        teacher_top_probs = torch.nn.functional.softmax(
            teacher_top_values / temperature,
            dim=-1,
        )
        if top_p < 1.0:
            sorted_probs, sorted_order = torch.sort(
                teacher_top_probs,
                descending=True,
                dim=-1,
            )
            sorted_indices = torch.gather(
                teacher_top_indices,
                dim=-1,
                index=sorted_order,
            )
            cumulative_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
            keep = cumulative_before < top_p
            keep[..., 0] = True
            teacher_processed_probs = sorted_probs.masked_fill(~keep, 0.0)
            teacher_processed_probs = teacher_processed_probs / (
                teacher_processed_probs.sum(dim=-1, keepdim=True) + 1e-8
            )
            teacher_processed_indices = sorted_indices
        else:
            teacher_processed_probs = teacher_top_probs
            teacher_processed_indices = teacher_top_indices

    draft_logit_scale = temperature if match_draft_temperature else 1.0
    draft_log_probs = torch.nn.functional.log_softmax(
        draft_logits / draft_logit_scale,
        dim=-1,
    )
    draft_processed_log_probs = torch.gather(
        draft_log_probs,
        dim=-1,
        index=teacher_processed_indices,
    )
    elementwise_loss = -(
        teacher_processed_probs * draft_processed_log_probs
    ).sum(dim=-1)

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


def ce_processed_forward_kl_loss_function(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
    aux_weight: float = 0.25,
    temperature: float = 0.6,
    top_k: int = 20,
    top_p: float = 0.95,
    match_draft_temperature: bool = False,
) -> torch.Tensor:
    """Hard rollout CE plus a processed-teacher forward-KL auxiliary."""
    if aux_weight < 0.0:
        raise ValueError("aux_weight must be non-negative")

    B, T, V = logits.shape  # noqa: N806
    ce = torch.nn.functional.cross_entropy(
        logits.view(B * T, V),
        targets.view(B * T),
        ignore_index=-100,
        reduction="none",
    ).view(B, T)

    if aux_weight > 0.0:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive for ce_processed_forward_kl")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")

        draft_logits = logits.float()
        teacher_logits = target_logits.float()
        vocab_size = draft_logits.shape[-1]
        top_k = min(int(top_k), vocab_size)

        with torch.no_grad():
            teacher_top_values, teacher_top_indices = torch.topk(
                teacher_logits,
                k=top_k,
                dim=-1,
            )
            teacher_top_probs = torch.nn.functional.softmax(
                teacher_top_values / temperature,
                dim=-1,
            )
            if top_p < 1.0:
                sorted_probs, sorted_order = torch.sort(
                    teacher_top_probs,
                    descending=True,
                    dim=-1,
                )
                sorted_indices = torch.gather(
                    teacher_top_indices,
                    dim=-1,
                    index=sorted_order,
                )
                cumulative_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
                keep = cumulative_before < top_p
                keep[..., 0] = True
                teacher_processed_probs = sorted_probs.masked_fill(~keep, 0.0)
                teacher_processed_probs = teacher_processed_probs / (
                    teacher_processed_probs.sum(dim=-1, keepdim=True) + 1e-8
                )
                teacher_processed_indices = sorted_indices
            else:
                teacher_processed_probs = teacher_top_probs
                teacher_processed_indices = teacher_top_indices

        draft_logit_scale = temperature if match_draft_temperature else 1.0
        draft_log_probs = torch.nn.functional.log_softmax(
            draft_logits / draft_logit_scale,
            dim=-1,
        )
        draft_processed_log_probs = torch.gather(
            draft_log_probs,
            dim=-1,
            index=teacher_processed_indices,
        )
        processed_loss = -(
            teacher_processed_probs * draft_processed_log_probs
        ).sum(dim=-1)
        ce = ce + float(aux_weight) * processed_loss

    w, m = _position_weights(
        loss_mask,
        block_size,
        gamma,
        logits.dtype,
        start_weights=start_weights,
    )
    weighted_loss = ce * w * m

    denom = (m * w).sum(dim=1) + 1e-5
    return (weighted_loss.sum(dim=1) / denom).mean()


def ce_processed_overlap_loss_function(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int = 8,
    gamma: float = 4.0,
    start_weights: torch.Tensor | None = None,
    aux_weight: float = 0.25,
    temperature: float = 0.6,
    top_k: int = 20,
    top_p: float = 0.95,
    match_draft_temperature: bool = False,
) -> torch.Tensor:
    """Hard rollout CE plus a processed teacher/draft overlap auxiliary."""
    if aux_weight < 0.0:
        raise ValueError("aux_weight must be non-negative")

    B, T, V = logits.shape  # noqa: N806
    ce = torch.nn.functional.cross_entropy(
        logits.view(B * T, V),
        targets.view(B * T),
        ignore_index=-100,
        reduction="none",
    ).view(B, T)

    if aux_weight > 0.0:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive for ce_processed_overlap")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")

        draft_logits = logits.float()
        teacher_logits = target_logits.float()
        vocab_size = draft_logits.shape[-1]
        top_k = min(int(top_k), vocab_size)

        with torch.no_grad():
            teacher_top_values, teacher_top_indices = torch.topk(
                teacher_logits,
                k=top_k,
                dim=-1,
            )
            teacher_top_probs = torch.nn.functional.softmax(
                teacher_top_values / temperature,
                dim=-1,
            )
            if top_p < 1.0:
                sorted_probs, sorted_order = torch.sort(
                    teacher_top_probs,
                    descending=True,
                    dim=-1,
                )
                sorted_indices = torch.gather(
                    teacher_top_indices,
                    dim=-1,
                    index=sorted_order,
                )
                cumulative_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
                keep = cumulative_before < top_p
                keep[..., 0] = True
                teacher_processed_probs = sorted_probs.masked_fill(~keep, 0.0)
                teacher_processed_probs = teacher_processed_probs / (
                    teacher_processed_probs.sum(dim=-1, keepdim=True) + 1e-8
                )
                teacher_processed_indices = sorted_indices
            else:
                teacher_processed_probs = teacher_top_probs
                teacher_processed_indices = teacher_top_indices

        draft_logit_scale = temperature if match_draft_temperature else 1.0
        draft_probs = torch.nn.functional.softmax(
            draft_logits / draft_logit_scale,
            dim=-1,
        )
        draft_processed_probs = torch.gather(
            draft_probs,
            dim=-1,
            index=teacher_processed_indices,
        )
        overlap = torch.minimum(
            teacher_processed_probs,
            draft_processed_probs,
        ).sum(dim=-1)
        overlap_loss = -torch.log(overlap.clamp_min(1e-8))
        ce = ce + float(aux_weight) * overlap_loss

    w, m = _position_weights(
        loss_mask,
        block_size,
        gamma,
        logits.dtype,
        start_weights=start_weights,
    )
    weighted_loss = ce * w * m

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
    anchor_positions: torch.Tensor | None = None,
    anchor_valid: torch.Tensor | None = None,
    initial_start_valid: torch.Tensor | None = None,
    total_valid_starts: torch.Tensor | None = None,
    loss_type: str = LOSS_TYPE_CE,
    position_weight_gamma: float = 4.0,
    fkl_aux_weight: float = 0.0,
    fkl_aux_temperature: float = 1.0,
    fkl_aux_top_k: int = 0,
    fkl_aux_top_p: float = 1.0,
    fkl_aux_match_draft_temperature: bool = False,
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
    dp_start_stats = None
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
    elif start_weight_type in DP_START_WEIGHT_TYPES:
        if anchor_positions is None or anchor_valid is None or initial_start_valid is None:
            raise ValueError(
                "anchor_positions, anchor_valid, and initial_start_valid are required for "
                "dp_start weights"
            )
        raw_start_weights, dp_start_stats = compute_dp_start_weights(
            logits,
            targets,
            loss_mask,
            block_size,
            anchor_positions,
            anchor_valid,
            initial_start_valid,
            total_valid_starts=total_valid_starts,
        )
        if start_weight_type == START_WEIGHT_DP_START:
            start_weights = _mean_normalize_start_weights(
                raw_start_weights,
                loss_mask,
                block_size,
            )
        elif start_weight_type == START_WEIGHT_MIXED_DP_START:
            start_weights = mix_with_unit_start_weights(
                raw_start_weights,
                loss_mask,
                block_size,
                start_weight_alpha,
            )
        elif start_weight_type == START_WEIGHT_MIXED_CLIPPED_DP_START:
            start_weights = mix_with_clipped_unit_start_weights(
                raw_start_weights,
                loss_mask,
                block_size,
                start_weight_alpha,
                start_weight_clip_min,
                start_weight_clip_max,
            )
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
    elif loss_type == LOSS_TYPE_CE_PROCESSED_FORWARD_KL:
        if target_logits is None:
            raise ValueError(
                "target_logits is required for ce_processed_forward_kl loss"
            )
        top_k = fkl_aux_top_k if fkl_aux_top_k > 0 else 20
        loss = ce_processed_forward_kl_loss_function(
            logits,
            targets,
            target_logits,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
            aux_weight=fkl_aux_weight,
            temperature=fkl_aux_temperature,
            top_k=top_k,
            top_p=fkl_aux_top_p,
            match_draft_temperature=fkl_aux_match_draft_temperature,
        )
    elif loss_type == LOSS_TYPE_CE_PROCESSED_OVERLAP:
        if target_logits is None:
            raise ValueError("target_logits is required for ce_processed_overlap loss")
        top_k = fkl_aux_top_k if fkl_aux_top_k > 0 else 20
        loss = ce_processed_overlap_loss_function(
            logits,
            targets,
            target_logits,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
            aux_weight=fkl_aux_weight,
            temperature=fkl_aux_temperature,
            top_k=top_k,
            top_p=fkl_aux_top_p,
            match_draft_temperature=fkl_aux_match_draft_temperature,
        )
    elif loss_type == LOSS_TYPE_TEACHER_GREEDY_CE:
        if target_logits is None:
            raise ValueError("target_logits is required for teacher_greedy_ce loss")
        loss = teacher_greedy_ce_loss_function(
            logits,
            target_logits,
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
            aux_weight=fkl_aux_weight,
            aux_temperature=fkl_aux_temperature,
            aux_top_k=fkl_aux_top_k,
        )
    elif loss_type == LOSS_TYPE_PROCESSED_FORWARD_KL:
        if target_logits is None:
            raise ValueError("target_logits is required for processed_forward_kl loss")
        top_k = fkl_aux_top_k if fkl_aux_top_k > 0 else 20
        loss = processed_forward_kl_loss_function(
            logits,
            target_logits,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
            temperature=fkl_aux_temperature,
            top_k=top_k,
            top_p=fkl_aux_top_p,
            match_draft_temperature=fkl_aux_match_draft_temperature,
        )
    elif loss_type == LOSS_TYPE_TOPK_FORWARD_KL:
        if target_logits is None:
            raise ValueError("target_logits is required for topk_forward_kl loss")
        top_k = fkl_aux_top_k if fkl_aux_top_k > 0 else 5
        loss = topk_forward_kl_loss_function(
            logits,
            target_logits,
            loss_mask,
            block_size,
            gamma=position_weight_gamma,
            start_weights=start_weights,
            temperature=fkl_aux_temperature,
            top_k=top_k,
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
    if dp_start_stats is not None:
        metrics.update(dp_start_stats)

    for pos in range(1, len(per_position_acc)):
        metrics[f"position {pos} acc"] = per_position_acc[pos]
    for pos, value in enumerate(offline_prefix_pos, start=1):
        metrics[f"offline_prefix_pos{pos}"] = value
    return loss, metrics
