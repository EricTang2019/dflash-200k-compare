"""Utility functions for DFlash draft model."""

import torch


def get_base_indices_for_anchored_blocks(
    anchor_positions: torch.Tensor,  # shape: [1, num_anchors]
    block_size: int,
    total_seq_len: int | None = None,
) -> torch.Tensor:  # shape: [num_anchors*block_size]
    anchor_positions = anchor_positions.to(dtype=torch.long).view(-1)
    # dtype: long, shape: [num_anchors]

    offsets = torch.arange(block_size, device=anchor_positions.device, dtype=torch.long)
    idx = (
        anchor_positions[:, None] + offsets[None, :]
    )  # shape: [num_anchors, block_size]

    if (idx < 0).any() or (total_seq_len and (idx >= total_seq_len).any()):
        raise ValueError(
            "Some anchor_positions + offsets are out of range for total_seq_len"
            f"={total_seq_len}. Max={idx.max().item()}, min={idx.min().item()}"
        )

    return idx.reshape(-1)


def select_anchors(
    loss_mask: torch.Tensor,  # shape: [1, total_seq_len]
    num_anchors: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly select anchor positions from valid tokens in sequence.

    Args:
        loss_mask: Binary mask indicating valid positions [1, total_seq_len]
        n: Number of anchors to select per batch item
        block_size: Block size (last block_size positions excluded)

    Returns:
        tuple: (anchors, anchor_valid)
            - anchors: Selected anchor indices [num_anchors]
            - anchor_valid: Boolean mask for valid anchors [num_anchors]
    """
    if loss_mask.ndim != 2:  # noqa: PLR2004
        raise ValueError(f"Expected [B, T], got {loss_mask.shape}")

    if block_size <= 0:
        raise ValueError(f"Expected block size > 0, got {block_size}")

    valid_mask = loss_mask.bool().clone()
    valid_mask[:, -block_size:] = False

    device = loss_mask.device
    valid_mask_1d = valid_mask.squeeze(0)

    # Avoid randperm(... )[:k] inside torch.compile. PyTorch 2.10's Inductor
    # randperm-index rewrite can crash on this pattern, while random scores +
    # topk gives the same uniform-without-replacement anchor sampling.
    scores = torch.rand(valid_mask_1d.shape[0], device=device)
    scores = scores.masked_fill(~valid_mask_1d, -1.0)
    top_values, anchors = torch.topk(scores, k=num_anchors)
    anchor_valid = top_values >= 0
    # Invalid padded anchors still flow through attention construction before
    # their loss is zeroed out. Point them at a real selected anchor when
    # possible so padding placeholders never index a padding-only document.
    safe_anchor = torch.where(
        anchor_valid.any(),
        anchors[torch.argmax(anchor_valid.to(torch.long))],
        torch.zeros((), device=device, dtype=torch.long),
    )
    anchors = torch.where(anchor_valid, anchors, safe_anchor.expand_as(anchors))

    return anchors, anchor_valid
    # shape: [num_anchors], [num_anchors]


def select_all_anchors(
    loss_mask: torch.Tensor,
    num_anchors: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select generated-token anchors in sequence order and pad to fixed shape.

    Returns:
        tuple: (anchors, anchor_valid, raw_anchor_positions, total_valid_starts)
            - anchors: Anchor indices for the forward pass. Invalid entries
              alias a real valid anchor when possible so padding placeholders
              never reach attention mask construction.
            - anchor_valid: Boolean mask for generated-token anchors.
            - raw_anchor_positions: Absolute positions for DP. Invalid padded
              entries are moved past the sequence so they cannot affect the
              sorted transition graph.
            - total_valid_starts: Number of possible generated-token starts
              before the fixed num_anchors cap.
    """
    if loss_mask.ndim != 2:  # noqa: PLR2004
        raise ValueError(f"Expected [B, T], got {loss_mask.shape}")

    if block_size <= 0:
        raise ValueError(f"Expected block size > 0, got {block_size}")
    if num_anchors <= 0:
        raise ValueError(f"Expected num_anchors > 0, got {num_anchors}")

    valid_mask = loss_mask.bool().clone()
    valid_mask[:, -block_size:] = False

    valid_mask_1d = valid_mask.squeeze(0)
    max_anchor_pos = valid_mask_1d.shape[0] - block_size
    candidate_positions = torch.arange(
        max_anchor_pos,
        device=loss_mask.device,
        dtype=torch.long,
    )
    candidate_valid = valid_mask_1d[:max_anchor_pos]
    total_valid_starts = candidate_valid.to(torch.float32).sum()

    topk_count = min(num_anchors, max_anchor_pos)
    scores = torch.where(
        candidate_valid,
        -candidate_positions.to(torch.float32),
        torch.full_like(candidate_positions, float("-inf"), dtype=torch.float32),
    )
    top_values, selected_positions = torch.topk(
        scores,
        k=topk_count,
        sorted=True,
    )
    anchor_valid = torch.isfinite(top_values)

    if topk_count < num_anchors:
        pad_count = num_anchors - topk_count
        selected_positions = torch.cat(
            [
                selected_positions,
                torch.zeros(pad_count, device=loss_mask.device, dtype=torch.long),
            ]
        )
        anchor_valid = torch.cat(
            [
                anchor_valid,
                torch.zeros(pad_count, device=loss_mask.device, dtype=torch.bool),
            ]
        )

    # Invalid padded anchors still participate in forward tensor construction;
    # make them alias a real anchor when one exists, then mask their loss later.
    safe_anchor = torch.where(
        anchor_valid.any(),
        selected_positions[torch.argmax(anchor_valid.to(torch.long))],
        torch.zeros((), device=loss_mask.device, dtype=torch.long),
    )
    anchors = torch.where(
        anchor_valid,
        selected_positions,
        safe_anchor.expand_as(selected_positions),
    )
    invalid_sentinel = torch.full_like(selected_positions, valid_mask_1d.shape[0])
    raw_anchor_positions = torch.where(
        anchor_valid,
        selected_positions,
        invalid_sentinel,
    )

    return anchors, anchor_valid, raw_anchor_positions, total_valid_starts
