import warnings
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from transformers import PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from speculators.model import DraftVocabMixin, SpeculatorModel
from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.attention import create_anchor_block_mask_mod
from speculators.models.dflash.metrics import (
    DP_START_WEIGHT_TYPES,
    HELPER_PREV_TOKEN_START_WEIGHT_TYPES,
    LOSS_TYPE_CE_PROCESSED_FORWARD_KL,
    LOSS_TYPE_CE_PROCESSED_OVERLAP,
    LOSS_TYPE_FORWARD_KL,
    LOSS_TYPE_PROCESSED_FORWARD_KL,
    LOSS_TYPE_TEACHER_GREEDY_CE,
    LOSS_TYPE_TOPK_FORWARD_KL,
    LOSS_TYPE_TVD,
    REUSE_PREV_TOKEN_START_WEIGHT_TYPES,
    START_WEIGHT_DRAFT_REJECT,
    START_WEIGHT_MIXED_CLIPPED_DRAFT_REJECT,
    START_WEIGHT_MIXED_DRAFT_REJECT,
    compute_metrics,
)
from speculators.models.dflash.model_definitions import Qwen3DFlashDecoderLayer
from speculators.models.dflash.utils import (
    get_base_indices_for_anchored_blocks,
    select_all_anchors,
    select_anchors,
)
from speculators.models.utils import resolve_target_layer_ids
from speculators.utils.loading import load_model_layers


@SpeculatorModel.register("dflash")
class DFlashDraftModel(DraftVocabMixin, SpeculatorModel):
    config_class: ClassVar[type[DFlashSpeculatorConfig]] = DFlashSpeculatorConfig  # type: ignore[misc]
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = [  # type: ignore[misc]
        "embed_tokens.weight",
        "t2d",
        "d2t",
    ]
    _keys_to_ignore_on_save: ClassVar[list[str]] = [  # type: ignore[misc,assignment]
        "verifier_lm_head.weight",
        "verifier_norm.weight",
    ]

    t2d: torch.Tensor | None
    d2t: torch.Tensor | None

    def __init__(
        self,
        config: DFlashSpeculatorConfig,
    ) -> None:
        # Forcibly override config settings
        if config.transformer_layer_config._attn_implementation is None:  # noqa: SLF001
            config.transformer_layer_config._attn_implementation = (  # noqa: SLF001
                "simple_flex_attention"
            )
        super().__init__(config=config)
        self._init_vocab(config)

        tl_config = config.transformer_layer_config

        # Number of draft layers is encoded in transformer_layer_config
        num_draft_layers = tl_config.num_hidden_layers
        self.layers = nn.ModuleList(
            [
                Qwen3DFlashDecoderLayer(config.transformer_layer_config, layer_idx)  # type: ignore[arg-type]
                for layer_idx in range(num_draft_layers)
            ]
        )

        if config.aux_hidden_state_layer_ids is None:
            raise ValueError(
                "aux_hidden_state_layer_ids must be set in DFlashSpeculatorConfig. "
                "Use DFlashDraftModel.from_training_args() to resolve defaults."
            )
        self.target_layer_ids = config.aux_hidden_state_layer_ids

        self.norm = Qwen3RMSNorm(
            config.transformer_layer_config.hidden_size,
            eps=config.transformer_layer_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.verifier_norm = Qwen3RMSNorm(
            config.transformer_layer_config.hidden_size,
            eps=config.transformer_layer_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.verifier_norm.weight.requires_grad = False
        self.rotary_emb = Qwen3RotaryEmbedding(config.transformer_layer_config)  # type: ignore[arg-type]

        self.fc = nn.Linear(
            len(self.target_layer_ids) * config.transformer_layer_config.hidden_size,
            config.transformer_layer_config.hidden_size,
            bias=False,
        )
        self.hidden_norm = Qwen3RMSNorm(
            config.transformer_layer_config.hidden_size,
            eps=config.transformer_layer_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.block_size = config.block_size
        self.latent_num_codes = int(getattr(config, "latent_num_codes", 0) or 0)
        if self.latent_num_codes > 0:
            hidden_size = config.transformer_layer_config.hidden_size
            self.latent_codebook = nn.Parameter(
                torch.empty(self.latent_num_codes, hidden_size)
            )
            self.latent_gate = nn.Parameter(
                torch.tensor([float(getattr(config, "latent_scale_init", 0.01))])
            )
            self.latent_prior_head = nn.Linear(2 * hidden_size, self.latent_num_codes)
            self.latent_posterior_head = nn.Sequential(
                nn.Linear(3 * hidden_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, self.latent_num_codes),
            )
        self.post_init()
        if self.latent_num_codes > 0:
            init_std = getattr(config.transformer_layer_config, "initializer_range", 0.02)
            nn.init.normal_(self.latent_codebook, mean=0.0, std=init_std)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DFlashDraftModel":
        """Create DFlash model from training arguments.

        Args:
            verifier_config: Verifier model configuration. This should be a config
                with num_hidden_layers set to the number of DRAFT layers (created
                by create_transformer_layer_config in train.py).
            t2d: Target-to-draft vocabulary mapping tensor (optional, creates
                identity mapping if None)
            d2t: Draft-to-target vocabulary mapping tensor (optional, creates
                identity mapping if None)
            **kwargs: Training arguments with DFlash-specific params
                - draft_vocab_size: Size of draft vocabulary
                - block_size: Block size for draft predictions (default: 8)
                - max_anchors: Max anchor positions during training (default: 256)
                - verifier_name_or_path: Path to verifier model

        Returns:
            Initialized DFlashDraftModel

        Note:
            The number of draft layers is encoded in verifier_config.num_hidden_layers,
            following the same pattern as EAGLE3.
        """
        from speculators.config import (  # noqa: PLC0415
            SpeculatorsConfig,
            VerifierConfig,
        )
        from speculators.proposals.greedy import (  # noqa: PLC0415
            GreedyTokenProposalConfig,
        )

        target_layer_ids = resolve_target_layer_ids(
            kwargs.get("target_layer_ids"),
            kwargs["verifier_name_or_path"],
        )

        config = DFlashSpeculatorConfig(
            transformer_layer_config=verifier_config,
            draft_vocab_size=kwargs["draft_vocab_size"],
            block_size=kwargs.get("block_size", 8),
            max_anchors=kwargs.get("max_anchors", 3072),
            aux_hidden_state_layer_ids=target_layer_ids,
            mask_token_id=kwargs.get("mask_token_id"),
            loss_type=kwargs.get("loss_type", "ce"),
            position_weight_gamma=kwargs.get("position_weight_gamma", 4.0),
            fkl_aux_weight=kwargs.get("fkl_aux_weight", 0.0),
            fkl_aux_temperature=kwargs.get("fkl_aux_temperature", 1.0),
            fkl_aux_top_k=kwargs.get("fkl_aux_top_k", 0),
            fkl_aux_top_p=kwargs.get("fkl_aux_top_p", 1.0),
            fkl_aux_match_draft_temperature=kwargs.get(
                "fkl_aux_match_draft_temperature",
                False,
            ),
            start_weight_type=kwargs.get("start_weight_type", "none"),
            start_weight_alpha=kwargs.get("start_weight_alpha", 0.5),
            start_weight_clip_min=kwargs.get("start_weight_clip_min", 0.75),
            start_weight_clip_max=kwargs.get("start_weight_clip_max", 1.25),
            latent_num_codes=kwargs.get("latent_num_codes", 0),
            latent_temperature=kwargs.get("latent_temperature", 1.0),
            latent_prior_weight=kwargs.get("latent_prior_weight", 0.0),
            latent_balance_weight=kwargs.get("latent_balance_weight", 0.0),
            latent_scale_init=kwargs.get("latent_scale_init", 0.01),
            latent_st=kwargs.get("latent_st", False),
            dflash_config={
                "mask_token_id": kwargs.get("mask_token_id"),
                "target_layer_ids": target_layer_ids,
                "latent_num_codes": kwargs.get("latent_num_codes", 0),
                "latent_temperature": kwargs.get("latent_temperature", 1.0),
                "latent_scale_init": kwargs.get("latent_scale_init", 0.01),
            },
            speculators_config=SpeculatorsConfig(
                algorithm="dflash",
                proposal_methods=[
                    GreedyTokenProposalConfig(
                        # DFlash first position is anchor position, not used during gen
                        speculative_tokens=kwargs.get("block_size", 8) - 1,
                    )
                ],
                default_proposal_method="greedy",
                verifier=VerifierConfig.from_config(
                    verifier_config, name_or_path=kwargs["verifier_name_or_path"]
                ),
            ),
        )

        # Create identity mappings if t2d/d2t not provided (no vocab reduction)
        if t2d is None or d2t is None:
            vocab_size = kwargs["draft_vocab_size"]
            # t2d: all tokens in target vocab are in draft vocab
            t2d = torch.ones(vocab_size, dtype=torch.bool)
            # d2t: identity mapping (zero offset for all tokens)
            d2t = torch.zeros(vocab_size, dtype=torch.long)

        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:  # noqa: ARG004
        """Get training and validation kwargs for DFlash.

        Args:
            **kwargs: Training arguments

        Returns:
            Tuple of (train_call_kwargs, val_call_kwargs)
        """
        train_kwargs: dict[str, Any] = {}
        val_kwargs: dict[str, Any] = {}
        return train_kwargs, val_kwargs

    def load_verifier_weights(self):
        """Load frozen verifier weights needed for hard and soft losses."""
        super().load_verifier_weights()

        speculators_config = getattr(
            getattr(self, "config", None), "speculators_config", None
        )
        if speculators_config is None:
            return
        verifier_config = speculators_config.verifier
        if verifier_config.name_or_path is None:
            return

        verifier_weights = load_model_layers(
            ["model.norm.weight"],
            verifier_config.name_or_path,
        )

        if "model.norm.weight" not in verifier_weights:
            warnings.warn(
                f"Could not find final norm weights in {verifier_config.name_or_path}. "
                "Using default initialization (weight=1.0).",
                UserWarning,
                stacklevel=2,
            )
            return

        self.verifier_norm.load_state_dict(
            {"weight": verifier_weights["model.norm.weight"]}
        )

    @property
    def latent_enabled(self) -> bool:
        return self.latent_num_codes > 0

    def _latent_previous_context(
        self,
        fc_output: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Match serving-time context: target hidden before the clean anchor."""
        prev_positions = (anchor_positions - 1).clamp_min(0)
        prev_context = fc_output[:, prev_positions]
        has_prev = (anchor_positions > 0).view(1, -1, 1).to(prev_context.dtype)
        return prev_context * has_prev

    def _apply_training_latent(
        self,
        noise_embedding: torch.Tensor,
        fc_output: torch.Tensor,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        anchor_positions: torch.Tensor,
        anchor_valid: torch.Tensor,
        aligned_loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if not self.latent_enabled:
            return noise_embedding, noise_embedding.new_zeros(()), {}

        B, T = aligned_loss_mask.shape  # noqa: N806
        num_anchors = T // self.block_size
        hidden_size = noise_embedding.shape[-1]
        block_mask = aligned_loss_mask.view(B, num_anchors, self.block_size)
        valid_anchor_mask = (
            block_mask.any(dim=-1) & anchor_valid.view(1, num_anchors)
        ).to(noise_embedding.dtype)

        prev_context = self._latent_previous_context(fc_output, anchor_positions)
        anchor_embeds = self.embed_tokens(input_ids[:, anchor_positions])

        target_embeds = self.embed_tokens(targets).view(
            B, num_anchors, self.block_size, hidden_size
        )
        future_mask = block_mask.to(target_embeds.dtype).unsqueeze(-1)
        pooled_future = (target_embeds * future_mask).sum(dim=2)
        pooled_future = pooled_future / (future_mask.sum(dim=2).clamp_min(1.0))

        prior_features = torch.cat([prev_context, anchor_embeds], dim=-1)
        posterior_features = torch.cat(
            [prev_context, anchor_embeds, pooled_future],
            dim=-1,
        )
        prior_logits = self.latent_prior_head(prior_features)
        posterior_logits = self.latent_posterior_head(posterior_features)

        temperature = float(getattr(self.config, "latent_temperature", 1.0))
        posterior_probs = torch.nn.functional.softmax(
            posterior_logits.float() / temperature,
            dim=-1,
        ).to(noise_embedding.dtype)

        if getattr(self.config, "latent_st", False):
            hard_codes = torch.argmax(posterior_probs, dim=-1)
            hard_probs = torch.nn.functional.one_hot(
                hard_codes,
                num_classes=self.latent_num_codes,
            ).to(posterior_probs.dtype)
            posterior_weights = (hard_probs - posterior_probs).detach() + posterior_probs
        else:
            posterior_weights = posterior_probs

        latent = torch.matmul(
            posterior_weights,
            self.latent_codebook.to(posterior_weights.dtype),
        )
        latent = latent.repeat_interleave(self.block_size, dim=1)
        # Position 0 is the clean anchor token. Keep it unmodified so the
        # latent code only conditions speculative/masked positions.
        in_block_mask = (
            torch.arange(self.block_size, device=noise_embedding.device) != 0
        ).to(noise_embedding.dtype)
        token_mask = in_block_mask.view(1, 1, self.block_size, 1) * anchor_valid.view(
            1, num_anchors, 1, 1
        ).to(noise_embedding.dtype)
        latent_scale = self.latent_gate.to(noise_embedding.dtype)
        noise_embedding = noise_embedding + (
            latent_scale * latent * token_mask.view(B, T, 1)
        )

        anchor_denominator = valid_anchor_mask.sum() + 1e-5
        prior_log_probs = torch.nn.functional.log_softmax(prior_logits.float(), dim=-1)
        prior_loss_per_anchor = -(
            posterior_probs.detach().float() * prior_log_probs
        ).sum(dim=-1)
        prior_loss = (
            prior_loss_per_anchor * valid_anchor_mask.float()
        ).sum() / anchor_denominator

        mean_posterior = (
            posterior_probs.float() * valid_anchor_mask.unsqueeze(-1).float()
        ).sum(dim=(0, 1)) / anchor_denominator
        code_log_probs = torch.log(mean_posterior.clamp_min(1e-8))
        balance_loss = (
            mean_posterior * (code_log_probs + torch.log(mean_posterior.new_tensor(self.latent_num_codes)))
        ).sum()

        latent_loss = (
            float(getattr(self.config, "latent_prior_weight", 0.0)) * prior_loss
            + float(getattr(self.config, "latent_balance_weight", 0.0)) * balance_loss
        ).to(noise_embedding.dtype)

        posterior_entropy = -(
            posterior_probs.float()
            * torch.log(posterior_probs.float().clamp_min(1e-8))
        ).sum(dim=-1)
        batch_entropy = -(mean_posterior * code_log_probs).sum()
        prior_codes = torch.argmax(prior_logits, dim=-1)
        posterior_codes = torch.argmax(posterior_logits, dim=-1)
        agreement = (
            (prior_codes == posterior_codes).to(valid_anchor_mask.dtype)
            * valid_anchor_mask
        ).sum() / anchor_denominator
        active_codes = (mean_posterior > (0.1 / self.latent_num_codes)).to(
            noise_embedding.dtype
        ).sum()

        metrics = {
            "latent_prior_loss": prior_loss.detach(),
            "latent_balance_loss": balance_loss.detach(),
            "latent_batch_entropy": batch_entropy.detach(),
            "latent_sample_entropy": (
                (posterior_entropy * valid_anchor_mask.float()).sum()
                / anchor_denominator
            ).detach(),
            "latent_prior_posterior_agree": agreement.detach(),
            "latent_active_codes": active_codes.detach(),
            "latent_scale": self.latent_gate.detach().to(torch.float32),
        }
        return noise_embedding, latent_loss, metrics

    @property
    def mask_token_id(self) -> int:
        if self.config.mask_token_id is None:
            raise ValueError(
                "mask_token_id is not set on the config. "
                "Pass --mask-token-id during training or ensure the config "
                "was saved with mask_token_id set."
            )
        return self.config.mask_token_id

    def _previous_anchor_valid(
        self,
        anchor_positions: torch.Tensor,
        anchor_valid: torch.Tensor,
        lengths: torch.Tensor,
        total_seq_len: int,
    ) -> torch.Tensor:
        """Return whether anchor t has a same-document helper anchor t-1."""
        device = anchor_positions.device
        document_ids = torch.repeat_interleave(
            torch.arange(lengths.shape[0], device=device, dtype=torch.long),
            lengths,
        )
        if document_ids.numel() < total_seq_len:
            document_ids = torch.cat(
                [
                    document_ids,
                    -1
                    * torch.ones(
                        total_seq_len - document_ids.numel(),
                        device=device,
                        dtype=torch.long,
                    ),
                ]
            ).contiguous()

        prev_positions = (anchor_positions - 1).clamp_min(0)
        anchor_docs = document_ids[anchor_positions]
        prev_docs = document_ids[prev_positions]
        return anchor_valid & (anchor_positions > 0) & (anchor_docs == prev_docs)

    @torch.compile
    def forward(
        self,
        hidden_states: torch.Tensor,  # shape: [1,total_seq_len,num_hidden*hidden_size]
        input_ids: torch.Tensor,  # shape: [1, total_seq_len]
        loss_mask: torch.Tensor,  # shape: [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # shape: [1, total_seq_len, hidden_size]
        lengths: torch.Tensor | None = None,  # shape: [batch_size]
        position_ids: torch.Tensor | None = None,  # shape: [1, total_seq_len]
        **kwargs,
    ):
        device = hidden_states.device
        total_seq_len = hidden_states.shape[1]
        num_anchors = self.config.max_anchors
        fkl_aux_temperature = kwargs.pop(
            "fkl_aux_temperature",
            self.config.fkl_aux_temperature,
        )

        if lengths is None:
            lengths = torch.tensor([total_seq_len], dtype=torch.long, device=device)
        if position_ids is None:
            position_ids = 1 + torch.arange(
                total_seq_len, dtype=torch.long, device=device
            ).unsqueeze(0)

        use_dp_start_weight = self.config.start_weight_type in DP_START_WEIGHT_TYPES
        if use_dp_start_weight:
            (
                anchor_positions,
                anchor_valid,
                dp_raw_anchor_positions,
                dp_total_valid_starts,
            ) = select_all_anchors(loss_mask, num_anchors, self.block_size)
            prev_loss_mask = loss_mask.bool().squeeze(0)
            prev_positions = (dp_raw_anchor_positions - 1).clamp(
                min=0,
                max=total_seq_len - 1,
            )
            prev_is_loss = prev_loss_mask[prev_positions] & (dp_raw_anchor_positions > 0)
            dp_initial_start_valid = anchor_valid & ~prev_is_loss
        else:
            anchor_positions, anchor_valid = select_anchors(
                loss_mask, num_anchors, self.block_size
            )
            dp_raw_anchor_positions = None
            dp_initial_start_valid = None
            dp_total_valid_starts = None
        # shape: [num_anchors], [num_anchors]
        main_anchor_positions = anchor_positions
        main_anchor_valid = anchor_valid
        use_helper_prev_token_start_weight = (
            self.config.start_weight_type in HELPER_PREV_TOKEN_START_WEIGHT_TYPES
        )
        use_reuse_prev_token_start_weight = (
            self.config.start_weight_type in REUSE_PREV_TOKEN_START_WEIGHT_TYPES
        )
        prev_token_valid = None
        if use_helper_prev_token_start_weight:
            prev_token_valid_1d = self._previous_anchor_valid(
                main_anchor_positions,
                main_anchor_valid,
                lengths.to(device),
                total_seq_len,
            )
            helper_anchor_positions = (main_anchor_positions - 1).clamp_min(0)
            helper_anchor_positions = torch.where(
                prev_token_valid_1d,
                helper_anchor_positions,
                torch.zeros_like(helper_anchor_positions),
            )
            anchor_positions = torch.cat(
                [main_anchor_positions, helper_anchor_positions],
                dim=0,
            )
            anchor_valid = torch.cat(
                [main_anchor_valid, prev_token_valid_1d],
                dim=0,
            )
            prev_token_valid = prev_token_valid_1d.unsqueeze(0)
        num_forward_anchors = anchor_positions.numel()

        mask_mod, q_len, kv_len = create_anchor_block_mask_mod(
            lengths=lengths.to(device),
            total_seq_len=total_seq_len,
            anchor_positions=anchor_positions,
            block_size=self.block_size,
        )

        attention_mask = create_block_mask(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=q_len,
            KV_LEN=kv_len,
            device=device,
        )

        mask_tokens_size = num_forward_anchors * self.block_size

        mask_token_ids = torch.full(
            (1, mask_tokens_size),
            self.mask_token_id,
            dtype=torch.long,
            device=device,
        )  # shape: [1, num_forward_anchors*block_size]
        mask_token_ids[:, :: self.block_size] = input_ids[:, anchor_positions]
        noise_embedding = self.embed_tokens(mask_token_ids)
        # shape: [1, num_forward_anchors*block_size, hidden_size] # noqa: ERA001

        fc_output = self.fc(hidden_states)
        fc_output = self.hidden_norm(fc_output)
        # shape: [1, total_seq_len, hidden_size] # noqa: ERA001

        mask_position_ids = get_base_indices_for_anchored_blocks(
            position_ids[:, anchor_positions], self.block_size, input_ids.numel()
        )
        position_ids = torch.cat([position_ids, mask_position_ids.unsqueeze(0)], dim=1)
        # shape: [1, total_seq_len + num_anchors*block_size] # noqa: ERA001

        # the hidden_states shape doesn't match position_ids but doesn't need
        # to, as hidden_states is only used to set dtype and device in rotary_emb
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        anchored_block_indices = get_base_indices_for_anchored_blocks(
            anchor_positions, self.block_size, input_ids.numel()
        )  # shape: [num_anchors*block_size]

        targets = input_ids.clone()[:, anchored_block_indices]
        # shape: [1, num_anchors*block_size] # noqa: ERA001

        aligned_loss_mask = loss_mask.clone()[:, anchored_block_indices]
        # shape: [1, num_anchors*block_size] # noqa: ERA001

        # zero out any padded anchor blocks
        aligned_loss_mask = aligned_loss_mask * (
            anchor_valid.repeat_interleave(self.block_size)
            .unsqueeze(0)
            .to(aligned_loss_mask.dtype)
        )  # shape: [1, num_anchors*block_size]

        aligned_loss_mask[:, :: self.block_size] = 0
        noise_embedding, latent_loss, latent_metrics = self._apply_training_latent(
            noise_embedding=noise_embedding,
            fc_output=fc_output,
            input_ids=input_ids,
            targets=targets,
            anchor_positions=anchor_positions,
            anchor_valid=anchor_valid,
            aligned_loss_mask=aligned_loss_mask,
        )

        for layer in self.layers:
            noise_embedding = layer(
                hidden_states=noise_embedding,
                target_hidden=fc_output,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        logits = self.lm_head(self.norm(noise_embedding))
        # shape: [1, num_anchors*block_size, vocab_size] # noqa: ERA001

        prev_token_logits = None
        main_token_count = num_anchors * self.block_size
        if use_helper_prev_token_start_weight:
            prev_token_logits = logits[
                :,
                main_token_count + 1 :: self.block_size,
                :,
            ]
            logits = logits[:, :main_token_count, :]
        elif use_reuse_prev_token_start_weight:
            prev_token_valid_1d = self._previous_anchor_valid(
                main_anchor_positions,
                main_anchor_valid,
                lengths.to(device),
                total_seq_len,
            )
            sorted_positions, sorted_indices = torch.sort(main_anchor_positions)
            query_positions = (main_anchor_positions - 1).clamp_min(0)
            source_locs = torch.searchsorted(sorted_positions, query_positions)
            source_locs = source_locs.clamp_max(main_anchor_positions.numel() - 1)
            source_anchor_indices = sorted_indices[source_locs]
            source_anchor_valid = main_anchor_valid[source_anchor_indices]
            source_matches = sorted_positions[source_locs] == query_positions
            prev_token_valid_1d = (
                prev_token_valid_1d & source_matches & source_anchor_valid
            )
            source_anchor_indices = torch.where(
                prev_token_valid_1d,
                source_anchor_indices,
                torch.zeros_like(source_anchor_indices),
            )
            prev_token_logits = logits[
                :,
                source_anchor_indices * self.block_size + 1,
                :,
            ]
            prev_token_valid = prev_token_valid_1d.unsqueeze(0)

        loss_anchored_block_indices = get_base_indices_for_anchored_blocks(
            main_anchor_positions, self.block_size, input_ids.numel()
        )
        targets = input_ids.clone()[:, loss_anchored_block_indices]
        # shape: [1, num_anchors*block_size] # noqa: ERA001

        aligned_loss_mask = loss_mask.clone()[:, loss_anchored_block_indices]
        # shape: [1, num_anchors*block_size] # noqa: ERA001

        aligned_loss_mask = aligned_loss_mask * (
            main_anchor_valid.repeat_interleave(self.block_size)
            .unsqueeze(0)
            .to(aligned_loss_mask.dtype)
        )
        aligned_loss_mask[:, :: self.block_size] = 0

        target_logits = None
        start_target_logits = None
        needs_soft_loss = self.config.loss_type in (
            LOSS_TYPE_CE_PROCESSED_FORWARD_KL,
            LOSS_TYPE_CE_PROCESSED_OVERLAP,
            LOSS_TYPE_FORWARD_KL,
            LOSS_TYPE_PROCESSED_FORWARD_KL,
            LOSS_TYPE_TEACHER_GREEDY_CE,
            LOSS_TYPE_TOPK_FORWARD_KL,
            LOSS_TYPE_TVD,
        )
        needs_start_weight = self.config.start_weight_type in (
            START_WEIGHT_DRAFT_REJECT,
            START_WEIGHT_MIXED_DRAFT_REJECT,
            START_WEIGHT_MIXED_CLIPPED_DRAFT_REJECT,
        )
        if needs_soft_loss:
            # Causal LM logits at position j-1 supervise token j.
            teacher_indices = (loss_anchored_block_indices - 1).clamp_min(0)
            with torch.no_grad():
                target_logits = self.verifier_lm_head(
                    self.verifier_norm(verifier_last_hidden_states[:, teacher_indices])
                )
                # shape: [1, num_anchors*block_size, vocab_size] # noqa: ERA001
                if needs_start_weight:
                    start_target_logits = target_logits[:, 1 :: self.block_size, :]
                    # shape: [1, num_anchors, vocab_size] # noqa: ERA001
        elif needs_start_weight:
            # For start-only weighting, only the first predicted token in each
            # block is needed. Token s+1 is supervised by verifier hidden state s.
            with torch.no_grad():
                start_target_logits = self.verifier_lm_head(
                    self.verifier_norm(
                        verifier_last_hidden_states[:, main_anchor_positions]
                    )
                )
                # shape: [1, num_anchors, vocab_size] # noqa: ERA001

        # Convert targets from verifier vocab to draft vocab
        # t2d is a boolean mask [verifier_vocab_size] - True where
        # verifier token exists in draft
        # cumsum gives us the draft index for each verifier token
        draft_indices = torch.cumsum(self.t2d.long(), dim=0) - 1  # type: ignore[union-attr,operator]
        targets_draft = torch.where(
            self.t2d[targets],  # type: ignore[index]
            draft_indices[targets],  # type: ignore[index]
            torch.tensor(-100, dtype=torch.long, device=device),
        )
        anchor_target_ids = targets_draft[:, :: self.block_size]

        loss, metrics = compute_metrics(
            logits,
            targets_draft,
            aligned_loss_mask,
            self.block_size,
            target_logits=target_logits,
            start_target_logits=start_target_logits,
            prev_token_logits=prev_token_logits,
            anchor_target_ids=anchor_target_ids,
            prev_token_valid=prev_token_valid,
            anchor_positions=(
                dp_raw_anchor_positions if dp_raw_anchor_positions is not None else None
            ),
            anchor_valid=main_anchor_valid if use_dp_start_weight else None,
            initial_start_valid=dp_initial_start_valid if use_dp_start_weight else None,
            total_valid_starts=dp_total_valid_starts,
            loss_type=self.config.loss_type,
            position_weight_gamma=self.config.position_weight_gamma,
            fkl_aux_weight=self.config.fkl_aux_weight,
            fkl_aux_temperature=fkl_aux_temperature,
            fkl_aux_top_k=self.config.fkl_aux_top_k,
            fkl_aux_top_p=self.config.fkl_aux_top_p,
            fkl_aux_match_draft_temperature=(
                self.config.fkl_aux_match_draft_temperature
            ),
            start_weight_type=self.config.start_weight_type,
            start_weight_alpha=self.config.start_weight_alpha,
            start_weight_clip_min=self.config.start_weight_clip_min,
            start_weight_clip_max=self.config.start_weight_clip_max,
        )
        if self.latent_enabled:
            loss = loss + latent_loss
            metrics.update(latent_metrics)
            metrics["loss"] = loss.detach().clone()
        draft_tokens = torch.argmax(logits, dim=-1)

        return draft_tokens, loss, metrics
