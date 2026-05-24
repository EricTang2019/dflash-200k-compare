from typing import Any, Literal

from pydantic import Field, field_serializer, field_validator
from transformers import AutoConfig, PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
)

from speculators import SpeculatorModelConfig

__all__ = [
    "DFlashSpeculatorConfig",
]


@SpeculatorModelConfig.register("dflash")
class DFlashSpeculatorConfig(SpeculatorModelConfig):
    """
    Configuration for DFlash speculator with vocabulary mapping.

    DFlash features vocabulary mapping between draft (64K) and target (128K)
    vocabularies, enabling cross-tokenizer speculation.

    :param transformer_layer_config: Configuration for the transformer decoder layer
    :param draft_vocab_size: Size of draft model vocabulary for speculation
    """

    speculators_model_type: Literal["dflash"] = "dflash"
    architectures: list[str] = Field(
        default_factory=lambda: ["DFlashDraftModel"],
        description="Model architectures that can load these weights",
    )

    transformer_layer_config: PretrainedConfig = Field(
        default_factory=Qwen3Config,
        description="Configuration for the transformer decoder layer",
    )

    draft_vocab_size: int = Field(
        default=32000,
        description="Size of draft model vocabulary for speculation",
    )

    block_size: int = Field(
        default=8,
        description=(
            "Default size of the draft block predicted with a forward pass of the model"
        ),
    )

    max_anchors: int = Field(
        default=256,
        description=(
            "Maximum number of anchor positions to sample during training "
            "(controls memory usage and training efficiency)"
        ),
    )

    target_hidden_size: int | None = Field(
        default=None,
        description="Hidden size of the target model (if different from draft model)",
    )

    aux_hidden_state_layer_ids: list[int] | None = Field(
        default=None,
        description="Layer IDs of the DFlash auxiliary hidden state layers",
    )

    mask_token_id: int | None = Field(
        default=None,
        description="Token ID used for masking",
    )

    loss_type: Literal[
        "ce",
        "ce_processed_forward_kl",
        "ce_processed_overlap",
        "forward_kl",
        "processed_forward_kl",
        "teacher_greedy_ce",
        "topk_forward_kl",
        "tvd",
    ] = Field(
        default="ce",
        description=(
            "Training loss for DFlash: hard-label CE, soft forward KL, "
            "CE plus processed-teacher forward KL, CE plus processed "
            "teacher/draft overlap, processed-teacher forward KL, "
            "teacher-greedy CE, top-k forward KL, or TVD."
        ),
    )

    position_weight_gamma: float = Field(
        default=4.0,
        description=(
            "Gamma for in-block exponential position loss decay. Values <= 0 "
            "disable the decay and use equal weights for speculative positions."
        ),
    )

    fkl_aux_weight: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Optional auxiliary weight for forward_kl loss. When >0, adds a "
            "teacher-sharpened or teacher-top-k forward KL term; for "
            "ce_processed_forward_kl, controls the processed-teacher auxiliary."
        ),
    )

    fkl_aux_temperature: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Teacher temperature for forward-KL style losses. Values below 1 "
            "emphasize high-probability teacher tokens."
        ),
    )

    fkl_aux_top_k: int = Field(
        default=0,
        ge=0,
        description=(
            "If >0, the auxiliary forward_kl term is computed on the teacher "
            "top-k conditional distribution. If 0, it uses the full vocabulary."
        ),
    )

    fkl_aux_top_p: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description=(
            "Top-p threshold for processed_forward_kl teacher truncation. "
            "The default keeps all top-k mass."
        ),
    )

    fkl_aux_match_draft_temperature: bool = Field(
        default=False,
        description=(
            "If true, processed forward-KL losses compute auxiliary draft "
            "log-probs from draft logits divided by fkl_aux_temperature."
        ),
    )

    start_weight_type: Literal[
        "none",
        "draft_reject",
        "mixed_draft_reject",
        "mixed_clipped_draft_reject",
        "prev_token_reject",
        "mixed_prev_token_reject",
        "mixed_clipped_prev_token_reject",
        "prev_token_reject_reuse",
        "mixed_prev_token_reject_reuse",
        "mixed_clipped_prev_token_reject_reuse",
        "dp_start",
        "mixed_dp_start",
        "mixed_clipped_dp_start",
    ] = Field(
        default="none",
        description=(
            "Optional per-anchor start weighting. 'draft_reject' weights a block by "
            "1 - p_target(argmax draft) at the first predicted token. "
            "'mixed_draft_reject' mixes ordinary CE with mean-normalized "
            "draft_reject block weights. 'mixed_clipped_draft_reject' clips "
            "mean-normalized draft_reject block weights before mixing. "
            "'prev_token_reject' uses 1 - q_draft(y_t) from helper anchor t-1 "
            "as a start-visitation proxy, with mixed/clipped variants. The "
            "'*_reuse' variants reuse an already-sampled main anchor at t-1 "
            "when present, falling back to unit block weight otherwise. "
            "'dp_start' uses all generated-token anchors and exact-match dynamic "
            "programming to estimate block-start visitation probabilities."
        ),
    )

    start_weight_alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Mixing coefficient for mixed_draft_reject start weighting.",
    )

    start_weight_clip_min: float = Field(
        default=0.75,
        gt=0.0,
        description="Lower clamp for mixed_clipped_* normalized start weights.",
    )

    start_weight_clip_max: float = Field(
        default=1.25,
        gt=0.0,
        description="Upper clamp for mixed_clipped_* normalized start weights.",
    )

    latent_num_codes: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of discrete block-level latent codes. 0 disables latent DFlash "
            "and preserves the original model path."
        ),
    )

    latent_temperature: float = Field(
        default=1.0,
        gt=0.0,
        description="Posterior softmax temperature for latent-code training.",
    )

    latent_prior_weight: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight for matching the serving prior to the training posterior.",
    )

    latent_balance_weight: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight for batch-level code usage balancing.",
    )

    latent_scale_init: float = Field(
        default=0.01,
        ge=0.0,
        description=(
            "Initial residual scale for latent code injection. The scale is "
            "learned as a scalar gate so latent DFlash can start close to the "
            "standard DFlash path."
        ),
    )

    latent_st: bool = Field(
        default=False,
        description=(
            "Use straight-through hard posterior codes during training while keeping "
            "soft posterior gradients."
        ),
    )

    @field_serializer("transformer_layer_config")
    def serialize_transformer_config(self, value: PretrainedConfig) -> dict:
        """Serialize transformer config to dict."""
        return value.to_diff_dict()

    @field_validator("transformer_layer_config", mode="before")
    @classmethod
    def validate_transformer_config(cls, value: Any) -> PretrainedConfig:
        """Validate and convert transformer config."""
        if isinstance(value, dict):
            config_class: type[PretrainedConfig] = Qwen3Config
            if "model_type" in value:
                config_class = AutoConfig.for_model(
                    model_type=value["model_type"]
                ).__class__
            return config_class(**value)
        return value

    @property
    def target_vocab_size(self) -> int:
        """Get target vocabulary size from transformer config."""
        return self.transformer_layer_config.vocab_size
