"""PI0 model configuration."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PI0Config:
    """Configuration for PI0 model."""

    # Model architecture
    dtype: str = "bfloat16"
    batch_size: int = 1
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    pi05: bool = False  # If True, use PI05 variant
    enable_fast_ar: bool = False
    fast_ar_max_token_len: int = 250
    scene_token_config: Optional[dict] = None
    scene_loss_weight: float = 0.0
    scene_init_seed: int = 10240
    scene_prompt_max_token_len: int = 200
    use_state_string_representation: bool = (
        False  # PI05: embed discretized state in text prompt
    )

    # Action and state dimensions
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48

    # Wallx specific configurations
    max_state_dim: int = 32
    max_action_dim: int = 32
    proj_width: int = 1024
    num_steps: int = 10  # Flow matching steps for inference

    # CUDA graph acceleration for denoise loop
    use_cuda_graph: bool = False

    # Attention implementation for the joint prefix+suffix forward in
    # Pi0JointGemmaLayer (training path).
    # None / "sdpa" -> F.scaled_dot_product_attention (default, faster, lower memory)
    # "eager" uses explicit softmax attention for numerical comparisons.
    # "fa2_varlen" packs unpadded prefix and suffix blocks separately.
    # Inference-time paligemma / gemma_expert HF forwards are still forced to
    # "sdpa" inside sample_actions — this flag only gates the training joint path.
    attn_implementation: Optional[str] = None

    # Fuse Q/K/V and gate/up when loading the corresponding checkpoint tensors.
    use_fused_projections: bool = True

    # Batched and per-camera GEMMs may have different BF16 rounding.
    use_batched_vision_encoder: bool = True

    # Optional kernels for attention, rotary embeddings and normalization.
    # FlashAttention RoPE requires identical positions across the batch.
    # Fused GeGLU requires packed gate and up projections.
    sdpa_force_flash_attn: bool = False
    sdpa_enable_gqa: bool = False
    rope_backend: str = "native"
    use_fused_rmsnorm: bool = False
    use_xcompute_adarms: bool = False
    use_fused_layernorm: bool = False
    use_fused_geglu: bool = False

    # Training-time RTC: simulate inference-time prefix conditioning during training.
    # When > 0, delays are sampled uniformly from [0, max_delay) per sample; prefix
    # positions get t=0 (GT) and are excluded from the loss. 0 disables (standard FM).
    # Should be <= action_horizon. Mirrors openpi Pi0Config.max_delay.
    max_delay: int = 0

    # Extended training-time RTC controls. Defaults preserve every existing
    # PI0/PI05 recipe. With rtc_delay_inclusive=True, max_delay is the largest
    # sampled prefix length rather than an exclusive upper bound.
    rtc_delay_inclusive: bool = False
    rtc_train_prob: float = 1.0
    use_per_token_tau: bool = False
    rtc_random_prefix_drop_prob: float = 0.0
    rtc_random_prefix_keep_last_k: int = 0
    rtc_rope_gap: int = 0

    # Average the loss over valid steps when a timestep mask is supplied.
    mask_padded_action_loss: bool = False

    # Keep inactive action dimensions noise-free in training and sampling.
    zero_padded_noise: bool = False

    # Include right-padded action dims in flow-matching loss reduction.
    # True includes every output dimension in the loss denominator.
    include_padded_action_in_loss: bool = False

    # Image configuration
    image_keys: tuple = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    image_resolution: tuple = (224, 224)

    # Wallx image feature names (will be mapped to openpi keys)
    wallx_image_keys: tuple = ("face_view", "left_wrist_view", "right_wrist_view")

    # DOF configuration (for wallx)
    dof_config: dict = field(default_factory=dict)
    agent_pos_config: dict = field(default_factory=dict)

    def __post_init__(self):
        """Post-initialization validation."""
        if self.max_token_len is None:
            self.max_token_len = 200 if self.pi05 else 48
        if self.enable_fast_ar and not self.pi05:
            raise ValueError("enable_fast_ar is only supported with pi05=true")
        if not 0.0 <= float(self.rtc_train_prob) <= 1.0:
            raise ValueError("rtc_train_prob must be in [0, 1]")
        if not 0.0 <= float(self.rtc_random_prefix_drop_prob) <= 1.0:
            raise ValueError("rtc_random_prefix_drop_prob must be in [0, 1]")
        if int(self.rtc_random_prefix_keep_last_k) < 0:
            raise ValueError("rtc_random_prefix_keep_last_k must be >= 0")
        if int(self.rtc_rope_gap) < 0:
            raise ValueError("rtc_rope_gap must be >= 0")
        if int(self.max_delay) < 0:
            raise ValueError("max_delay must be >= 0")
        max_prefix = int(self.max_delay)
        if not self.rtc_delay_inclusive:
            max_prefix = max(0, max_prefix - 1)
        if max_prefix > int(self.action_horizon):
            raise ValueError(
                "RTC maximum prefix length exceeds action_horizon: "
                f"max_prefix={max_prefix}, H={self.action_horizon}"
            )
