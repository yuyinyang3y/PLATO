"""PaliGemma with Expert model for PI0 (from openpi, no JAX dependency)."""

import contextlib
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.auto import CONFIG_MAPPING

from plato.policies.pi05.gemma import modeling_gemma
from plato.policies.pi05.gemma.modeling_gemma import GemmaForCausalLM
from plato.policies.pi05.paligemma.modeling_paligemma import (
    PaliGemmaForConditionalGeneration,
)
from plato.policies.pi05.gemma_config import GemmaConfig
from plato.policies.pi05.gemma import configuration_gemma
from plato.policies.pi05.checkpointing import maybe_checkpoint
from plato.policies.pi05.profile_zones import zone, Z


@dataclass
class Fa2VarlenMeta:
    """Reusable packing indices for blockwise variable-length attention.

    Each block attends to itself and all valid tokens in earlier blocks.
    The same indices apply to every joint layer in a forward pass.
    """

    # Gather indices refer to the flattened [batch, sequence] dimensions.
    q_idx: list
    kv_idx: list
    cu_q: list
    cu_kv: list
    max_q: list
    max_kv: list
    # Scatter concatenated block outputs back to their original positions.
    out_idx: torch.Tensor


def build_fa2_varlen_meta(pad_masks, att_masks) -> Fa2VarlenMeta:
    """Build unpadded query and key indices from the block boundaries."""
    if att_masks.ndim != 2 or pad_masks.ndim != 2:
        raise ValueError((pad_masks.ndim, att_masks.ndim))
    if not torch.equal(att_masks[0].expand_as(att_masks), att_masks):
        raise ValueError(
            "fa2_varlen requires batch-uniform att_masks; "
            "set attn_implementation back to sdpa for this data layout"
        )
    bsize, seq_len = pad_masks.shape
    device = pad_masks.device

    blk = torch.cumsum(att_masks[0].to(torch.long), dim=0)  # [S]
    blk_flat = blk.repeat(bsize)  # [B*S]
    valid_flat = pad_masks.reshape(-1)
    arange = torch.arange(bsize * seq_len, device=device)

    q_idx, kv_idx, cu_q, cu_kv, max_q, max_kv = [], [], [], [], [], []
    for v in torch.unique_consecutive(blk).tolist():
        sel_q = valid_flat & (blk_flat == v)
        sel_kv = valid_flat & (blk_flat <= v)
        q_idx.append(arange[sel_q])
        kv_idx.append(arange[sel_kv])
        for sel, cu_list, max_list in (
            (sel_q, cu_q, max_q),
            (sel_kv, cu_kv, max_kv),
        ):
            lens = sel.view(bsize, seq_len).sum(dim=1)
            cu = torch.zeros(bsize + 1, dtype=torch.int32, device=device)
            cu[1:] = lens.cumsum(0)
            cu_list.append(cu)
            max_list.append(int(lens.max()))

    return Fa2VarlenMeta(
        q_idx=q_idx,
        kv_idx=kv_idx,
        cu_q=cu_q,
        cu_kv=cu_kv,
        max_q=max_q,
        max_kv=max_kv,
        out_idx=torch.cat(q_idx),
    )


def _fa2_varlen_attention(query_states, key_states, value_states, meta, scale):
    """Run one variable-length attention call per block and restore token order."""
    from flash_attn import flash_attn_varlen_func

    bsize, seq_len, num_heads, head_dim = query_states.shape
    qf = query_states.reshape(bsize * seq_len, num_heads, head_dim)
    kf = key_states.reshape(bsize * seq_len, key_states.shape[2], head_dim)
    vf = value_states.reshape(bsize * seq_len, value_states.shape[2], head_dim)

    outs = []
    for b in range(len(meta.q_idx)):
        outs.append(
            flash_attn_varlen_func(
                qf[meta.q_idx[b]],
                kf[meta.kv_idx[b]],
                vf[meta.kv_idx[b]],
                cu_seqlens_q=meta.cu_q[b],
                cu_seqlens_k=meta.cu_kv[b],
                max_seqlen_q=meta.max_q[b],
                max_seqlen_k=meta.max_kv[b],
                softmax_scale=scale,
                causal=False,
            )
        )
    out = torch.zeros(
        bsize * seq_len,
        num_heads,
        head_dim,
        dtype=query_states.dtype,
        device=query_states.device,
    )
    out = out.index_put((meta.out_idx,), torch.cat(outs, dim=0))
    return out.reshape(bsize, seq_len, num_heads * head_dim)


def _gated_residual(x, y, gate):
    """
    Applies gated residual connection with optional gate parameter.

    Args:
        x: Input tensor (residual)
        y: Output tensor to be added
        gate: Optional gate tensor to modulate the addition

    Returns:
        x + y if gate is None, otherwise x + y * gate
    """
    if x is None and y is None:
        return None
    if x is None or y is None:
        return x if x is not None else y
    if gate is None:
        return x + y
    return x + y * gate


class Pi0JointGemmaLayer(nn.Module):
    """Pair the VLM and action-expert layers for joint attention.

    FSDP2 and DMuon attach their hooks to this shared module.
    """

    _ROPE_BACKENDS = ("native", "flash_attn", "xcompute")

    def __init__(
        self,
        *,
        layer_idx: int,
        vlm_layer: nn.Module,
        expert_layer: nn.Module,
        attn_implementation: Optional[str],
        sdpa_force_flash_attn: bool,
        sdpa_enable_gqa: bool,
        rope_backend: str,
        linear_compute_dtype_fn,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.vlm_layer = vlm_layer
        self.expert_layer = expert_layer
        # Non-parameter callable — stash without ``register_module``.
        object.__setattr__(self, "_linear_compute_dtype_fn", linear_compute_dtype_fn)
        # Treat None and "sdpa" as equivalent — both go through SDPA path.
        self.attn_implementation = attn_implementation
        self.sdpa_force_flash_attn = sdpa_force_flash_attn
        self.sdpa_enable_gqa = sdpa_enable_gqa
        if rope_backend not in self._ROPE_BACKENDS:
            raise ValueError(
                f"rope_backend={rope_backend!r} not in {self._ROPE_BACKENDS}"
            )
        self.rope_backend = rope_backend

    def _linear_compute_dtype(self, module: nn.Module) -> torch.dtype:
        return self._linear_compute_dtype_fn(module)

    def forward(
        self,
        prefix_embeds,
        suffix_embeds,
        attention_mask,
        adarms_cond,
        cos,
        sin,
    ):
        with zone(Z.joint_layer(self.layer_idx)):
            return self._forward_inner(
                prefix_embeds,
                suffix_embeds,
                attention_mask,
                adarms_cond,
                cos,
                sin,
            )

    def _forward_inner(
        self,
        prefix_embeds,
        suffix_embeds,
        attention_mask,
        adarms_cond,
        cos,
        sin,
    ):
        if suffix_embeds is None:
            # AR-only PaliGemma pass.  Calling through this wrapper is
            # required under FSDP2 because the wrapper owns the per-layer
            # unshard/reshard hooks.
            out = self.vlm_layer(
                prefix_embeds,
                attention_mask=attention_mask,
                position_embeddings=(cos, sin),
                use_cache=False,
            )[0]
            return out, None

        inputs_embeds = [prefix_embeds, suffix_embeds]
        layers = [self.vlm_layer, self.expert_layer]
        # Include the layer index in each profiler label.
        li = f"{self.layer_idx:02d}"

        use_fa2_varlen = isinstance(attention_mask, Fa2VarlenMeta)

        # ── 1. Per-tower input_layernorm + qkv projections ─────────────────
        with zone(f"joint_layer.{li}.input_norm_qkv"):
            query_states = []
            key_states = []
            value_states = []
            gates = []
            for i, hidden_states in enumerate(inputs_embeds):
                layer = layers[i]
                hidden_states, gate = layer.input_layernorm(
                    hidden_states, cond=adarms_cond[i]
                )  # noqa: PLW2901

                if hasattr(layer.self_attn, "qkv_proj"):
                    proj_ref = layer.self_attn.qkv_proj
                else:
                    proj_ref = layer.self_attn.q_proj
                hidden_states = hidden_states.to(
                    dtype=self._linear_compute_dtype(proj_ref)
                )
                gates.append(gate)

                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                if hasattr(layer.self_attn, "qkv_proj"):
                    q, k, v = layer.self_attn.qkv_proj(hidden_states).split(
                        layer.self_attn._qkv_split, dim=-1
                    )
                else:
                    q = layer.self_attn.q_proj(hidden_states)
                    k = layer.self_attn.k_proj(hidden_states)
                    v = layer.self_attn.v_proj(hidden_states)
                # Keep Q and K in BSHD order for RoPE. V uses the backend layout.
                query_states.append(q.view(hidden_shape))
                key_states.append(k.view(hidden_shape))
                if use_fa2_varlen:
                    value_states.append(v.view(hidden_shape))
                else:
                    value_states.append(v.view(hidden_shape).transpose(1, 2))

            # Join the prefix and suffix along the sequence axis.
            query_states = torch.cat(query_states, dim=1)
            key_states = torch.cat(key_states, dim=1)
            value_states = torch.cat(value_states, dim=1 if use_fa2_varlen else 2)

        # ── 2. Rotary ─────────────────────────────────────────────────────
        # All layers share the same rotary embeddings.
        with zone(f"joint_layer.{li}.rope"):
            if self.rope_backend == "xcompute":
                from xcompute import rope as xrope

                query_states, key_states = xrope(
                    query_states,
                    key_states,
                    cos.float().contiguous(),
                    sin.float().contiguous(),
                    interleave=False,
                )
            elif self.rope_backend == "flash_attn":
                from flash_attn.layers.rotary import apply_rotary_emb

                query_states = apply_rotary_emb(
                    query_states, cos, sin, interleaved=False, inplace=False
                )
                key_states = apply_rotary_emb(
                    key_states, cos, sin, interleaved=False, inplace=False
                )
            else:
                # native path: q/k [B,S,H,D], cos/sin [B,S,D] → unsqueeze on H
                # dim (2) so cos/sin broadcast over [B,S,1,D] vs q[B,S,H,D].
                query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, unsqueeze_dim=2
                )

            # SDPA and eager attention use BHSD order.
            if not use_fa2_varlen:
                query_states = query_states.transpose(1, 2).contiguous()
                key_states = key_states.transpose(1, 2).contiguous()

        # ── 3. Attention (SDPA / eager + GQA / FA2 toggles) ───────────────
        with zone(f"joint_layer.{li}.attention"):
            attn_layer = self.vlm_layer.self_attn
            if use_fa2_varlen:
                att_output = _fa2_varlen_attention(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    attn_layer.scaling,
                )
            elif self.attn_implementation == "flash_mask":
                from plato.training.kernels import flash_attention

                att_output = flash_attention(
                    query_states, key_states, value_states, attention_mask
                )
            elif self.attn_implementation == "eager":
                # Reference attention implementation.
                att_output, _ = modeling_gemma.eager_attention_forward(
                    attn_layer,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    attn_layer.scaling,
                )
            else:
                # SDPA path (None and "sdpa" both come here).
                if self.sdpa_enable_gqa:
                    sdpa_k, sdpa_v = key_states, value_states
                    sdpa_extra_kwargs = {"enable_gqa": True}
                else:
                    sdpa_k = modeling_gemma.repeat_kv(
                        key_states, attn_layer.num_key_value_groups
                    )
                    sdpa_v = modeling_gemma.repeat_kv(
                        value_states, attn_layer.num_key_value_groups
                    )
                    sdpa_extra_kwargs = {}
                sdpa_ctx = (
                    sdpa_kernel([SDPBackend.FLASH_ATTENTION])
                    if self.sdpa_force_flash_attn
                    else contextlib.nullcontext()
                )
                with sdpa_ctx:
                    att_output = F.scaled_dot_product_attention(
                        query_states,
                        sdpa_k,
                        sdpa_v,
                        attn_mask=attention_mask,
                        dropout_p=0.0,
                        scale=attn_layer.scaling,
                        **sdpa_extra_kwargs,
                    )  # [b, num_heads, seq, head_dim]
                att_output = att_output.transpose(1, 2).contiguous()

            if not use_fa2_varlen:
                batch_size = query_states.shape[0]
                num_heads = query_states.shape[1]
                head_dim = attn_layer.head_dim
                att_output = att_output.reshape(batch_size, -1, num_heads * head_dim)

        # ── 4. Per-tower o_proj + residual + MLP ──────────────────────────
        with zone(f"joint_layer.{li}.o_proj_mlp"):
            outputs_embeds = []
            start_pos = 0
            for i, hidden_states in enumerate(inputs_embeds):
                layer = layers[i]
                end_pos = start_pos + hidden_states.shape[1]

                att_slice = att_output[:, start_pos:end_pos].to(
                    dtype=self._linear_compute_dtype(layer.self_attn.o_proj)
                )
                out_emb = layer.self_attn.o_proj(att_slice)

                out_emb = _gated_residual(hidden_states, out_emb, gates[i])
                after_first_residual = out_emb.clone()
                out_emb, gate = layer.post_attention_layernorm(
                    out_emb, cond=adarms_cond[i]
                )
                mlp_ref = (
                    layer.mlp.gate_up_proj
                    if hasattr(layer.mlp, "gate_up_proj")
                    else layer.mlp.up_proj
                )
                out_emb = out_emb.to(dtype=self._linear_compute_dtype(mlp_ref))

                out_emb = layer.mlp(out_emb)
                out_emb = _gated_residual(after_first_residual, out_emb, gate)
                outputs_embeds.append(out_emb)
                start_pos = end_pos

        return outputs_embeds


class PaliGemmaWithExpertModel(nn.Module):
    def __init__(
        self,
        vlm_config: GemmaConfig,
        action_expert_config: GemmaConfig,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
        attn_implementation: Optional[str] = None,
        use_fused_projections: bool = True,
        sdpa_force_flash_attn: bool = False,
        sdpa_enable_gqa: bool = False,
        rope_backend: str = "native",
        use_fused_rmsnorm: bool = False,
        use_xcompute_adarms: bool = False,
        use_fused_layernorm: bool = False,
        use_fused_geglu: bool = False,
    ):
        if use_adarms is None:
            use_adarms = [False, False]
        super().__init__()
        self.compute_dtype = (
            torch.bfloat16 if precision == "bfloat16" else torch.float32
        )
        self.attn_implementation = attn_implementation
        self.use_fused_projections = use_fused_projections
        # Op fusion toggles consumed inside Pi0JointGemmaLayer / RMSNorm.
        self.sdpa_force_flash_attn = sdpa_force_flash_attn
        self.sdpa_enable_gqa = sdpa_enable_gqa
        self.rope_backend = rope_backend
        self.use_fused_rmsnorm = use_fused_rmsnorm
        self.use_xcompute_adarms = use_xcompute_adarms
        self.use_fused_layernorm = use_fused_layernorm
        self.use_fused_geglu = use_fused_geglu
        # FSDP MixedPrecision compute dtype. Set by ``PI0Pytorch.convert_to_fsdp``
        # when wrapped; None means "use param.weight.dtype directly".
        self._linear_compute_dtype_override = None

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = (
            vlm_config.width if use_adarms[0] else None
        )
        vlm_config_hf.text_config.use_fused_projections = use_fused_projections
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"
        vlm_config_hf.vision_config.use_fused_projections = use_fused_projections

        action_expert_config_hf = configuration_gemma.GemmaConfig(
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )
        action_expert_config_hf.use_fused_projections = use_fused_projections

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None

        self.to_bfloat16_for_selected_params(precision)

        # Toggle A: propagate use_fused_rmsnorm to every GemmaRMSNorm instance.
        # The fused path inside GemmaRMSNorm.forward only kicks in when the
        # attr is set AND the layer's cond/dense=None (vanilla path); adaptive
        # RMSNorm (pi05 expert post_attention_layernorm) ignores the flag.
        if use_fused_rmsnorm:
            for module in self.modules():
                if isinstance(module, modeling_gemma.GemmaRMSNorm):
                    module.use_fused_rmsnorm = True

        # use_xcompute_adarms: propagate to every GemmaRMSNorm. The xcompute
        # branch inside GemmaRMSNorm.forward only kicks in on the adaptive
        # path (cond != None); vanilla layers ignore the flag.
        if use_xcompute_adarms:
            for module in self.modules():
                if isinstance(module, modeling_gemma.GemmaRMSNorm):
                    module.use_xcompute_adarms = True

        # use_fused_layernorm: propagate to every SigLIP module that owns a
        # LayerNorm forward (SiglipEncoderLayer for layer_norm1/2, SiglipVisionTransformer
        # for post_layernorm). Forward gates pick up the attr via getattr.
        if use_fused_layernorm:
            from plato.policies.pi05.siglip.modeling_siglip import (
                SiglipEncoderLayer,
                SiglipVisionTransformer,
            )

            for module in self.modules():
                if isinstance(module, (SiglipEncoderLayer, SiglipVisionTransformer)):
                    module.use_fused_layernorm = True

        # use_fused_geglu: propagate to every GemmaMLP. Forward gate inside
        # GemmaMLP.forward only kicks in when (a) self.use_fused_projections
        # is True (provides the packed gate_up the kernel expects) AND (b) the
        # attr is set. Split-projection MLPs ignore the flag.
        if use_fused_geglu:
            _geglu_count = 0
            for module in self.modules():
                if isinstance(module, modeling_gemma.GemmaMLP):
                    module.use_fused_geglu = True
                    _geglu_count += 1
            print(f"[fused_geglu] set on {_geglu_count} GemmaMLP modules")

        # Per-layer joint VLM+Expert execution boundaries. FSDP2 fully_shard
        # and DMuon dedicate_params attach hooks at this granularity.
        self._dmuon_joint_layer_boundaries = nn.ModuleList(
            Pi0JointGemmaLayer(
                layer_idx=layer_idx,
                vlm_layer=self.paligemma.language_model.layers[layer_idx],
                expert_layer=self.gemma_expert.model.layers[layer_idx],
                attn_implementation=attn_implementation,
                sdpa_force_flash_attn=sdpa_force_flash_attn,
                sdpa_enable_gqa=sdpa_enable_gqa,
                rope_backend=rope_backend,
                linear_compute_dtype_fn=self._linear_compute_dtype,
            )
            for layer_idx in range(vlm_config.depth)
        )

        # Attach per-layer timing hooks without changing the vision forward.
        self._instrument_siglip_encoder_zones()

    def _instrument_siglip_encoder_zones(self):
        """Attach per-layer record_function zones to the SigLIP encoder.

        On each SiglipEncoderLayer, pre-hook opens ``zone(siglip_layer.NN)``
        and post-hook closes it. Storing the context manager on the module
        instance is safe because forward calls are not re-entrant within one
        thread (PyTorch eager mode).
        """
        try:
            encoder = self.paligemma.model.vision_tower.vision_model.encoder
        except AttributeError:
            return  # vision-tower-less variant; nothing to instrument
        for layer_idx, layer in enumerate(encoder.layers):

            def _pre(module, _args, _idx=layer_idx):
                ctx = zone(Z.siglip_layer(_idx))
                ctx.__enter__()
                module._profile_zone_ctx = ctx

            def _post(module, _args, _output):
                ctx = getattr(module, "_profile_zone_ctx", None)
                if ctx is not None:
                    ctx.__exit__(None, None, None)
                    module._profile_zone_ctx = None

            layer.register_forward_pre_hook(_pre)
            layer.register_forward_hook(_post)

    def _linear_compute_dtype(self, module: nn.Module) -> torch.dtype:
        """Pick the compute dtype for a Linear layer.

        Under FSDP2 MixedPrecision the parameters are DTensors and
        ``weight.dtype`` may not match the actual compute dtype — the override
        is set by ``PI0Pytorch.convert_to_fsdp`` from ``mp_policy.param_dtype``.
        Outside FSDP2 (eager / FSDP1 / no wrap) we fall back to the raw
        ``weight.dtype``.
        """
        override = getattr(self, "_linear_compute_dtype_override", None)
        if override is not None:
            return override
        return module.weight.dtype

    def dmuon_joint_layer_boundary(self, layer_idx: int) -> nn.Module:
        return self._dmuon_joint_layer_boundaries[layer_idx]

    def dmuon_joint_layer_wrappers(self) -> nn.ModuleList:
        return self._dmuon_joint_layer_boundaries

    def to_bfloat16_for_selected_params(
        self, precision: Literal["bfloat16", "float32"] = "bfloat16"
    ):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor):
        # Ensure image is on the same device as the model
        if hasattr(self.paligemma.model, "vision_tower"):
            device = next(self.paligemma.model.vision_tower.parameters()).device
            image = image.to(device)
            # Keep image in its original dtype (bfloat16)
            # vision_tower layer_norm parameters are now also in bfloat16 to avoid dtype mismatch

        # Get image features
        img_features = self.paligemma.model.get_image_features(image)

        return img_features

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
    ):
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None:
            if use_cache:
                # Sampling keeps the native HF cache path. Training always
                # uses use_cache=False and the FSDP-safe wrappers below.
                prefix_result = self.paligemma.language_model.forward(
                    inputs_embeds=inputs_embeds[0],
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    adarms_cond=adarms_cond[0],
                )
                prefix_output = prefix_result.last_hidden_state
                prefix_past_key_values = prefix_result.past_key_values
            else:
                hidden = inputs_embeds[0]
                cos, sin = self.paligemma.language_model.rotary_emb(
                    hidden, position_ids
                )
                ar_checkpointing = bool(
                    self.training
                    and getattr(
                        self.paligemma.language_model,
                        "gradient_checkpointing",
                        False,
                    )
                )
                ar_ckpt_layers = getattr(self, "gradient_checkpoint_num_layers", None)
                if ar_ckpt_layers is None:
                    ar_ckpt_layers = len(self._dmuon_joint_layer_boundaries)
                for layer_idx, joint_layer in enumerate(
                    self._dmuon_joint_layer_boundaries
                ):
                    hidden, _ = maybe_checkpoint(
                        joint_layer,
                        hidden,
                        None,
                        attention_mask,
                        None,
                        cos,
                        sin,
                        enabled=ar_checkpointing and layer_idx < ar_ckpt_layers,
                    )
                prefix_output, _ = self.paligemma.language_model.norm(hidden)
                prefix_past_key_values = None
            suffix_output = None
        elif inputs_embeds[0] is None:
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.paligemma.language_model, self.gemma_expert.model]
            num_layers = self.paligemma.config.text_config.num_hidden_layers

            # Check if gradient checkpointing is enabled for any of the models
            use_gradient_checkpointing = (
                hasattr(self.gemma_expert.model, "gradient_checkpointing")
                and self.gemma_expert.model.gradient_checkpointing
                and self.training
            ) or (
                hasattr(self, "gradient_checkpointing")
                and self.gradient_checkpointing
                and self.training
            )

            # Checkpoint all layers when no limit is set.
            n_ckpt = getattr(self, "gradient_checkpoint_num_layers", None)
            if n_ckpt is None:
                n_ckpt = num_layers
            n_ckpt = max(0, min(int(n_ckpt), num_layers))

            # All joint layers share the same positions. Prepare the rotary
            # embeddings once in the layout required by the selected backend.
            with zone("rotary_emb_root"):
                rotary_emb = self.paligemma.model.language_model.rotary_emb
                cos, sin = rotary_emb(inputs_embeds[0], position_ids)
                if self.rope_backend == "xcompute":
                    half_dim = cos.shape[-1] // 2
                    cos = cos[:, :, :half_dim].contiguous().float()
                    sin = sin[:, :, :half_dim].contiguous().float()
                elif self.rope_backend == "flash_attn":
                    if cos.shape[0] > 1:
                        assert torch.equal(cos[0], cos[1]), (
                            "rope_backend=flash_attn requires uniform cos/sin "
                            "across the batch. Switch to native/xcompute if "
                            "batch has variable position_ids (pi05 does)."
                        )
                    half_dim = cos.shape[-1] // 2
                    cos = cos[0, :, :half_dim].contiguous()
                    sin = sin[0, :, :half_dim].contiguous()

            for layer_idx in range(num_layers):
                joint_layer = self.dmuon_joint_layer_boundary(layer_idx)
                outputs_embeds = maybe_checkpoint(
                    joint_layer,
                    inputs_embeds[0],
                    inputs_embeds[1],
                    attention_mask,
                    adarms_cond,
                    cos,
                    sin,
                    enabled=(use_gradient_checkpointing and layer_idx < n_ckpt),
                )
                inputs_embeds = outputs_embeds

            # final norm
            def compute_final_norms(inputs_embeds, adarms_cond):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            outputs_embeds = maybe_checkpoint(
                compute_final_norms,
                inputs_embeds,
                adarms_cond,
                enabled=(use_gradient_checkpointing and n_ckpt > 0),
            )

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values
