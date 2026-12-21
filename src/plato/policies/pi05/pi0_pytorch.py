"""PI0 PyTorch model implementation (from openpi, adapted for wall-x, no JAX dependency)."""

import logging
import math
from typing import Dict

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from plato.policies.pi05.dmuon_utils import (
    is_pi0_dmuon_target_param,
    is_pi0_dmuon_trainable_param,
    pi0_pure_dmuon_route_hint,
)
from plato.policies.pi05.gemma_config import get_config
from plato.policies.pi05.gemma_pytorch import (
    PaliGemmaWithExpertModel,
    build_fa2_varlen_meta,
)
from plato.policies.pi05.profile_zones import zone, Z
from plato.policies.pi05.preprocessing_pytorch import (
    preprocess_observation_pytorch,
)

logger = logging.getLogger(__name__)


def _attach_ddp_grad_allreduce(module: nn.Module, pg) -> int:
    """Average replicated parameter gradients across the supplied process group."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return 0
    world_size = dist.get_world_size(pg)
    if world_size <= 1:
        return 0

    count = 0
    for p in module.parameters():
        if not p.requires_grad:
            continue

        def _hook(
            param: torch.Tensor,
            _pg=pg,
            _ws: int = world_size,
        ) -> None:
            if param.grad is None:
                return
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=_pg)
            param.grad.div_(_ws)

        p.register_post_accumulate_grad_hook(_hook)
        count += 1
    return count


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor,
    dimension: int,
    min_period: float,
    max_period: float,
    device="cpu",
) -> Tensor:
    """Computes sine-cosine positional embedding vectors.

    Accepts [b] (scalar per batch) or [b, ah] (per-token, for training-time RTC).
    Output shape: [b, dimension] or [b, ah, dimension] respectively.
    """
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim not in (1, 2):
        raise ValueError(
            f"time tensor must be [b] or [b, ah], got shape {tuple(time.shape)}"
        )

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi  # [dimension // 2]

    flat_time = time.reshape(-1)  # [b] or [b * ah]
    sin_input = scaling_factor[None, :] * flat_time[:, None]
    emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)  # [N, dim]
    return emb.reshape(*time.shape, dimension)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Create 2D attention masks from padding and attention masks.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def make_scene_prefix_lm_masks(
    prefix_pad_masks: torch.Tensor,
    scene_token_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build PaliGemma prefix-LM + causal Scene masks.

    Prefix queries see only the bidirectional valid prefix. Each Scene query
    sees the prefix and Scene keys up to itself. The returned ``att_flags`` are
    also useful for the FA2 block representation and structural smoke tests.
    """
    if prefix_pad_masks.ndim != 2:
        raise ValueError("prefix_pad_masks must be [B,S]")
    if scene_token_count <= 0:
        raise ValueError("scene_token_count must be positive")
    batch = int(prefix_pad_masks.shape[0])
    device = prefix_pad_masks.device
    scene_pad = torch.ones(batch, scene_token_count, dtype=torch.bool, device=device)
    pad_masks = torch.cat([prefix_pad_masks.bool(), scene_pad], dim=1)
    prefix_flags = torch.zeros_like(prefix_pad_masks, dtype=torch.bool)
    scene_flags = torch.ones(batch, scene_token_count, dtype=torch.bool, device=device)
    att_flags = torch.cat([prefix_flags, scene_flags], dim=1)
    return make_att_2d_masks(pad_masks, att_flags), pad_masks, att_flags


class PI0Pytorch(nn.Module):
    """PI0 PyTorch model for vision-language-action flow matching."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pi05 = config.pi05

        paligemma_config = get_config(config.paligemma_variant)
        action_expert_config = get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
            attn_implementation=config.attn_implementation,
            use_fused_projections=config.use_fused_projections,
            sdpa_force_flash_attn=config.sdpa_force_flash_attn,
            sdpa_enable_gqa=config.sdpa_enable_gqa,
            rope_backend=config.rope_backend,
            use_fused_rmsnorm=config.use_fused_rmsnorm,
            use_xcompute_adarms=config.use_xcompute_adarms,
            use_fused_layernorm=config.use_fused_layernorm,
            use_fused_geglu=config.use_fused_geglu,
        )

        self.init_scene(config)
        # Action projection layers (fixed to 32 for compatibility)
        # Action projection layers - use max_action_dim from config
        self.action_in_proj = nn.Linear(
            config.max_action_dim, action_expert_config.width
        )
        self.action_out_proj = nn.Linear(
            action_expert_config.width, config.max_action_dim
        )

        if self.pi05:
            self.time_mlp_in = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
            self.time_mlp_out = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
        else:
            self.state_proj = nn.Linear(
                config.max_state_dim, action_expert_config.width
            )
            self.action_time_mlp_in = nn.Linear(
                2 * action_expert_config.width, action_expert_config.width
            )
            self.action_time_mlp_out = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )

        torch.set_float32_matmul_precision("high")
        # Note: torch.compile may cause issues, comment out if needed
        # self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False
        # FSDP2 MixedPrecision compute dtype. Set in ``convert_to_fsdp`` from
        # ``mp_policy.param_dtype``; ``_linear_compute_dtype`` reads this and
        # falls back to ``weight.dtype`` when None (eager / FSDP1 / no wrap).
        self._fsdp_compute_dtype = None
        self._rtc_debug_printed = False
        self._last_rtc_debug = None
        # DMuon execution boundaries for the suffix adapter projections and the
        # final action_out_proj. ``nn.Identity`` modules so DMuon can hook
        # ``_pre_forward`` / ``_post_forward`` at the start/end of those code
        # paths without needing a real Module wrapper. These are no-ops unless
        # ``use_dmuon=True`` in convert_to_fsdp.
        self._dmuon_suffix_adapter_boundary = nn.Identity()
        self._dmuon_action_out_boundary = nn.Identity()

    # ---- FSDP / DDP support ----

    def init_scene(self, config):
        # PLATO runs before the sharded model. Only the trainable heads live here.
        self.scene_embedding = self.scene_lm_head = self.scene_projector = None
        self.scene_code_offset = 2
        scene_cfg = config.scene_token_config or {}
        self.context_mode = scene_cfg.get("context")
        if self.context_mode not in (None, "continuous") or scene_cfg.get(
            "current_context_tokens"
        ):
            raise ValueError(
                "Use context: continuous for pre-VQ features or null to omit context"
            )
        hidden = int(get_config(config.paligemma_variant).width)
        scene_vocab = 16384 + self.scene_code_offset
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.scene_init_seed)
            if config.scene_loss_weight:
                self.scene_embedding = nn.Embedding(scene_vocab, hidden)
                self.scene_lm_head = nn.Linear(hidden, scene_vocab, bias=False)
            if self.context_mode == "continuous":
                from ...integration.context import ContinuousContext

                # Match initialization for the two continuous ablations.
                torch.random.default_generator.manual_seed(config.scene_init_seed)
                self.scene_projector = ContinuousContext(hidden)
            generator = torch.Generator(device="cpu").manual_seed(
                config.scene_init_seed
            )
            for module in (self.scene_embedding, self.scene_lm_head):
                if module is not None:
                    nn.init.normal_(
                        module.weight, std=hidden**-0.5, generator=generator
                    )
                    module.to(dtype=getattr(torch, config.dtype))

    def _linear_compute_dtype(self, module: nn.Module) -> torch.dtype:
        """Pick the compute dtype for a Linear projection.

        Under FSDP2 MixedPrecision the parameters are DTensors whose dtype may
        not match the actual compute dtype — ``convert_to_fsdp`` records the
        ``mp_policy.param_dtype`` here. Without FSDP2 wrap we fall back to
        ``weight.dtype`` which is the same as the parameter storage dtype.
        """
        if self._fsdp_compute_dtype is not None:
            return self._fsdp_compute_dtype
        return module.weight.dtype

    @staticmethod
    def _layer_index_from_name(name: str) -> int | None:
        """Extract numeric ``layers.<N>.`` index from a param name."""
        parts = name.split(".")
        for idx, part in enumerate(parts):
            if part == "layers" and idx + 1 < len(parts):
                try:
                    return int(parts[idx + 1])
                except ValueError:
                    return None
        return None

    def _pi0_dmuon_hook_boundary(
        self, name: str, _param: nn.Parameter
    ) -> nn.Module | None:
        """Map a param name to the nn.Module DMuon should attach hooks to.

        Replaces the old ``hook_boundary_predicate=isinstance(m, nn.Linear)``
        approach. With FSDP2 per-joint-layer wrap, DMuon needs each param to
        map to one specific execution boundary (vision_tower / joint_layer
        i / suffix_adapter / action_out_proj) so its dedicated unshard / reshard
        hooks fire at the right point in forward.
        """
        if ".vision_tower." in name:
            return self.paligemma_with_expert.paligemma.vision_tower
        if ".multi_modal_projector." in name:
            return self.paligemma_with_expert.paligemma.multi_modal_projector
        if (
            ".paligemma.language_model.layers." in name
            or ".paligemma.model.language_model.layers." in name
            or ".gemma_expert.model.layers." in name
        ):
            layer_idx = self._layer_index_from_name(name)
            if layer_idx is None:
                return None
            return self.paligemma_with_expert.dmuon_joint_layer_boundary(layer_idx)
        if name.startswith(
            (
                "state_proj.",
                "action_in_proj.",
                "time_mlp_in.",
                "time_mlp_out.",
                "action_time_mlp_in.",
                "action_time_mlp_out.",
            )
        ):
            return self._dmuon_suffix_adapter_boundary
        if name.startswith("action_out_proj."):
            return self._dmuon_action_out_boundary
        return None

    def _pi0_dmuon_assignment_group_key(
        self, name: str, _param: nn.Parameter
    ) -> str | None:
        """Group params for DMuon so each boundary gets one assignment unit."""
        if ".vision_tower." in name:
            layer_idx = self._layer_index_from_name(name)
            if layer_idx is not None:
                return f"pi0.vision_tower.layer.{layer_idx}"
            return "pi0.vision_tower"
        if ".multi_modal_projector." in name:
            return "pi0.multi_modal_projector"
        if (
            ".paligemma.language_model.layers." in name
            or ".paligemma.model.language_model.layers." in name
            or ".gemma_expert.model.layers." in name
        ):
            layer_idx = self._layer_index_from_name(name)
            return f"pi0.joint_layer.{layer_idx}" if layer_idx is not None else None
        if name.startswith(
            (
                "state_proj.",
                "action_in_proj.",
                "time_mlp_in.",
                "time_mlp_out.",
                "action_time_mlp_in.",
                "action_time_mlp_out.",
            )
        ):
            return "pi0.suffix_adapter"
        if name.startswith("action_out_proj."):
            return "pi0.action_out"
        return None

    def _order_pi0_dmuon_states(self) -> None:
        """Reorder DMuon comm states in forward execution order.

        Without explicit ordering, DMuon's all_states list is in param
        discovery order which does not match forward — the unshard / reshard
        comm pipeline then mismatches with compute, increasing memory peak.
        """
        comm_ctx = getattr(self, "_dedicated_comm_ctx", None)
        if comm_ctx is None:
            return

        boundaries = [
            self.paligemma_with_expert.paligemma.vision_tower,
            self.paligemma_with_expert.paligemma.multi_modal_projector,
            self._dmuon_suffix_adapter_boundary,
            *self.paligemma_with_expert.dmuon_joint_layer_wrappers(),
            self._dmuon_action_out_boundary,
        ]
        ordered = []
        seen = set()
        for boundary in boundaries:
            state = getattr(boundary, "_dedicated_state", None)
            if state is None or id(state) in seen:
                continue
            ordered.append(state)
            seen.add(id(state))
        for state in comm_ctx.all_states:
            if id(state) in seen:
                continue
            ordered.append(state)
            seen.add(id(state))
        for idx, state in enumerate(ordered):
            state._next_group = (
                ordered[idx + 1].group if idx + 1 < len(ordered) else None
            )
        comm_ctx.all_states[:] = ordered

    @staticmethod
    def _manual_dmuon_pre(boundary: nn.Module, args: tuple) -> tuple:
        """Fire DMuon's ``_pre_forward`` hook at a manual call site.

        ``embed_suffix`` and the ``action_out_proj`` call site are not direct
        ``boundary.forward(args)`` invocations, so DMuon's auto-attached
        pre/post forward hooks don't fire there. We trigger them by hand.
        No-op when DMuon is off (``_dedicated_state`` attribute missing).
        """
        dmuon_state = getattr(boundary, "_dedicated_state", None)
        if dmuon_state is None:
            return args
        args, _kwargs = dmuon_state._pre_forward(dmuon_state.module, args, {})
        return args

    @staticmethod
    def _manual_dmuon_post(boundary: nn.Module, args: tuple, output):
        """Fire DMuon's ``_post_forward`` hook at a manual call site."""
        dmuon_state = getattr(boundary, "_dedicated_state", None)
        if dmuon_state is None:
            return output
        return dmuon_state._post_forward(dmuon_state.module, args, output)

    def convert_to_mix_precision(self):
        """Convert all parameters to a uniform dtype for FSDP compatibility.

        FSDP requires all parameters within a flat-param group to share the
        same dtype.  Instead of keeping selected params in fp32 (which breaks
        FSDP flatten), we convert everything to bf16 and rely on FSDP's
        MixedPrecision policy to up-cast during compute where needed.
        """
        self._fsdp_compute_dtype = None
        self.paligemma_with_expert._linear_compute_dtype_override = None
        if self.config.dtype == "bfloat16":
            self.to(dtype=torch.bfloat16)
        else:
            self.to(dtype=torch.float32)

    def convert_to_fsdp(
        self,
        *,
        mesh,
        mp_policy,
        offload_policy=None,
        reshard_after_forward: bool = True,
        use_dmuon: bool = False,
        replicate_non_layer_modules: bool = False,
        fsdp_forward_prefetch_joint0_with_vision: bool = True,
        dmuon_owner_kwargs=None,
    ):
        """Shard the vision tower, joint Gemma layers and root module in place.

        Each joint layer pairs the VLM and action expert at the same depth.
        When enabled, DMuon uses these module boundaries for its hooks.
        """
        from torch.distributed.fsdp import fully_shard

        tag = "FSDP2 + DMuon" if use_dmuon else "FSDP2"

        # Record the MixedPrecision compute dtype so embed_suffix /
        # sample_actions / Pi0JointGemmaLayer can pick the right cast target.
        self._fsdp_compute_dtype = getattr(mp_policy, "param_dtype", None) or (
            torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32
        )
        self.paligemma_with_expert._linear_compute_dtype_override = (
            self._fsdp_compute_dtype
        )

        if use_dmuon:
            import dmuon
            from plato.training.distributed import dmuon_dedicate_mesh_args

            # DMuon keeps fp32 master weights for dedicated params.
            for param in self.parameters():
                if param.requires_grad and param.dtype != torch.float32:
                    param.data = param.data.float()

            dmuon_mesh, dmuon_mesh_kwargs = dmuon_dedicate_mesh_args(mesh)
            assignment = dmuon.dedicate_params(
                self,
                dmuon_mesh,
                predicate=is_pi0_dmuon_target_param,
                hook_boundary_strict=True,
                hook_boundary_resolver=self._pi0_dmuon_hook_boundary,
                assignment_group_key_fn=self._pi0_dmuon_assignment_group_key,
                compute_dtype=torch.bfloat16,
                reshard_after_forward=reshard_after_forward,
                **dmuon_mesh_kwargs,
                **(dmuon_owner_kwargs or {}),
            )
            logger.info(
                "[Pi0 %s] dedicate_params: %d params assigned",
                tag,
                len(assignment),
            )
            self._order_pi0_dmuon_states()

        shard_kwargs = dict(
            mesh=mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
        )
        if offload_policy is not None:
            shard_kwargs["offload_policy"] = offload_policy

        nested_fsdp_modules: list[nn.Module] = []
        replicate_modules: list[nn.Module] = []

        vision_tower = self.paligemma_with_expert.paligemma.vision_tower
        if vision_tower is not None:
            if replicate_non_layer_modules:
                replicate_modules.append(vision_tower)
                logger.info("[%s] replicate vision_tower (DDP-style, no shard)", tag)
            else:
                nested_fsdp_modules.append(vision_tower)
                fully_shard(vision_tower, **shard_kwargs)
                logger.info(
                    "[%s] fully_shard vision_tower (bf16, reshard_after_forward=%s)",
                    tag,
                    reshard_after_forward,
                )

        joint_layers = tuple(self.paligemma_with_expert.dmuon_joint_layer_wrappers())
        nested_fsdp_modules.extend(joint_layers)
        for joint_layer in joint_layers:
            fully_shard(joint_layer, **shard_kwargs)
        logger.info(
            "[%s] fully_shard joint Gemma layers x%s (bf16, reshard_after_forward=%s)",
            tag,
            len(joint_layers),
            reshard_after_forward,
        )

        # Overlap the first joint layer all-gather with the vision tower.
        if (
            fsdp_forward_prefetch_joint0_with_vision
            and vision_tower is not None
            and joint_layers
            and not replicate_non_layer_modules
            and hasattr(vision_tower, "set_modules_to_forward_prefetch")
        ):
            vision_tower.set_modules_to_forward_prefetch([joint_layers[0]])
            logger.info(
                "[%s] forward_prefetch joint_layer[0] in vision_tower pre_forward",
                tag,
            )

        # Small replicated modules synchronize gradients through all-reduce.
        if replicate_non_layer_modules:
            paligemma = self.paligemma_with_expert.paligemma
            expert = self.paligemma_with_expert.gemma_expert
            replicate_modules.append(paligemma.language_model.embed_tokens)
            replicate_modules.append(paligemma.multi_modal_projector)
            if hasattr(paligemma.language_model, "norm"):
                replicate_modules.append(paligemma.language_model.norm)
            if hasattr(expert.model, "norm"):
                replicate_modules.append(expert.model.norm)
            replicate_modules.append(self.action_in_proj)
            replicate_modules.append(self.action_out_proj)
            if getattr(self.config, "pi05", False):
                replicate_modules.append(self.time_mlp_in)
                replicate_modules.append(self.time_mlp_out)
            else:
                replicate_modules.append(self.state_proj)
                replicate_modules.append(self.action_time_mlp_in)
                replicate_modules.append(self.action_time_mlp_out)

            import torch.distributed as dist

            replicate_pg = dist.group.WORLD if dist.is_initialized() else None
            total_hooks = 0
            for m in replicate_modules:
                total_hooks += _attach_ddp_grad_allreduce(m, replicate_pg)
            total_replicate_params = sum(
                sum(p.numel() for p in m.parameters()) for m in replicate_modules
            )
            ws = dist.get_world_size(replicate_pg) if replicate_pg is not None else 1
            logger.info(
                "[%s] replicate %d non-layer modules "
                "(DDP-style grad all-reduce on %d params, %.1f M params total, world=%d)",
                tag,
                len(replicate_modules),
                total_hooks,
                total_replicate_params / 1e6,
                ws,
            )

        # Root holds whatever params are not covered by nested fully_shard
        # or replicate. Pass ``ignored_params`` so root does not double-wrap
        # them. Requires PT 2.7+ (the kwarg was added in 2.7).
        root_shard_kwargs = dict(shard_kwargs)
        nested_fsdp_params: set[nn.Parameter] = set()
        for module in nested_fsdp_modules:
            nested_fsdp_params.update(module.parameters())
        replicate_params: set[nn.Parameter] = set()
        for module in replicate_modules:
            replicate_params.update(module.parameters())
        ignored = nested_fsdp_params | replicate_params
        if ignored:
            root_shard_kwargs["ignored_params"] = ignored
        logger.info(
            "[%s] fully_shard root (bf16, ignored=%d params)", tag, len(ignored)
        )
        fully_shard(self, **root_shard_kwargs)
        self._dp_mesh = mesh
        # Hybrid meshes require the shard dimension for collective operations.
        mesh_dim_names = tuple(mesh.mesh_dim_names or ())
        if mesh_dim_names == ("replicate", "shard"):
            self._fsdp2_pg = mesh.get_group("shard")
        else:
            self._fsdp2_pg = mesh.get_group()
        return self

    def convert_to_dmuon(
        self, *, mesh, reshard_after_forward: bool = False, dmuon_owner_kwargs=None
    ):
        """Install pure DMuon ownership without FSDP2 ``fully_shard``."""
        import dmuon
        from plato.training.distributed import dmuon_dedicate_mesh_args

        trainable_count = sum(1 for _, p in self.named_parameters() if p.requires_grad)

        # DMuon keeps fp32 master weights for dedicated params.
        for param in self.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

        def pure_dmuon_hook_boundary(param_fqn: str, param: nn.Parameter):
            if param_fqn.endswith(".patch_embedding.weight") and param.ndim > 2:
                module_path = param_fqn[: -len(".patch_embedding.weight")]
            else:
                module_path = param_fqn.rsplit(".", 1)[0]
            try:
                return self.get_submodule(module_path)
            except AttributeError:
                return None

        dmuon_mesh, dmuon_mesh_kwargs = dmuon_dedicate_mesh_args(mesh)
        assignment = dmuon.dedicate_params(
            self,
            dmuon_mesh,
            predicate=is_pi0_dmuon_trainable_param,
            route_hint_fn=pi0_pure_dmuon_route_hint,
            hook_boundary_resolver=pure_dmuon_hook_boundary,
            hook_boundary_strict=False,
            compute_dtype=torch.bfloat16,
            reshard_after_forward=reshard_after_forward,
            **dmuon_mesh_kwargs,
            **(dmuon_owner_kwargs or {}),
        )
        logger.info(
            "[Pi0 Pure DMuon] dedicate_params: %d/%d trainable params assigned "
            "(reshard_after_forward=%s)",
            len(assignment),
            trainable_count,
            reshard_after_forward,
        )
        if len(assignment) != trainable_count:
            logger.warning(
                "[Pi0 Pure DMuon] only %d/%d trainable params were assigned",
                len(assignment),
                trainable_count,
            )
        return self

    def gradient_checkpointing_enable(self, num_layers=None, ckpt_vision_tower=True):
        """Checkpoint the first ``num_layers`` joint layers, or all layers for ``None``.

        Set ``ckpt_vision_tower`` to recompute the SigLIP activations from
        ``embed_prefix`` during the backward pass.
        """
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = (
            True
        )
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        self.paligemma_with_expert.gradient_checkpoint_num_layers = num_layers
        self._ckpt_vision_tower = ckpt_vision_tower

        logger.info(
            "Enabled gradient checkpointing for PI0Pytorch model (num_layers=%s, ckpt_vision_tower=%s)",
            num_layers if num_layers is not None else "all",
            ckpt_vision_tower,
        )

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = (
            False
        )
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        self.paligemma_with_expert.gradient_checkpoint_num_layers = None
        self._ckpt_vision_tower = True

        logger.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _attn_weight_dtype(self, *, model_attr: str):
        """Return weight dtype of layer-0 attention projection.

        ``model_attr`` is "paligemma" or "gemma_expert". Probes whichever projection
        exists — fused ``qkv_proj`` when use_fused_projections=True, otherwise the
        legacy split ``q_proj``.
        """
        if model_attr == "paligemma":
            attn = self.paligemma_with_expert.paligemma.language_model.layers[
                0
            ].self_attn
        elif model_attr == "gemma_expert":
            attn = self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn
        else:
            raise ValueError(model_attr)
        return (
            attn.qkv_proj if hasattr(attn, "qkv_proj") else attn.q_proj
        ).weight.dtype

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Checkpoint activations during training when enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _apply_checkpoint_vision(self, func, *args, **kwargs):
        """Apply the vision tower's checkpointing setting independently."""
        if not getattr(self, "_ckpt_vision_tower", True):
            return func(*args, **kwargs)
        return self._apply_checkpoint(func, *args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Build 4D additive attention mask: 0 on valid positions, -inf on masked.

        Output dtype matches ``paligemma_with_expert.compute_dtype`` (the query
        dtype used in compute_layer_complete). SDPA requires attn_mask.dtype ==
        query.dtype — a naive ``torch.where(..., 0.0, -2.38e38)`` would yield
        fp32, mismatching bf16 queries and raising in the SDPA path.
        """
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        target_dtype = self.paligemma_with_expert.compute_dtype
        device = att_2d_masks.device
        zero = torch.zeros((), dtype=target_dtype, device=device)
        neg_inf = torch.full((), -2.3819763e38, dtype=target_dtype, device=device)
        return torch.where(att_2d_masks_4d, zero, neg_inf)

    def _preprocess_observation(self, observation):
        """Pack policy images and masks after camera augmentation."""
        observation = preprocess_observation_pytorch(
            observation,
            image_keys=self.config.image_keys,
        )
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Batching cameras can change BF16 rounding relative to per-view calls.
        if len(images) > 0 and getattr(self.config, "use_batched_vision_encoder", True):
            batched_imgs = torch.cat(images, dim=0)  # [N*batch, C, H, W]
            batched_embs = self._apply_checkpoint_vision(
                self.paligemma_with_expert.embed_image, batched_imgs
            )
            bsize = images[0].shape[0]
            num_img_embs = batched_embs.shape[1]
            img_emb_list = batched_embs.split(bsize, dim=0)  # N × [batch, seq, dim]

            for img_emb, img_mask in zip(img_emb_list, img_masks, strict=True):
                embs.append(img_emb)
                pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
                # Image tokens attend to each other within the prefix.
                att_masks += [0] * num_img_embs
        else:
            for img, img_mask in zip(images, img_masks, strict=True):

                def image_embed_func(img):
                    return self.paligemma_with_expert.embed_image(img)

                img_emb = self._apply_checkpoint_vision(image_embed_func, img)
                bsize, num_img_embs = img_emb.shape[:2]
                embs.append(img_emb)
                pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
                att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def _append_scene_context(
        self, prefix_embs, prefix_pad_masks, prefix_att_masks, scene_features
    ):
        if not self.context_mode:
            return prefix_embs, prefix_pad_masks, prefix_att_masks
        if (
            scene_features is None
            or scene_features.shape != (prefix_embs.shape[0], 128, 16)
            or not scene_features.is_floating_point()
        ):
            raise ValueError(
                "Expected floating-point current pre-VQ features [B,128,16]"
            )
        context = self.scene_projector(scene_features)
        return (
            torch.cat([prefix_embs, context.to(prefix_embs)], dim=1),
            F.pad(prefix_pad_masks.bool(), (0, 128), value=True),
            F.pad(prefix_att_masks.bool(), (0, 128), value=False),
        )

    def compute_scene_loss(
        self,
        observation,
        *,
        prompt_input_ids: Tensor,
        prompt_attention_mask: Tensor,
        target_ids: Tensor,
        scene_context_features: Tensor | None = None,
    ) -> Dict[str, Tensor]:
        """Run an isolated PaliGemma prefix-LM -> causal Scene pass."""
        if self.scene_embedding is None:
            raise RuntimeError("Scene loss requested without Scene modules")
        if self.scene_lm_head is None:
            raise RuntimeError("Scene LM head is missing")
        images, img_masks, _, _, _ = self._preprocess_observation(observation)
        device = prompt_input_ids.device
        batch = int(prompt_input_ids.shape[0])
        if target_ids.shape != (batch, 128):
            raise ValueError("Expected future discrete targets [B,128]")
        codes = target_ids.long()
        prefix_embs, prefix_pad, _ = self.embed_prefix(
            images,
            img_masks,
            prompt_input_ids,
            prompt_attention_mask.bool(),
        )
        prefix_att = torch.zeros_like(prefix_pad, dtype=torch.bool)
        prefix_embs, prefix_pad, prefix_att = self._append_scene_context(
            prefix_embs, prefix_pad, prefix_att, scene_context_features
        )
        bos = torch.zeros(batch, 1, dtype=torch.long, device=device)
        eos = torch.ones(batch, 1, dtype=torch.long, device=device)
        scene_ids = torch.cat([bos, codes + int(self.scene_code_offset), eos], dim=1)
        scene_embs = self.scene_embedding(scene_ids)
        scene_embs = scene_embs * math.sqrt(scene_embs.shape[-1])
        if scene_embs.dtype != prefix_embs.dtype:
            scene_embs = scene_embs.to(prefix_embs.dtype)
        embeddings = torch.cat([prefix_embs, scene_embs], dim=1)
        visible, pad_masks, _ = make_scene_prefix_lm_masks(
            prefix_pad, int(scene_ids.shape[1])
        )
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        if self.config.attn_implementation == "flash_mask":
            from plato.training.kernels import prefix_bounds

            attention = prefix_bounds(visible)
        else:
            attention = self._prepare_attention_masks_4d(visible)
        (hidden, _), _ = self.paligemma_with_expert.forward(
            attention_mask=attention,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=False,
            adarms_cond=[None, None],
        )
        prefix_len = int(prefix_embs.shape[1])
        # BOS and every code predict the following code/EOS. The final EOS
        # embedding participates in the matched sequence but has no next label.
        predictors = hidden[:, prefix_len : prefix_len + scene_ids.shape[1] - 1]
        targets = scene_ids[:, 1:]
        flat_hidden = predictors.reshape(-1, predictors.shape[-1])
        flat_targets = targets.reshape(-1)
        chunk = int(
            (getattr(self.config, "scene_token_config", None) or {}).get(
                "logit_chunk_size", 0
            )
        )
        if chunk <= 0:
            chunk = int(flat_targets.numel())
        token_losses = []
        correct = torch.zeros((), dtype=torch.long, device=device)
        for start in range(0, int(flat_targets.numel()), chunk):
            stop = min(start + chunk, int(flat_targets.numel()))
            logits = self.scene_lm_head(flat_hidden[start:stop])
            target = flat_targets[start:stop]
            token_losses.append(
                F.cross_entropy(logits.float(), target, reduction="none")
            )
            correct = correct + logits.argmax(dim=-1).eq(target).sum()
        losses = torch.cat(token_losses).reshape(batch, -1).mean(dim=-1)
        return {
            "scene_loss": losses,
            "scene_correct": correct,
            "scene_token_count": torch.as_tensor(
                flat_targets.numel(), dtype=torch.long, device=device
            ),
            "scene_target_length": torch.as_tensor(
                targets.shape[1], dtype=torch.long, device=device
            ),
        }

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing.

        Args:
            timestep: [b] (scalar per batch) or [b, ah] (per-token, for training-time RTC).
        """
        # Fire DMuon pre-forward hook for the suffix adapter at this manual
        # call site (no-op when DMuon is off).
        dmuon_args = self._manual_dmuon_pre(
            self._dmuon_suffix_adapter_boundary, (state, noisy_actions, timestep)
        )
        state, noisy_actions, timestep = dmuon_args

        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            state = state.to(dtype=self._linear_compute_dtype(self.state_proj))

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=timestep.device,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        noisy_actions = noisy_actions.to(
            dtype=self._linear_compute_dtype(self.action_in_proj)
        )

        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb.to(dtype=action_emb.dtype)
            if time_emb.ndim == 2:
                # [b, emb] scalar-per-batch → broadcast over horizon
                time_emb = time_emb[:, None, :].expand_as(action_emb)
            # else: [b, ah, emb] already per-token (training-time RTC)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)
            action_time_emb = action_time_emb.to(
                dtype=self._linear_compute_dtype(self.action_time_mlp_in)
            )

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            time_emb = time_emb.to(dtype=self._linear_compute_dtype(self.time_mlp_in))

            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(
            bsize, action_time_dim, dtype=torch.bool, device=timestep.device
        )
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        # bool: cumsum / `&` in make_att_2d_masks is dtype-agnostic for the result,
        # and bool sidesteps bf16-cumsum precision concerns for longer suffixes.
        # Mirrors embed_prefix above (already bool).
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return self._manual_dmuon_post(
            self._dmuon_suffix_adapter_boundary,
            dmuon_args,
            (embs, pad_masks, att_masks, adarms_cond),
        )

    def forward(
        self,
        observation,
        actions,
        noise=None,
        time=None,
        max_delay: int = 0,
        action_valid_mask: Tensor | None = None,
        action_dof_mask: Tensor | None = None,
        delay: Tensor | None = None,
        scene_context: Tensor | None = None,
        scene_inputs: dict[str, Tensor | None] | None = None,
    ) -> Tensor | dict[str, Tensor]:
        """Do a full training forward pass and compute the loss.

        Args:
            max_delay: Training-time RTC. When > 0, sample per-sample
                delay ~ U[0, max_delay); prefix positions (first `delay` actions)
                are pinned to t=0 (GT) and excluded from the loss. Mirrors
                openpi Pi0.compute_loss(..., max_delay=...).
            action_valid_mask: [b, ah] bool/float. When provided, padded
                action timesteps (False) are excluded from loss via per-sample
                ``sum / valid_count`` reduction. dataset v2 ActionProcessor
                emits this; pi0_model_adapter forwards it. When None, all
                timesteps count equally.
            action_dof_mask: [b, ah, max_action_dim] bool. Optional RobotWin
                dimensions absent from a source are excluded from Flow loss.
            delay: optional [b] int tensor. When max_delay > 0 and delay is
                provided, use it as-is instead of internally sampling via
                ``torch.randint``. For align_forward tests where we need
                bit-equal delay across torch / JAX impls.

        Returns:
            - action_valid_mask is None and max_delay == 0:
                per-token MSE, shape [b, ah, ad] (preserves old behavior;
                adapter mean()'s it).
            - Otherwise: per-sample masked MSE, shape [b].
        """
        with zone(Z.PI0_PREPROCESS_OBSERVATION):
            images, img_masks, lang_tokens, lang_masks, state = (
                self._preprocess_observation(observation)
            )

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        # Padded dimensions must not inject noise into the action embedding.
        if self.config.zero_padded_noise:
            action_dim = self.config.action_dim
            noise[:, :, action_dim:] = 0.0
        if action_dof_mask is not None:
            present = action_dof_mask.to(device=noise.device).bool()
            noise = noise.masked_fill(~present, 0.0)
            actions = actions.masked_fill(~present, 0.0)

        bsize, ah = actions.shape[:2]
        use_per_token_tau = bool(getattr(self.config, "use_per_token_tau", False))
        if time is None:
            if use_per_token_tau:
                time = self.sample_time(bsize * ah, actions.device).reshape(bsize, ah)
            else:
                time = self.sample_time(bsize, actions.device)

        rtc_visible_prefix_mask = None
        if max_delay > 0:
            # Training-time RTC: per-sample delay; prefix positions get t=0.
            # OpenPI convention: t=0 clean (GT), t=1 noise.
            if delay is None:
                high = max_delay + int(
                    bool(getattr(self.config, "rtc_delay_inclusive", False))
                )
                delay = torch.randint(0, high, (bsize,), device=actions.device)
                rtc_prob = float(getattr(self.config, "rtc_train_prob", 1.0))
                if rtc_prob < 1.0:
                    rtc_enabled = torch.rand(bsize, device=actions.device) < rtc_prob
                    delay = torch.where(rtc_enabled, delay, torch.zeros_like(delay))
            else:
                delay = delay.to(device=actions.device, dtype=torch.long)
            action_prefix_mask = (
                torch.arange(ah, device=actions.device)[None, :] < delay[:, None]
            )  # [b, ah]
            time = time if time.ndim == 2 else time[:, None].expand(bsize, ah)
            time = torch.where(
                action_prefix_mask, torch.zeros_like(time), time
            )  # [b, ah]
            time_expanded = time.unsqueeze(-1)  # [b, ah, 1]

            # Randomly hide older clean prefix actions to reduce the temporal
            # copying shortcut, while always preserving the last K committed
            # actions needed for a smooth hand-off.
            drop_prob = float(getattr(self.config, "rtc_random_prefix_drop_prob", 0.0))
            keep_last = int(getattr(self.config, "rtc_random_prefix_keep_last_k", 0))
            if drop_prob > 0.0:
                random_keep = torch.rand(bsize, ah, device=actions.device) >= drop_prob
                indices = torch.arange(ah, device=actions.device)[None, :]
                always_keep = indices >= (delay[:, None] - keep_last).clamp_min(0)
                rtc_visible_prefix_mask = action_prefix_mask & (
                    random_keep | always_keep
                )
            else:
                rtc_visible_prefix_mask = action_prefix_mask
            self._last_rtc_debug = {
                "delay": delay.detach().cpu(),
                "visible_prefix_count": rtc_visible_prefix_mask.sum(-1).detach().cpu(),
                "per_token_tau": time.ndim == 2,
                "rtc_train_prob": float(getattr(self.config, "rtc_train_prob", 1.0)),
                "rtc_rope_gap": int(getattr(self.config, "rtc_rope_gap", 0)),
            }
            if not self._rtc_debug_printed:
                self._rtc_debug_printed = True
                logger.info(
                    "[PI05 RTC] inclusive=%s prob=%.3f delay=%s "
                    "visible_prefix=%s per_token_tau=%s prefix_drop=%.3f "
                    "keep_last=%d rope_gap=%d",
                    bool(getattr(self.config, "rtc_delay_inclusive", False)),
                    float(getattr(self.config, "rtc_train_prob", 1.0)),
                    delay.detach().cpu().tolist(),
                    rtc_visible_prefix_mask.sum(-1).detach().cpu().tolist(),
                    time.ndim == 2,
                    drop_prob,
                    keep_last,
                    int(getattr(self.config, "rtc_rope_gap", 0)),
                )
        else:
            action_prefix_mask = None
            self._last_rtc_debug = None
            time_expanded = (
                time.unsqueeze(-1) if time.ndim == 2 else time[:, None, None]
            )

        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        with zone(Z.PI0_EMBED_PREFIX):
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            prefix_embs, prefix_pad_masks, prefix_att_masks = (
                self._append_scene_context(
                    prefix_embs, prefix_pad_masks, prefix_att_masks, scene_context
                )
            )
        with zone(Z.PI0_EMBED_SUFFIX):
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
                self.embed_suffix(state, x_t, time)
            )
        if rtc_visible_prefix_mask is not None:
            # PI05 suffix contains exactly the H action tokens. Hidden prefix
            # positions remain in the tensor for shape stability but cannot be
            # attended to and do not contribute to the Flow loss.
            if not self.pi05 or suffix_pad_masks.shape[1] != ah:
                raise RuntimeError(
                    "extended RTC prefix masking currently requires PI05"
                )
            suffix_pad_masks = suffix_pad_masks.bool() & (
                ~action_prefix_mask | rtc_visible_prefix_mask
            )
        if self._attn_weight_dtype(model_attr="paligemma") == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        rtc_rope_gap = int(getattr(self.config, "rtc_rope_gap", 0))
        if rtc_rope_gap > 0 and action_prefix_mask is not None:
            suffix_start = int(prefix_pad_masks.shape[1])
            position_ids[:, suffix_start : suffix_start + ah] += (
                ~action_prefix_mask
            ).to(position_ids.dtype) * rtc_rope_gap

        # Share packing metadata across all joint layers.
        if self.paligemma_with_expert.attn_implementation == "fa2_varlen":
            att_2d_masks_4d = build_fa2_varlen_meta(pad_masks, att_masks)
        else:
            att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
            if self.config.attn_implementation == "flash_mask":
                from plato.training.kernels import prefix_bounds

                att_2d_masks_4d = prefix_bounds(att_2d_masks)
            else:
                att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Gradient checkpointing for the fused 18-layer transformer is done
        # per-layer inside ``PaliGemmaWithExpertModel.forward`` via
        # ``gradient_checkpoint_num_layers`` (Megatron block-style). Wrapping
        # the whole forward in an outer ``torch.utils.checkpoint`` here would
        # shadow that partial scheme — backward would trigger a single outer
        # recompute over all 18 layers in forward order, making N a no-op.
        with zone(Z.PI0_PALIGEMMA_FORWARD):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )

        suffix_out = suffix_out[:, -self.config.action_horizon :]

        # Apply gradient checkpointing to final action projection if enabled.
        # Fire DMuon pre/post-forward hooks at this manual call site (no-op
        # when DMuon is off — _manual_dmuon_pre/post short-circuit on missing
        # _dedicated_state attribute).
        def action_out_proj_func(suffix_out):
            dmuon_args = self._manual_dmuon_pre(
                self._dmuon_action_out_boundary, (suffix_out,)
            )
            (suffix_out,) = dmuon_args
            output = self.action_out_proj(
                suffix_out.to(dtype=self._linear_compute_dtype(self.action_out_proj))
            )
            return self._manual_dmuon_post(
                self._dmuon_action_out_boundary, dmuon_args, output
            )

        with zone(Z.PI0_ACTION_OUT_PROJ):
            v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        # Compute loss in fp32 for numerical stability.
        with zone(Z.PI0_FLOW_LOSS):
            if self.config.include_padded_action_in_loss:
                loss = F.mse_loss(
                    u_t.float(),
                    v_t.float(),
                    reduction="none",
                )  # [b, ah, max_action_dim]
            else:
                loss = F.mse_loss(
                    u_t[:, :, : self.config.action_dim].float(),
                    v_t[:, :, : self.config.action_dim].float(),
                    reduction="none",
                )  # [b, ah, action_dim]

            # Build effective per-timestep mask from RTC postfix and valid mask.
            # Fast path: no mask + no RTC → keep old [b, ah, ad] shape (the adapter
            # would .mean() it; we preserve that for any callers that depend on it).
            if max_delay == 0 and action_valid_mask is None and action_dof_mask is None:
                flow_loss = loss
            else:
                if action_dof_mask is None:
                    loss_per_token = loss.mean(dim=-1)  # [b, ah]
                else:
                    dof_mask = action_dof_mask.to(device=loss.device, dtype=loss.dtype)
                    dof_mask = dof_mask[:, :, : loss.shape[-1]]
                    loss_per_token = (loss * dof_mask).sum(dim=-1) / (
                        dof_mask.sum(dim=-1).clamp_min(1)
                    )

                # postfix_mask: True at positions whose loss should count (non-prefix
                # for RTC; all True otherwise)
                if max_delay > 0:
                    postfix_mask = ~action_prefix_mask  # [b, ah], True for postfix
                else:
                    postfix_mask = torch.ones_like(loss_per_token, dtype=torch.bool)

                if action_valid_mask is not None:
                    avm = action_valid_mask.to(device=loss_per_token.device).bool()
                    effective_mask = postfix_mask & avm
                else:
                    effective_mask = postfix_mask

                effective_mask_f = effective_mask.to(dtype=loss_per_token.dtype)
                flow_loss = (loss_per_token * effective_mask_f).sum(-1) / (
                    effective_mask_f.sum(-1) + 1e-8
                )  # [b]

        output = {"flow_loss": flow_loss}
        if self.config.scene_loss_weight:
            if scene_inputs is None:
                raise ValueError("Future scene targets required for training")
            output.update(
                self.compute_scene_loss(
                    observation, scene_context_features=scene_context, **scene_inputs
                )
            )
        return output

    @torch.no_grad()
    def sample_actions(
        self,
        device,
        observation,
        noise=None,
        num_steps=10,
        action_prefix: Tensor | None = None,
        delay: int | Tensor | None = None,
        action_dof_mask: Tensor | None = None,
        scene_context: Tensor | None = None,
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors).

        Args:
            action_prefix: For training-time RTC. [b, ah, ad] with the first
                `delay` positions filled with prior-chunk actions (rest may be
                arbitrary — masked out). Mirrors openpi Pi0.sample_actions.
            delay: Number of valid prefix actions (int or [b]). Required if
                action_prefix is provided.
            action_dof_mask: Optional [b, ah, ad] validity mask. False entries
                are explicit aligned-layout padding and stay zero throughout
                denoising, matching the masked training forward.
        """
        bsize = observation.state.shape[0]
        ah = self.config.action_horizon
        if noise is None:
            actions_shape = (
                bsize,
                ah,
                self.config.max_action_dim,
            )
            noise = self.sample_noise(actions_shape, device)

        # Match training when the real action occupies only a prefix of
        # ``max_action_dim``. Training zeros these noise dimensions before the
        # first flow evaluation; keep them zero throughout Euler integration so
        # unconstrained padded outputs cannot feed back into real action dims on
        # the next denoise step.
        padded_action_slice = None
        if self.config.zero_padded_noise:
            action_dim = int(self.config.action_dim)
            if action_dim < int(self.config.max_action_dim):
                padded_action_slice = slice(action_dim, None)
                noise = noise.clone()
                noise[..., padded_action_slice] = 0.0

        inference_dof_mask = None
        if action_dof_mask is not None:
            inference_dof_mask = torch.as_tensor(
                action_dof_mask, dtype=torch.bool, device=device
            )
            if inference_dof_mask.ndim == 1:
                inference_dof_mask = inference_dof_mask[None, None, :]
            elif inference_dof_mask.ndim == 2:
                inference_dof_mask = inference_dof_mask[:, None, :]
            if inference_dof_mask.ndim != 3:
                raise ValueError(
                    "action_dof_mask must be [D], [B,D], or [B,H,D], got "
                    f"{tuple(inference_dof_mask.shape)}"
                )
            inference_dof_mask = inference_dof_mask.expand(
                bsize, ah, self.config.max_action_dim
            )
            noise = noise.masked_fill(~inference_dof_mask, 0.0)

        # Training-time RTC: precompute prefix mask
        if action_prefix is not None and delay is not None:
            if not isinstance(delay, Tensor):
                delay = torch.as_tensor(delay, device=device)
            delay = delay.reshape(-1)  # [b] or [1]
            rtc_prefix_mask = (
                torch.arange(ah, device=device)[None, :] < delay[:, None]
            )  # [b, ah] (broadcasts if delay is [1])
            rtc_prefix_mask_3d = rtc_prefix_mask.unsqueeze(-1)  # [b, ah, 1]
            action_prefix = action_prefix.to(dtype=noise.dtype, device=device)
        else:
            rtc_prefix_mask = None
            rtc_prefix_mask_3d = None

        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation)
        )

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_embs, prefix_pad_masks, prefix_att_masks = self._append_scene_context(
            prefix_embs, prefix_pad_masks, prefix_att_masks, scene_context
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "sdpa"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        # Denoise loop (fallback path, no CUDA graph). `torch.linspace` gives
        # exact 1.0 → 0.0 division — avoids fp32 accumulation drift from
        # iterative `time += dt`, matches JAX openpi step schedule.
        dt = -1.0 / num_steps
        x_t = noise
        times = torch.linspace(
            1.0, 0.0, num_steps + 1, dtype=torch.float32, device=device
        )[:-1]
        for t in times:
            if padded_action_slice is not None:
                x_t[..., padded_action_slice] = 0.0
            if inference_dof_mask is not None:
                x_t = x_t.masked_fill(~inference_dof_mask, 0.0)
            if rtc_prefix_mask is not None:
                # RTC: overwrite prefix positions with GT; per-token time = 0 at prefix.
                x_t = torch.where(rtc_prefix_mask_3d, action_prefix, x_t)
                expanded_time = torch.where(
                    rtc_prefix_mask,
                    torch.zeros((), dtype=t.dtype, device=device),
                    t.expand(bsize, ah),
                )  # [b, ah]
            else:
                expanded_time = t.expand(bsize)  # [b]

            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            x_t = x_t + dt * v_t
            if padded_action_slice is not None:
                x_t[..., padded_action_slice] = 0.0
            if inference_dof_mask is not None:
                x_t = x_t.masked_fill(~inference_dof_mask, 0.0)

        if rtc_prefix_mask is not None:
            # Restore prefix to exact GT — Euler steps nudge prefix positions too.
            x_t = torch.where(rtc_prefix_mask_3d, action_prefix, x_t)

        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(state, x_t, timestep)
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "sdpa"  # noqa: SLF001
        )

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        return self.action_out_proj(
            suffix_out.to(dtype=self._linear_compute_dtype(self.action_out_proj))
        )
