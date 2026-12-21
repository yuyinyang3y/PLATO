from __future__ import annotations

import math

import torch
import torch.utils.checkpoint as cp


from transformers import GenerationMixin
from transformers.utils import logging


def is_action_dataset_name(name):
    return name != "x2_multimodal"


from plato.policies.walloss.core.action.processor import ActionProcessor
from plato.policies.walloss.core.action.moe import (
    TokenTypeRouter,
    SparseMoeBlock,
)
from plato.policies.walloss.core.action.layout import (
    TwoExpertLayout,
    prepare_two_expert_layout,
)
from plato.policies.walloss.core.ops.attention_mask import (
    update_position_ids,
    update_joint_attention_mask_2d,
    update_joint_attention_flash_mask,
)
from plato.policies.walloss.core.ops.loss import reduce_isolated_branch_ce

logger = logging.get_logger(__name__)


def _flow_action_dimension_weights(config, reference: torch.Tensor):
    """Expand configured DoF-group weights to one weight per action scalar."""

    configured = getattr(config, "flow_action_loss_weights", None)
    if not configured:
        return None
    if not isinstance(configured, dict):
        raise TypeError("flow_action_loss_weights must be a mapping")

    vla_config = getattr(config, "vla_config", None)
    dof_config = getattr(vla_config, "dof_config", None)
    if not isinstance(dof_config, dict) or not dof_config:
        raise ValueError(
            "flow_action_loss_weights requires config.vla_config.dof_config"
        )
    unknown = sorted(set(configured) - set(dof_config))
    if unknown:
        raise ValueError(
            f"flow_action_loss_weights contains unknown DoF groups: {unknown}"
        )

    values = []
    for name, width in dof_config.items():
        weight = float(configured.get(name, 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                "flow_action_loss_weights values must be finite and positive; "
                f"got {name}={weight}"
            )
        values.extend([weight] * int(width))
    if len(values) != int(reference.shape[-1]):
        raise ValueError(
            "Flow action loss-weight width does not match the action tensor: "
            f"weights={len(values)}, action_dim={reference.shape[-1]}"
        )
    return reference.new_tensor(values)


def _adarms_horizon(config, cond):
    if isinstance(cond, torch.Tensor) and cond.dim() == 3:
        return cond.shape[1]
    return config.action_horizon_flow


class ActionModelMixMin:
    # config: Qwen2_5_VLConfig
    action_preprocessor: ActionProcessor
    router: "TokenTypeRouter"
    moe: "SparseMoeBlock"

    def __init__(self, config, action_preprocessor, router, moe):
        self.config = config
        self.action_preprocessor = action_preprocessor
        self.router = router
        self.moe = moe
        self._mot_opt_warned = False

    def set_normalizer(self, normalizer_action, normalizer_propri):
        if hasattr(self, "action_preprocessor"):
            self.action_preprocessor.set_normalizer(
                normalizer_action, normalizer_propri
            )
        else:
            # WARNING: normalizer cannot be set when action_preprocessor is missing
            logger.warning(
                "ActionModelMixMin.set_normalizer is called but action_preprocessor is not set"
            )

    def _apply_mlp_moe(
        self,
        hidden_states,
        token_types,
        action_starts=None,
        action_ends=None,
        expert_segments=None,
        two_expert_layout: TwoExpertLayout = None,
    ):
        if self.config.mlp_moe:
            hidden_states = self.moe(
                hidden_states,
                token_types,
                action_starts,
                action_ends,
                expert_segments,
                two_expert_layout,
            )
        else:
            hidden_states = self.mlp(hidden_states)
        return hidden_states

    def _apply_norm_moe(
        self,
        hidden_states,
        token_types,
        adarms_conds,
        norms,  # list of norm layers (expert-wise)
        norm,  # shared norm if not norm_moe
        action_starts=None,
        action_ends=None,
        expert_segments=None,
        two_expert_layout: TwoExpertLayout = None,
        use_selective_recompute=False,
    ):
        """
        MoE-aware LayerNorm with optional selective activation recomputation.

        Only activation math is recomputed. No GEMM is recomputed.
        Safe for FSDP (use_reentrant=False).
        """

        gate = None
        gate_mask = None

        # -------------------------
        # Case 1: norm_moe=True (expert-wise norm)
        # -------------------------
        if self.config.norm_moe:
            # ---------------------------------------------------------
            # Case 1A: mot_opt=True (segments assigned by fixed LLM/action layout)
            # ---------------------------------------------------------
            if self.config.mot_opt:
                new_hidden_states = torch.zeros_like(hidden_states)
                batch_size, seq_length = token_types.shape
                if two_expert_layout is None:
                    two_expert_layout = prepare_two_expert_layout(
                        token_types,
                        batch_size=batch_size,
                        seq_length=seq_length,
                        action_starts=action_starts,
                        action_ends=action_ends,
                        device=hidden_states.device,
                    )
                expert_segments = two_expert_layout.expert_segments

                for expert_idx, expert_norm in enumerate(norms):
                    start, end = expert_segments[expert_idx]
                    if start == end:
                        continue

                    dim_input = self.config.dim_inputs[expert_idx]
                    selected = hidden_states[start:end]  # [K, D]

                    # ====== reshape if adarms on flow expert ======
                    if self.config.use_adarms and expert_idx == 1:
                        action_horizon = _adarms_horizon(
                            self.config, adarms_conds[expert_idx]
                        )
                        selected = selected.view(
                            -1,
                            action_horizon,
                            selected.shape[-1],
                        )
                        input_slice = selected[:, :, :dim_input]
                        cond = adarms_conds[expert_idx]
                    else:
                        input_slice = selected[:, :dim_input]
                        cond = adarms_conds[expert_idx]

                    if use_selective_recompute:

                        def norm_chunk(t_x, t_cond, expert_norm=expert_norm):
                            if t_cond is None or (
                                isinstance(t_cond, torch.Tensor) and t_cond.numel() == 0
                            ):
                                out, _ = expert_norm(t_x)
                            else:
                                out, _ = expert_norm(t_x, t_cond)
                            return out

                        cond_for_cp = (
                            cond
                            if cond is not None
                            else torch.empty(0, device=input_slice.device)
                        )
                        processed = cp.checkpoint(
                            norm_chunk,
                            input_slice,
                            cond_for_cp,
                            use_reentrant=False,
                        )
                    else:
                        processed, gate = expert_norm(input_slice, cond)

                    # reshape back if needed
                    if self.config.use_adarms and expert_idx == 1:
                        processed = processed.view(-1, dim_input)

                    new_hidden_states[start:end, :dim_input] = processed.to(
                        hidden_states.dtype
                    )

                hidden_states = new_hidden_states

            # ---------------------------------------------------------
            # Case 1B: mot_opt=False (token-level mask)
            # ---------------------------------------------------------
            else:
                new_hidden_states = torch.zeros_like(hidden_states)
                B, S, D = hidden_states.shape

                for expert_idx, expert_norm in enumerate(norms):
                    mask = token_types == expert_idx
                    if mask.sum() == 0:
                        continue

                    dim_input = self.config.dim_inputs[expert_idx]
                    selected = hidden_states[mask]  # [K, D]

                    if self.config.use_adarms and expert_idx == 1:
                        action_horizon = _adarms_horizon(
                            self.config, adarms_conds[expert_idx]
                        )
                        gate_mask = mask
                        selected = selected.view(
                            -1,
                            action_horizon,
                            selected.shape[-1],
                        )
                        input_slice = selected[:, :, :dim_input]
                        cond = adarms_conds[expert_idx]
                    else:
                        input_slice = selected[:, :dim_input]
                        cond = adarms_conds[expert_idx]

                    if use_selective_recompute:

                        def norm_chunk(t_x, t_cond, expert_norm=expert_norm):
                            if t_cond is None or (
                                isinstance(t_cond, torch.Tensor) and t_cond.numel() == 0
                            ):
                                out, _ = expert_norm(t_x)
                            else:
                                out, _ = expert_norm(t_x, t_cond)
                            return out

                        cond_for_cp = (
                            cond
                            if cond is not None
                            else torch.empty(0, device=input_slice.device)
                        )

                        processed = cp.checkpoint(
                            norm_chunk,
                            input_slice,
                            cond_for_cp,
                            use_reentrant=False,
                        )
                    else:
                        processed, gate = expert_norm(input_slice, cond)

                    if self.config.use_adarms and expert_idx == 1:
                        processed = processed.view(-1, dim_input)

                    # scatter back
                    b_id, s_id = torch.where(mask)
                    new_hidden_states[b_id, s_id, :dim_input] = processed.to(
                        hidden_states.dtype
                    )

                hidden_states = new_hidden_states

        # -------------------------
        # Case 2: norm_moe=False (single LN)
        # -------------------------
        else:

            def norm_chunk_shared(t_x, dummy, norm_module=norm):
                out, _ = norm_module(t_x)
                return out

            if use_selective_recompute:
                dummy = torch.empty(0, device=hidden_states.device)
                hidden_states = cp.checkpoint(
                    norm_chunk_shared,
                    hidden_states,
                    dummy,
                    use_reentrant=False,
                )
            else:
                hidden_states, gate = norm(hidden_states)

        return hidden_states, gate, gate_mask

    def _gated_residual(
        self,
        x,
        y,
        gate,
        token_types=None,
        action_starts=None,
        action_ends=None,
        expert_segments=None,
        two_expert_layout: TwoExpertLayout = None,
    ):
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

        new_y = y.clone()
        if self.config.mot_opt:
            if two_expert_layout is None:
                if token_types is None:
                    raise ValueError(
                        "token_types or two_expert_layout must be provided for "
                        "mot_opt gated residual"
                    )
                batch_size, seq_length = token_types.shape
                two_expert_layout = prepare_two_expert_layout(
                    token_types,
                    batch_size=batch_size,
                    seq_length=seq_length,
                    action_starts=action_starts,
                    action_ends=action_ends,
                    device=y.device,
                )
            _, action_segment = two_expert_layout.expert_segments
            start, end = action_segment
            selected_y = y[start:end]
        else:
            if token_types is None:
                raise ValueError("token_types must be provided for gated residual")
            action_mask = token_types == 1
            selected_y = y[action_mask]

        # ours (align_cw): dynamic action horizon — use gate's horizon dim when the
        # gate is 3-D with horizon>1, else fall back to the static action_horizon_flow.
        action_horizon = (
            gate.shape[1]
            if isinstance(gate, torch.Tensor) and gate.dim() == 3 and gate.shape[1] > 1
            else self.config.action_horizon_flow
        )
        selected_y = selected_y.view(-1, action_horizon, selected_y.shape[-1])[
            :, :, : self.config.dim_inputs[1]
        ]
        selected_y = selected_y.to(torch.float32) * gate
        selected_y = selected_y.view(-1, self.config.dim_inputs[1]).to(new_y.dtype)
        if self.config.mot_opt:
            new_y[start:end, : self.config.dim_inputs[1]] = selected_y
        else:
            new_y[action_mask, : self.config.dim_inputs[1]] = selected_y

        return x + new_y

    def scatter_proprioception_embeddings(
        self, input_ids, inputs_embeds, proprioception, dataset_names, agent_pos_mask
    ):
        use_state_string_representation = getattr(
            self.config, "use_state_string_representation", False
        )
        if proprioception is not None and not use_state_string_representation:
            proprioception = proprioception.to(inputs_embeds.device).to(
                inputs_embeds.dtype
            )
            agent_pos_mask = agent_pos_mask.to(inputs_embeds.device).to(
                inputs_embeds.dtype
            )
            proprioception = self.action_preprocessor.proprioception_proj(
                proprioception,
                dataset_names,
                agent_pos_mask,
                use_history=proprioception.shape[1] > 1,
            )
            mask = input_ids == self.action_token_id_set["propri_token_id"]
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            proprioception_mask = mask_expanded.to(inputs_embeds.device)

            proprioception = proprioception.to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                proprioception_mask, proprioception
            )

        return inputs_embeds

    def scatter_flow_action_embeddings(
        self,
        input_ids,
        inputs_embeds,
        action_chunk,
        dataset_names,
        sample_time,
        dof_mask,
    ):
        if not self.config.use_flow_action_expert:
            return inputs_embeds, None, None
        adarms_cond, flow = None, None
        if action_chunk is not None:
            action_chunk = action_chunk.to(inputs_embeds.device)
            dof_mask = dof_mask.to(inputs_embeds.device)
            noisy_action_emb, flow, adarms_cond = self.action_preprocessor(
                action_chunk, dataset_names, sample_time, dof_mask
            )
            mask = input_ids == self.action_token_id_set["action_token_id"]
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            action_mask = mask_expanded.to(inputs_embeds.device)

            noisy_action_emb = noisy_action_emb.to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(action_mask, noisy_action_emb)

        return inputs_embeds, flow, adarms_cond

    @staticmethod
    def _update_position_ids(position_ids, moe_token_types, positional_masks):
        return update_position_ids(position_ids, moe_token_types, positional_masks)

    def _update_joint_attention_mask_2d(
        self, attention_mask, moe_token_types, positional_masks
    ):
        return update_joint_attention_mask_2d(
            attention_mask,
            moe_token_types,
            positional_masks,
            causal_action_attention_mask=self.config.causal_action_attention_mask,
        )

    def _update_joint_attention_flash_mask(
        self,
        attention_mask,
        moe_token_types,
        positional_masks,
        debug=False,
        batch_size=None,
        seq_len=None,
        device=None,
    ):
        return update_joint_attention_flash_mask(
            attention_mask,
            moe_token_types,
            positional_masks,
            causal_action_attention_mask=self.config.causal_action_attention_mask,
            debug=debug,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
        )


class ActionGenerationMixin(GenerationMixin):
    action_preprocessor: ActionProcessor

    def define_action_token_id(self):
        # Get the action token list through tokenizer_mixin; compatible with pure flow mode
        if self.processor is not None:
            action_token_list = []
            if self.tokenizer_mixin is not None:
                action_token_list = self.tokenizer_mixin.get_action_token_list(
                    self.processor
                )

            action_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                "<|action|>"
            )
            propri_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                "<|propri|>"
            )
            self.action_token_id_set = {
                "action_token_list": action_token_list,
                "propri_token_id": propri_token_id,
                "action_token_id": action_token_id,
            }

    def compute_loss(
        self,
        hidden_states,
        logits,
        input_ids=None,
        dataset_names=None,
        labels=None,
        action_chunk=None,
        dof_mask=None,
        flow=None,
        flow_loss_mask=None,
        _lm_loss_mask=None,
        action_hidden_states=None,
        loss_token_masks=None,
        return_loss_breakdown=False,
        **kwargs,
    ):
        if input_ids is not None:
            batch_size, seq_length = input_ids.shape

        loss = 0
        cross_entropy_loss, flow_loss = None, None
        ar_loss, scene_loss = None, None
        ce_token_losses, ce_target_labels, ce_valid_mask = None, None, None

        if dataset_names is not None:
            unique_datasets_name = list(set(dataset_names))
            _device = hidden_states.device
            _flow_channel_names = [
                f"{name}_flow"
                for name in unique_datasets_name
                if is_action_dataset_name(name)
            ]
            channel_loss_dict = {
                name: torch.tensor(0.0, device=_device)
                for name in unique_datasets_name + _flow_channel_names
            }
            channel_loss_count_dict = {
                name: torch.tensor(0, device=_device)
                for name in unique_datasets_name + _flow_channel_names
            }
        else:
            unique_datasets_name, channel_loss_dict, channel_loss_count_dict = (
                None,
                None,
                None,
            )

        if labels is not None:
            if _lm_loss_mask is not None:
                # ===== Optimized path: logits already gathered for loss tokens only =====
                # logits: [N_loss, V] or None, _lm_loss_mask: [B, S-1]
                if logits is not None:
                    shift_logits = logits.to(torch.float32)  # [N_loss, V]
                    shift_labels = labels[..., 1:].contiguous()
                    shift_labels_flat = shift_labels[_lm_loss_mask]  # [N_loss]
                    shift_labels_flat = shift_labels_flat.to(shift_logits.device)

                    _cross_entropy_loss = self.loss_fct(shift_logits, shift_labels_flat)
                    cross_entropy_loss = _cross_entropy_loss.mean()
                    ce_token_losses = _cross_entropy_loss
                    ce_target_labels = shift_labels_flat
                    ce_valid_mask = torch.ones_like(shift_labels_flat, dtype=torch.bool)

                    # compute channel loss
                    if unique_datasets_name is not None:
                        batch_idx = (
                            torch.arange(batch_size, device=_lm_loss_mask.device)
                            .unsqueeze(1)
                            .expand_as(_lm_loss_mask)
                        )
                        loss_batch_idx = batch_idx[_lm_loss_mask]  # [N_loss]
                        for dataset_name_i in unique_datasets_name:
                            ds_mask = torch.tensor(
                                [name == dataset_name_i for name in dataset_names],
                                device=_lm_loss_mask.device,
                                dtype=torch.bool,
                            )
                            tok_ds_mask = ds_mask[loss_batch_idx]
                            channel_loss_dict[dataset_name_i] = (
                                _cross_entropy_loss[tok_ds_mask].sum()
                                if tok_ds_mask.any()
                                else torch.tensor(0.0, device=shift_logits.device)
                            )
                            channel_loss_count_dict[dataset_name_i] += tok_ds_mask.sum()
                else:
                    cross_entropy_loss = torch.tensor(0.0, device=hidden_states.device)
            else:
                # ===== Original path (inference / no labels optimization) =====
                shift_logits = logits[..., :-1, :].contiguous().to(torch.float32)
                shift_labels = labels[..., 1:].contiguous()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                # Enable model parallelism
                shift_labels = shift_labels.to(shift_logits.device)
                non_ignored_mask = shift_labels != -100
                _cross_entropy_loss = self.loss_fct(shift_logits, shift_labels)
                cross_entropy_loss = (
                    _cross_entropy_loss[non_ignored_mask].mean()
                    if non_ignored_mask.any()
                    else torch.tensor(0.0, device=shift_logits.device)
                )
                ce_token_losses = _cross_entropy_loss
                ce_target_labels = shift_labels
                ce_valid_mask = non_ignored_mask

                # compute channel loss
                _cross_entropy_loss = _cross_entropy_loss.view(
                    batch_size, seq_length - 1
                )
                non_ignored_mask = non_ignored_mask.view(batch_size, seq_length - 1)
                if unique_datasets_name is not None:
                    for dataset_name_i in unique_datasets_name:
                        dataset_mask = torch.tensor(
                            [name == dataset_name_i for name in dataset_names],
                            device=logits.device,
                        )
                        combined_mask = dataset_mask.unsqueeze(1) & non_ignored_mask
                        channel_loss_dict[dataset_name_i] = (
                            _cross_entropy_loss[combined_mask].sum()
                            if combined_mask.any()
                            else torch.tensor(0.0, device=shift_logits.device)
                        )
                        channel_loss_count_dict[dataset_name_i] += combined_mask.sum()

            scene_loss_weight = getattr(self.config, "scene_loss_weight", None)
            if scene_loss_weight is None:
                ar_loss = cross_entropy_loss
                if not torch.isnan(cross_entropy_loss):
                    loss += cross_entropy_loss * self.config.ar_loss_weight
            else:
                zero = hidden_states.new_zeros(())
                if ce_token_losses is None:
                    ar_loss, scene_loss = zero, zero
                else:
                    explicit_ar = None
                    explicit_scene = None
                    if loss_token_masks is not None:
                        ar_positions = loss_token_masks.get("ar_loss_positions")
                        scene_positions = loss_token_masks.get("scene_loss_positions")
                        if ar_positions is not None and scene_positions is not None:
                            ar_positions = ar_positions[..., 1:].bool()
                            scene_positions = scene_positions[..., 1:].bool()
                            if _lm_loss_mask is not None:
                                explicit_ar = ar_positions[_lm_loss_mask]
                                explicit_scene = scene_positions[_lm_loss_mask]
                            else:
                                explicit_ar = ar_positions.reshape(-1)
                                explicit_scene = scene_positions.reshape(-1)
                            explicit_ar = explicit_ar.to(ce_token_losses.device)
                            explicit_scene = explicit_scene.to(ce_token_losses.device)
                    if explicit_scene is None:
                        scene_mask_builder = getattr(
                            self, "_scene_loss_target_mask", None
                        )
                        if scene_mask_builder is None:
                            raise ValueError(
                                "scene_loss_weight requires explicit loss masks "
                                "or _scene_loss_target_mask()"
                            )
                        scene_mask = scene_mask_builder(ce_target_labels).to(
                            ce_token_losses.device, dtype=torch.bool
                        )
                        scene_mask &= ce_valid_mask
                        ar_mask = ce_valid_mask & ~scene_mask
                    else:
                        scene_mask = explicit_scene
                        ar_mask = explicit_ar
                    branch_loss, ar_loss, scene_loss = reduce_isolated_branch_ce(
                        ce_token_losses,
                        ce_valid_mask,
                        ar_mask,
                        scene_mask,
                        ar_weight=self.config.ar_loss_weight,
                        scene_weight=float(scene_loss_weight),
                    )
                    if not torch.isnan(branch_loss):
                        loss += branch_loss

            # compute action token accuracy（computed uniformly through tokenizer_mixin）
            # if self.tokenizer_mixin is not None and self.action_mapper is not None:
            #     accuracy_dict = self.tokenizer_mixin.compute_accuracy(
            #         logits, labels, self.action_mapper, self.action_token_id_set
            #     )
            #     channel_loss_dict.update(accuracy_dict)

        if action_chunk is not None and flow is not None:
            action_mask = input_ids == self.action_token_id_set["action_token_id"]
            if action_mask.any():
                if action_hidden_states is None:  # qwen35 compatibility
                    action_hidden_states = hidden_states[action_mask].to(torch.float32)
                else:
                    action_hidden_states = action_hidden_states.reshape(
                        -1, action_hidden_states.shape[-1]
                    ).to(torch.float32)
                flow = flow.reshape(-1, flow.shape[-1])
                _flow_loss = self.action_preprocessor.flow_loss(
                    action_hidden_states, flow, action_chunk, dof_mask, flow_loss_mask
                )
                if isinstance(_flow_loss, torch.Tensor):
                    # Compute the valid-element mask as the intersection of dof_mask and flow_loss_mask
                    valid_mask = (
                        dof_mask.reshape(-1, dof_mask.shape[-1])
                        if dof_mask is not None
                        else None
                    )
                    if flow_loss_mask is not None:
                        flow_mask_expanded = (
                            flow_loss_mask.unsqueeze(-1)
                            .reshape(-1, 1)
                            .expand(-1, _flow_loss.shape[-1])
                        )
                        valid_mask = (
                            valid_mask * flow_mask_expanded
                            if valid_mask is not None
                            else flow_mask_expanded
                        )

                    dim_weights = _flow_action_dimension_weights(
                        self.config, _flow_loss
                    )
                    reduction_weights = valid_mask
                    if dim_weights is not None:
                        element_weights = dim_weights.view(1, -1).expand_as(_flow_loss)
                        _flow_loss = _flow_loss * element_weights
                        reduction_weights = (
                            element_weights * valid_mask
                            if valid_mask is not None
                            else element_weights
                        )

                    if reduction_weights is not None:
                        flow_loss = (
                            _flow_loss.sum() / reduction_weights.sum().clamp_min(1e-8)
                        )
                    else:
                        flow_loss = _flow_loss.mean()
                    loss += flow_loss * float(
                        getattr(self.config, "flow_loss_weight", 1.0)
                    )
                    _flow_loss = _flow_loss.view(
                        dof_mask.shape[0], dof_mask.shape[1], dof_mask.shape[2]
                    )

                    # compute flow channel loss
                    if unique_datasets_name is not None:
                        B, T, D = _flow_loss.shape
                        action_rows = torch.where(action_mask.any(dim=1))[0]
                        if int(action_rows.numel()) != B:
                            raise RuntimeError(
                                "Flow channel-loss row alignment mismatch: "
                                f"compact action rows={B}, rows with action tokens="
                                f"{action_rows.detach().cpu().tolist()}, "
                                f"full batch={len(dataset_names)}."
                            )
                        action_ds_names = [
                            dataset_names[int(row)]
                            for row in action_rows.detach().cpu().tolist()
                        ]
                        if reduction_weights is not None:
                            valid_mask_3d = reduction_weights.view(B, T, D)
                        else:
                            valid_mask_3d = torch.ones_like(
                                _flow_loss, dtype=torch.bool, device=_flow_loss.device
                            )
                        for dataset_name_i in unique_datasets_name:
                            ds_mask = torch.tensor(
                                [name == dataset_name_i for name in action_ds_names],
                                device=_flow_loss.device,
                                dtype=torch.bool,
                            )
                            if not ds_mask.any():
                                continue
                            flow_key = f"{dataset_name_i}_flow"
                            ds_mask_3d = ds_mask.view(-1, 1, 1).expand(B, T, D)
                            flow_loss_sum = (_flow_loss * ds_mask_3d).sum()
                            flow_count = (valid_mask_3d * ds_mask_3d).sum()
                            channel_loss_dict[flow_key] = (
                                channel_loss_dict[flow_key] + flow_loss_sum
                            )
                            channel_loss_count_dict[flow_key] = (
                                channel_loss_count_dict[flow_key] + flow_count
                            )

        # Mixed training can produce a rank-local all-Scene batch. Keep the
        # distributed metric-reduction call graph identical across ranks even
        # though this rank has no flow supervision.
        if (
            flow_loss is None
            and getattr(self.config, "flow_loss_weight", None) is not None
        ):
            flow_loss = hidden_states.new_zeros(())

        result = (
            loss,
            cross_entropy_loss,
            flow_loss,
            channel_loss_dict,
            channel_loss_count_dict,
        )
        if return_loss_breakdown:
            return result + ({"ar_loss": ar_loss, "scene_loss": scene_loss},)
        return result
