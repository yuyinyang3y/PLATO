import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def resolve_normalizer_dataset_names(
    dataset_names,
    normalizer,
    batch_size,
    *,
    source="dataset_names",
    allow_skip_names=None,
):
    """Validate dataset names before indexing a normalizer ParameterDict.

    Use the normalization key supplied with each sample. Falling back to
    another dataset can silently change the action scale. Use ``allow_skip_names``
    only for rows without actions.
    """
    if dataset_names is None:
        raise KeyError(f"Missing {source}; cannot choose normalizer key.")

    if isinstance(dataset_names, str):
        names = [dataset_names]
    elif isinstance(dataset_names, (list, tuple)):
        names = [str(name) for name in dataset_names]
    else:
        raise TypeError(
            f"{source} must be a string or sequence of strings, got "
            f"{type(dataset_names).__name__}"
        )

    if len(names) != batch_size:
        raise ValueError(
            f"{source} count ({len(names)}) does not match batch size "
            f"({batch_size}). names={names}"
        )

    available = list(getattr(normalizer, "delta", {}).keys())
    if not available:
        raise KeyError("Normalizer has no registered dataset keys.")

    allowed_skip = set(allow_skip_names or ())
    missing = sorted(
        {name for name in names if name not in available and name not in allowed_skip}
    )
    if missing:
        raise KeyError(
            f"{source} contains keys not present in normalizer: {missing}. "
            f"available={available}"
        )

    return names


def _normalizer_dataset_name_list(dataset_names):
    if dataset_names is None:
        return []
    if isinstance(dataset_names, str):
        return [dataset_names]
    return list(dataset_names)


def _normalizer_width(normalizer, dataset_names):
    names = _normalizer_dataset_name_list(dataset_names)
    if not names:
        return None
    if any(name not in normalizer.delta for name in names):
        return None
    widths = [int(normalizer.delta[name].shape[0]) for name in names]
    if not widths or len(set(widths)) != 1:
        return None
    return widths[0]


def _has_uniform_virtual_tail_mask(dof_mask, width):
    if dof_mask is None:
        return False
    mask = dof_mask.reshape(-1, dof_mask.shape[-1]).bool()
    if mask.shape[-1] <= width:
        return False
    prefix_active = mask[:, :width].all(dim=1)
    tail_inactive = (~mask[:, width:]).all(dim=1)
    return bool((prefix_active & tail_inactive).all().item())


def normalize_data_with_virtual_tail(normalizer, values, dataset_names, dof_mask):
    """Normalize real prefix dims when model tensors include a virtual tail."""
    width = _normalizer_width(normalizer, dataset_names)
    if width is None or values.shape[-1] == width:
        return normalizer.normalize_data(values, dataset_names)
    if values.shape[-1] < width or not _has_uniform_virtual_tail_mask(dof_mask, width):
        return normalizer.normalize_data(values, dataset_names)

    out = values.clone()
    out[..., :width] = normalizer.normalize_data(values[..., :width], dataset_names)
    out[..., width:] = 0
    return out


def unnormalize_data_with_virtual_tail(normalizer, values, dataset_names, dof_mask):
    """Unnormalize real prefix dims when model tensors include a virtual tail."""
    width = _normalizer_width(normalizer, dataset_names)
    if width is None or values.shape[-1] == width:
        return normalizer.unnormalize_data(values, dataset_names, None)
    if values.shape[-1] < width or not _has_uniform_virtual_tail_mask(dof_mask, width):
        return normalizer.unnormalize_data(values, dataset_names, dof_mask)

    out = values.clone()
    out[..., :width] = normalizer.unnormalize_data(
        values[..., :width], dataset_names, None
    )
    out[..., width:] = 0
    return out


def print_rank_last(message):
    """If distributed is initialized, log only on last rank."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == (torch.distributed.get_world_size() - 1):
            logger.info(message)
    else:
        logger.info(message)


class Normalizer(nn.Module):
    @classmethod
    def from_vectors(cls, min_by_key, delta_by_key):
        """Build a Normalizer directly from precomputed per-dataset min/delta.

        ``min_by_key`` / ``delta_by_key`` are ``{dataset_name: 1-D array/tensor}``
        with matching keys. Used by :func:`create_normalizers_from_v2_stats` so
        the model-side normalizer carries the exact statistics the
        training pipeline used.
        """
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)

        instance.min = nn.ParameterDict()
        instance.delta = nn.ParameterDict()
        instance.min_key = "min"
        instance.delta_key = "delta"

        for name, vec in min_by_key.items():
            instance.min[name] = nn.Parameter(
                torch.as_tensor(vec, dtype=torch.float32), requires_grad=False
            )
        for name, vec in delta_by_key.items():
            instance.delta[name] = nn.Parameter(
                torch.as_tensor(vec, dtype=torch.float32), requires_grad=False
            )

        return instance

    def normalize_data(self, xs, dataset_names):
        new_xs = []
        dataset_names = [name for name in dataset_names if name != "x2_multimodal"]
        for x, dataset_name in zip(xs, dataset_names):
            x = (x - self.min[dataset_name]) / (self.delta[dataset_name])
            x = x * 2 - 1
            x = torch.clamp(x, -1, 1)
            new_xs.append(x)
        new_xs = torch.stack(new_xs)
        return new_xs

    def unnormalize_data(self, xs, dataset_names, dof_mask=None):
        new_xs = []
        dataset_names = [name for name in dataset_names if name != "x2_multimodal"]
        dof_mask = dof_mask if dof_mask is not None else [None] * len(xs)
        for x, dataset_name, mask in zip(xs, dataset_names, dof_mask):
            x = (x + 1) / 2
            if mask is not None:
                mask = mask[0].bool()
                action_space_delta = self.delta[dataset_name][mask]
                action_space_min = self.min[dataset_name][mask]
            else:
                action_space_delta = self.delta[dataset_name]
                action_space_min = self.min[dataset_name]
            x = x * action_space_delta + action_space_min
            new_xs.append(x)
        new_xs = torch.stack(new_xs)
        return new_xs
