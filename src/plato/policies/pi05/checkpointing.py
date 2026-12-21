from __future__ import annotations

from typing import Any, Callable

import torch.utils.checkpoint as _ckpt


def maybe_checkpoint(
    func: Callable[..., Any],
    *args: Any,
    enabled: bool = True,
    use_reentrant: bool = False,
    preserve_rng_state: bool = False,
    **kwargs: Any,
) -> Any:
    """Call ``func`` via ``torch.utils.checkpoint`` when ``enabled``, else direct.

    Args:
        func: The function to run (and recompute on backward when enabled).
        *args, **kwargs: Forwarded to ``func``.
        enabled: When False, calls ``func(*args, **kwargs)`` directly with no
            checkpointing — the activation stays in memory.
        use_reentrant: Defaults to False for nested FSDP2 modules.
        preserve_rng_state: Forwarded to ``torch.utils.checkpoint``. Default
            False — our forward paths have no RNG ops.

    Returns:
        Whatever ``func`` returns.
    """
    if not enabled:
        return func(*args, **kwargs)
    return _ckpt.checkpoint(
        func,
        *args,
        use_reentrant=use_reentrant,
        preserve_rng_state=preserve_rng_state,
        **kwargs,
    )
