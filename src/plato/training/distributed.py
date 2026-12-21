"""Use the experiment-specific module ownership and sharding boundaries."""

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy


def dmuon_dedicate_mesh_args(mesh):
    names = tuple(mesh.mesh_dim_names or ())
    if "replicate" in names and "shard" in names:
        return mesh["shard"], {"replicate_mesh": mesh["replicate"]}
    if mesh.ndim != 1:
        raise ValueError("Expected a shard mesh or (replicate, shard)")
    return mesh, {}


def wrap_dmuon(net, world, cfg, backend):
    import dmuon

    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("shard",))
    if backend == "fsdp2":
        mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        )
        net.convert_to_fsdp(
            mesh=mesh, mp_policy=mp, reshard_after_forward=False, use_dmuon=True
        )
    elif backend == "pure":
        net.convert_to_dmuon(mesh=mesh, reshard_after_forward=False)
    else:
        raise ValueError(backend)
    return dmuon.Muon(
        net,
        lr=cfg["muon_lr"],
        adamw_lr=cfg["lr"],
        momentum=0.95,
        adamw_betas=(0.95, 0.95),
        weight_decay=0.0,
        adamw_weight_decay=1e-8,
        ns_steps=5,
    )


@torch.no_grad()
def clip_dmuon(net, optimizer, limit, backend):
    """Match Wall-X: separate symmetric shards and owner-managed gradients."""
    import torch.distributed as dist
    import dmuon
    from torch.distributed.tensor import DTensor

    regular = [
        p
        for p in net.parameters()
        if p.grad is not None and not hasattr(p, "_dedicated_owner_rank")
    ]
    for sharded in (True, False):
        group = [p for p in regular if isinstance(p, DTensor) == sharded]
        if group:
            torch.nn.utils.clip_grad_norm_(group, limit, error_if_nonfinite=True)
    dmuon.clip_grad_norm_(optimizer, limit)
    if backend == "pure":
        grads = {}
        for group in optimizer._adamw_group_dps.values():
            for dp in group:
                key = (
                    "_sharded_adamw_grad"
                    if getattr(dp, "_dmuon_route", None) == "sharded_adamw"
                    else "_reduced_grad"
                )
                grad = getattr(dp, key, None)
                if grad is not None:
                    grads[id(dp)] = grad
        total = torch.zeros((), device="cuda")
        for g in grads.values():
            total += g.float().square().sum()
        dist.all_reduce(total)
        if not total.isfinite():
            raise FloatingPointError("Non-finite DMuon gradients")
        scale = (limit / (total.sqrt() + 1e-6)).clamp(max=1.0)
        for g in grads.values():
            g.mul_(scale.to(g))
