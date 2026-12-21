"""Optimizer schedules indexed by completed updates, starting at step zero."""

import math


def learning_rate(cfg, group, peak, step):
    warmup = cfg["warmup"]
    length = cfg["schedule_steps"]
    if "stage" not in cfg:
        # Wall-X starts at peak/(warmup + 1), then decays to 10 percent.
        if step < warmup:
            return peak * (step + 1) / (warmup + 1)
        progress = min(1.0, (step - warmup) / max(1, length - warmup))
        return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) * 0.5)
    if cfg["stage"] == "stage2" and group in ("student_encoder", "dynamics_heads"):
        start = 1000 if group == "student_encoder" else 2000
        if step < start:
            return 0.0
        step -= start
        length -= start
        warmup = 0
    warmup = min(warmup, max(0, length - 1))
    if step < warmup:
        return peak * step / warmup
    progress = min(1.0, (step - warmup) / max(1, length - warmup))
    floor = cfg.get("min_lr", 1e-6 if cfg["stage"] == "stage1" else 1e-7)
    return max(floor, peak * 0.5 * (1 + math.cos(math.pi * progress)))


def adamw_groups(model, cfg):
    if cfg.get("stage") != "stage2":
        return [
            dict(
                params=[p for p in model.parameters() if p.requires_grad], lr=cfg["lr"]
            )
        ]
    return [
        dict(
            name=name, params=[p for p in module.parameters() if p.requires_grad], lr=lr
        )
        for name, module, lr in (
            ("quantizer", model.quantizer, cfg["lr"]),
            ("discrete_decoder", model.discrete_decoder, cfg.get("decoder_lr", 2e-5)),
            ("student_encoder", model.student_encoder, cfg.get("encoder_lr", 1e-6)),
            ("dynamics_heads", model.dynamics, cfg.get("dynamics_lr", 1e-4)),
        )
    ]
