"""Explicit mappings from source vectors to the requested robot layout."""

import numpy as np
from scipy.spatial.transform import Rotation


def select(values, spec):
    x = np.asarray(values, dtype=np.float32)
    indices = spec.get("indices")
    if indices is not None:
        x = x[..., indices]
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite values in {spec['key']}")
    return x


def _matrix(rot, fmt):
    if fmt == "rotation_6d":
        a, b = np.split(rot, 2, axis=-1)

        def unit(x):
            norm = np.linalg.norm(x, axis=-1, keepdims=True)
            if (norm < 1e-7).any():
                raise ValueError("Degenerate 6D rotation")
            return x / norm

        a = unit(a)
        b = unit(b - (a * b).sum(-1, keepdims=True) * a)
        return np.stack([a, b, np.cross(a, b)], axis=-2)
    source = rot.reshape(-1, rot.shape[-1])
    converters = {
        "axis_angle": Rotation.from_rotvec,
        "quaternion_xyzw": Rotation.from_quat,
        "euler_xyz": lambda r: Rotation.from_euler("xyz", r),
    }
    return (
        converters[fmt](source)
        .as_matrix()
        .reshape(*rot.shape[:-1], 3, 3)
        .astype(np.float32)
    )


def eef(values, spec):
    """Return [..., arms, 10] with xyz, two rows of the rotation matrix, gripper."""
    fmt = spec.get("rotation", "rotation_6d")
    width = {"axis_angle": 7, "euler_xyz": 7, "quaternion_xyzw": 8, "rotation_6d": 10}[
        fmt
    ]
    if values.shape[-1] not in (width, 2 * width):
        raise ValueError(
            f"Expected one or two {width}D poses for {fmt}. Set indices in the dataset config."
        )
    a = values.reshape(*values.shape[:-1], -1, width)
    mat = _matrix(a[..., 3:-1], fmt)
    return np.concatenate(
        (a[..., :3], mat[..., :2, :].reshape(*a.shape[:-1], 6), a[..., -1:]), -1
    )


def policy_vectors(state, actions, state_cfg, action_cfg, layout):
    """Keep controller commands intact unless a conversion is explicitly requested."""
    state = select(state, state_cfg)
    actions = select(actions, action_cfg)
    if layout in ("libero", "pi05"):
        return state, actions
    if state_cfg.get("representation") == "absolute_eef":
        state = eef(state, state_cfg).reshape(-1)
    mode = action_cfg.get("representation", "native")
    if mode not in ("native", "absolute_eef", "relative_eef", "delta_eef"):
        raise ValueError(f"Unknown action representation {mode}")
    if mode != "native":
        cmd = eef(actions, action_cfg)
        if mode == "absolute_eef":
            if (
                layout not in ("robotwin", "pretrain")
                or state.size != cmd.shape[-2] * 10
            ):
                raise ValueError(
                    "Absolute targets require matching EEF state and a relative-action policy"
                )
            ref = state.reshape(-1, 10)
            cmd[..., :3] -= ref[..., :3]
            relative = _matrix(cmd[..., 3:9], "rotation_6d") @ _matrix(
                ref[..., 3:9], "rotation_6d"
            ).swapaxes(-2, -1)
            cmd[..., 3:9] = relative[..., :2, :].reshape(*cmd.shape[:-1], 6)
        elif mode == "delta_eef" and layout != "robocasa":
            raise ValueError("Use delta_eef with the RoboCasa controller layout")
        elif mode == "relative_eef" and layout == "robocasa":
            raise ValueError("RoboCasa requires direct controller deltas")
        actions = cmd.reshape(len(actions), -1)
    return state, actions


def dynamics_state(values, spec, bounds):
    """Map absolute end-effector measurements to masked left/right tokenizer slots."""
    raw = select(values, spec)
    if spec["representation"] == "normalized_20d":
        if raw.shape != (20,):
            raise ValueError("Expected normalized dual-arm state [20]")
        return raw, np.ones(20, dtype=bool)
    if spec["representation"] != "absolute_eef":
        raise ValueError(
            "Dynamics require absolute_eef or normalized_20d. Disable dynamics for joint-only data."
        )
    poses = eef(raw, spec)
    # Bounds refer to the selected source columns, before rotation conversion.
    lo, hi = (np.asarray(a, np.float32).reshape(len(poses), -1) for a in bounds)
    if lo.size != raw.size or hi.size != raw.size:
        raise ValueError("State normalization must match the selected input dimensions")
    ix = [0, 1, 2, -1]
    width = hi[:, ix] - lo[:, ix]
    if (width < 0).any() or not np.isfinite(width).all():
        raise ValueError("Invalid xyz/gripper normalization bounds")
    # A fixed coordinate, e.g. a stationary gripper, maps to the midpoint.
    scaled = 2 * (poses[:, ix] - lo[:, ix]) / np.where(width == 0, 1, width) - 1
    poses[:, ix] = np.where(width == 0, 0, np.clip(scaled, -1, 1))
    if len(poses) == 2:
        return poses.reshape(20), np.ones(20, dtype=bool)
    start = {"left": 0, "right": 10}[spec.get("arm", "right")]
    out = np.zeros(20, np.float32)
    mask = np.zeros(20, bool)
    out[start : start + 10] = poses[0]
    mask[start : start + 10] = True
    return out, mask
