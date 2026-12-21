"""Env-adapter IO helpers for single-arm LIBERO tasks.

Env code extracts a compact ndarray payload from raw LIBERO observations.
Adapters then build proprioception, masks, and 7-dof right-arm action chunks
from that payload. This module intentionally depends only on NumPy so adapter
processes can import it without importing robosuite or LIBERO.
"""

from __future__ import annotations

import math

import numpy as np


_AUXILIARY_DOF_KEYS = frozenset(
    ("head_actions", "height", "velocity_decomposed", "action_padding")
)


def _bare_key(key: str) -> str:
    for prefix in ("follow_", "master_"):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


# ============================================================
# LIBERO raw observation decoding helpers.
# ============================================================


def _get_libero_image(obs: dict) -> np.ndarray:
    """Return the third-person camera image, rotated to match preprocessing."""
    return obs["agentview_image"][::-1, ::-1]


def _get_libero_wrist_image(obs: dict) -> np.ndarray:
    """Return the wrist camera image, rotated to match preprocessing."""
    return obs["robot0_eye_in_hand_image"][::-1, ::-1]


def _quat2axisangle(quat) -> np.ndarray:
    """Convert an xyzw quaternion to a 3D axis-angle vector."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


# ============================================================
# Env-side to adapter-side observation encoding.
# ============================================================


def encode_raw_obs(raw_obs: dict) -> dict:
    """Extract the minimal ndarray payload from a raw LIBERO observation.

    The payload contains three 1-D state arrays and two rotated image arrays.
    """
    if "agentview_image" not in raw_obs:
        raise KeyError(
            "agentview_image missing in raw_obs; render-skip may have returned "
            "a stale observation"
        )
    return {
        "eef_pos": np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32),
        "eef_axisangle": np.asarray(
            _quat2axisangle(raw_obs["robot0_eef_quat"]), dtype=np.float32
        ),
        "gripper": np.asarray(raw_obs["robot0_gripper_qpos"][0:1], dtype=np.float32),
        "face_view": _get_libero_image(raw_obs),
        "wrist_view": _get_libero_wrist_image(raw_obs),
    }


# ============================================================
# Adapter-side proprioception and mask construction.
# ============================================================
