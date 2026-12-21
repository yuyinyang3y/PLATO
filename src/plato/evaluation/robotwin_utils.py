"""RoboTwin observation encoding and rotation helpers."""

import numpy as np
from typing import Dict, Any


def _normalize_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float32).reshape(-1)
    if quat_wxyz.shape[0] != 4:
        raise ValueError(f"Expected quaternion dim=4, got shape={quat_wxyz.shape}")

    norm = float(np.linalg.norm(quat_wxyz))
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return quat_wxyz / norm


def _quat_wxyz_to_euler_xyz(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_wxyz = _normalize_quat_wxyz(quat_wxyz)
    w, x, y, z = [float(v) for v in quat_wxyz]

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = np.copysign(np.pi / 2.0, sinp)
    else:
        pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw], dtype=np.float32)


def _quat_wxyz_to_rot6d(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_wxyz = _normalize_quat_wxyz(quat_wxyz)
    w, x, y, z = [float(v) for v in quat_wxyz]

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)

    return np.array([r00, r01, r02, r10, r11, r12], dtype=np.float32)


def _euler_xyz_to_quat_wxyz(euler_xyz: np.ndarray) -> np.ndarray:
    euler_xyz = np.asarray(euler_xyz, dtype=np.float32).reshape(-1)
    if euler_xyz.shape[0] != 3:
        raise ValueError(f"Expected euler dim=3, got shape={euler_xyz.shape}")

    roll, pitch, yaw = [float(v) for v in euler_xyz]
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)

    quat_wxyz = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float32,
    )
    return _normalize_quat_wxyz(quat_wxyz)


def _rot6d_to_quat_wxyz(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float32).reshape(-1)
    if rot6d.shape[0] != 6:
        raise ValueError(f"Expected rot6d dim=6, got shape={rot6d.shape}")

    r1 = rot6d[:3]
    r2 = rot6d[3:]
    r1_norm = float(np.linalg.norm(r1))
    if r1_norm < 1e-8:
        r1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        r1 = r1 / r1_norm

    # Gram-Schmidt to make the second row orthogonal to the first row.
    r2 = r2 - float(np.dot(r2, r1)) * r1
    r2_norm = float(np.linalg.norm(r2))
    if r2_norm < 1e-8:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        r2 = fallback - float(np.dot(fallback, r1)) * r1
        r2_norm = float(np.linalg.norm(r2))
        if r2_norm < 1e-8:
            r2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            r2 = r2 / r2_norm
    else:
        r2 = r2 / r2_norm

    r3 = np.cross(r1, r2)
    r3_norm = float(np.linalg.norm(r3))
    if r3_norm < 1e-8:
        r3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        r3 = r3 / r3_norm
    r2 = np.cross(r3, r1)
    r2 = r2 / (float(np.linalg.norm(r2)) + 1e-8)

    # Rotation matrix with rows [r1, r2, r3].
    m = np.stack([r1, r2, r3], axis=0).astype(np.float32)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-8)) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-8)) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-8)) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    return _normalize_quat_wxyz(np.array([w, x, y, z], dtype=np.float32))


def encode_robotwin_obs(observation: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert the raw RoboTwin observation into a unified dict format.
    """
    # --- 1. Image data (H, W, C) ---
    head_cam = observation["observation"]["head_camera"]["rgb"]
    left_cam = observation["observation"]["left_camera"]["rgb"]
    right_cam = observation["observation"]["right_camera"]["rgb"]

    obs = dict(
        face_view=head_cam,
        left_wrist_view=left_cam,
        right_wrist_view=right_cam,
    )

    # --- 2. Joint data ---
    # Assumed layout: [Left_Arm(6), L_Grip(1), Right_Arm(6), R_Grip(1)] -> Total 14
    if "joint_action" in observation:
        obs["agent_pos"] = observation["joint_action"]["vector"]

    # --- 3. End-effector pose (EE Pose) ---
    # Contains 'left_endpose', 'left_gripper', 'right_endpose', 'right_gripper'
    if "endpose" in observation:
        obs["endpose"] = observation["endpose"]
    else:
        obs["endpose"] = None

    return obs
