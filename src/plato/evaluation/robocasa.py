#!/usr/bin/env python3
"""Evaluate policies with delta actions in RoboCasa v0.2."""

from __future__ import annotations

import atexit
from collections import deque
import os
from pathlib import Path
import traceback
from typing import Any

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

ACTION_HORIZON = 32
OBS_ACTION_KEYS = (
    "follow_right_ee_cartesian_pos",
    "follow_right_ee_rotation_6D",
    "follow_right_gripper",
)
ACTIVE_ACTION_KEYS = (
    "master_right_ee_cartesian_pos",
    "master_right_ee_rotation_6D",
    "master_right_gripper",
)
ACTIVE_ACTION_DIM = 10
MAX_CAMERA_HORIZONTAL_DIFFERENCE = 15.0

ROBOCASA_TASK_MAX_STEPS = {
    "PnPCounterToCab": 500,
    "PnPCabToCounter": 500,
    "PnPCounterToSink": 700,
    "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600,
    "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500,
    "PnPStoveToCounter": 500,
    "OpenSingleDoor": 500,
    "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000,
    "CloseDoubleDoor": 700,
    "OpenDrawer": 500,
    "CloseDrawer": 500,
    "TurnOnStove": 500,
    "TurnOffStove": 500,
    "TurnOnSinkFaucet": 500,
    "TurnOffSinkFaucet": 500,
    "TurnSinkSpout": 500,
    "CoffeeSetupMug": 600,
    "CoffeeServeMug": 600,
    "CoffeePressButton": 300,
    "TurnOnMicrowave": 500,
    "TurnOffMicrowave": 500,
}
ROBOCASA_TASKS = tuple(ROBOCASA_TASK_MAX_STEPS)
ROBOCASA_SCENES = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))


class CorruptRoboCasaFrameError(RuntimeError):
    """Raised before a stale / striped framebuffer reaches the policy."""


class ARDecodeFailure(RuntimeError):
    """Raised when generated tokens cannot be decoded into a FAST chunk."""


def rotation_6d_rows_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Project the first-two-row 6D representation onto SO(3)."""

    values = np.asarray(rotation_6d, dtype=np.float64)
    if values.shape[-1] != 6:
        raise ValueError(f"expected [..., 6] rotation, got {values.shape}")
    flat = values.reshape(-1, 6)
    first = flat[:, :3]
    second = flat[:, 3:]
    first_norm = np.linalg.norm(first, axis=1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("predicted rotation has a degenerate first row")
    first = first / first_norm
    second = second - np.sum(first * second, axis=1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("predicted rotation has collinear 6D rows")
    second = second / second_norm
    third = np.cross(first, second)
    matrices = np.stack((first, second, third), axis=1)
    return matrices.reshape(values.shape[:-1] + (3, 3))


def quaternion_xyzw_to_rotation_6d(quaternion: np.ndarray) -> np.ndarray:
    matrix = Rotation.from_quat(np.asarray(quaternion, dtype=np.float64)).as_matrix()
    return matrix[:2].reshape(6).astype(np.float32)


def base_frame_eef_pose(raw_obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return the base-frame EEF body pose used by the converted dataset."""

    return (
        np.asarray(raw_obs["robot0_base_to_eef_pos"], dtype=np.float32),
        np.asarray(raw_obs["robot0_base_to_eef_quat"], dtype=np.float32),
    )


def gripper_qpos_to_state(gripper_qpos: np.ndarray) -> np.ndarray:
    """Match conversion: mean of the two signed Panda finger coordinates."""

    values = np.asarray(gripper_qpos, dtype=np.float32).reshape(-1)
    if values.size < 2:
        raise ValueError(f"expected two finger joints, got {values.shape}")
    return np.asarray([values[:2].mean()], dtype=np.float32)


def master_delta_to_osc(
    active_action: np.ndarray,
    *,
    env_action_dim: int,
    action_low: np.ndarray | None = None,
    action_high: np.ndarray | None = None,
) -> np.ndarray:
    """Convert direct normalized master OSC deltas to RoboCasa commands.

    No current-state subtraction/addition is performed.  The training label is
    already ``normalized delta_xyz + R(delta_rotvec)[:2] + gripper``.
    """

    active = np.asarray(active_action, dtype=np.float32)
    if active.ndim != 2 or active.shape[1] != ACTIVE_ACTION_DIM:
        raise ValueError(f"active action must be [H, 10], got {active.shape}")
    xyz = active[:, :3]
    rotation = rotation_6d_rows_to_matrix(active[:, 3:9])
    rotvec = Rotation.from_matrix(rotation).as_rotvec().astype(np.float32)
    gripper = active[:, 9:10]
    chunk = np.concatenate((xyz, rotvec, gripper), axis=-1)
    if env_action_dim == 12:
        stationary_base = np.tile(
            np.asarray([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32),
            (len(chunk), 1),
        )
        chunk = np.concatenate((chunk, stationary_base), axis=-1)
    elif env_action_dim != 7:
        raise ValueError(f"unsupported RoboCasa action_dim={env_action_dim}")
    if action_low is not None and action_high is not None:
        chunk = np.clip(chunk, np.asarray(action_low), np.asarray(action_high))
    return chunk


def validate_camera_frames(frames: dict[str, np.ndarray]) -> None:
    for name, frame in frames.items():
        values = np.asarray(frame)
        if values.ndim != 3 or values.shape[-1] != 3 or values.dtype != np.uint8:
            raise CorruptRoboCasaFrameError(
                f"{name} must be uint8 HxWx3, got {values.shape}/{values.dtype}"
            )
        horizontal_difference = float(
            np.abs(np.diff(values.astype(np.int16), axis=1)).mean()
        )
        if horizontal_difference > MAX_CAMERA_HORIZONTAL_DIFFERENCE:
            raise CorruptRoboCasaFrameError(
                f"{name} framebuffer is corrupt: horizontal difference "
                f"{horizontal_difference:.3f} > {MAX_CAMERA_HORIZONTAL_DIFFERENCE:.3f}"
            )


def release_mesa_egl_display() -> None:
    vendor = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "")
    if os.environ.get("MUJOCO_GL", "").lower() != "egl" or "50_mesa" not in vendor:
        return
    try:
        from robosuite.renderers.context import egl_context

        display = egl_context.EGL_DISPLAY
        if display is None:
            return
        atexit.unregister(egl_context.EGL.eglTerminate)
        egl_context.EGL.eglTerminate(display)
        egl_context.EGL.eglReleaseThread()
        egl_context.EGL_DISPLAY = None
    except (ImportError, AttributeError):
        return


def save_video(path: str | Path, frames: list[dict[str, np.ndarray]], fps: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(
                np.concatenate(
                    (
                        frame["face_view"],
                        frame["left_wrist_view"],
                        frame["right_wrist_view"],
                    ),
                    axis=1,
                )
            )


class RoboCasaEvaluator:
    def __init__(self, policy, seed):
        self.model = policy
        self.model_action_dim = 26
        self.action_mode = "flow"
        self.video_fps = 20
        self.seed = seed
        self.execute_steps = 32
        self.image_size = 224

    def prepare_model_observation(self, raw_obs, *args):
        xyz, quat = base_frame_eef_pose(raw_obs)
        grip = gripper_qpos_to_state(raw_obs["robot0_gripper_qpos"])
        state = np.concatenate((xyz, quaternion_xyzw_to_rotation_6d(quat), grip))
        frames = self.camera_frames(raw_obs)
        return dict(
            head=frames["face_view"],
            left_wrist=frames["left_wrist_view"],
            right_wrist=frames["right_wrist_view"],
        ), state

    def infer_action(self, observation, instruction):
        images, state = observation
        return self.model.predict_action(images, instruction, state)[0].cpu().numpy()

    @staticmethod
    def camera_frames(raw_obs: dict[str, Any]) -> dict[str, np.ndarray]:
        # Matches faceImg / leftImg / rightImg in the converted demonstrations.
        frames = {
            "face_view": raw_obs["robot0_eye_in_hand_image"][::-1].copy(),
            "left_wrist_view": raw_obs["robot0_agentview_left_image"][::-1].copy(),
            "right_wrist_view": raw_obs["robot0_agentview_right_image"][::-1].copy(),
        }
        validate_camera_frames(frames)
        return frames

    @classmethod
    def camera_frames_with_rerender(
        cls,
        env: Any,
        raw_obs: dict[str, Any],
        *,
        max_attempts: int = 5,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Retry a transient corrupt GPU readback without advancing the env."""

        if max_attempts < 1:
            raise ValueError("camera render max_attempts must be positive")
        for attempt in range(max_attempts):
            try:
                return raw_obs, cls.camera_frames(raw_obs)
            except CorruptRoboCasaFrameError:
                if attempt + 1 == max_attempts:
                    raise
                print(
                    f"[frame-renderer-reset] attempt={attempt + 1}/{max_attempts}",
                    flush=True,
                )
                cls.reset_offscreen_renderer(env)
                # Force only observation sensors to update after rebuilding the
                # FBO/GL context. Simulator time, robot state, action queue, and
                # success state remain unchanged.
                raw_obs = env._get_observations(force_update=True)
        raise AssertionError("unreachable")

    @staticmethod
    def reset_offscreen_renderer(env: Any) -> None:
        """Replace a poisoned offscreen GL context without resetting the sim."""

        from robosuite.utils.binding_utils import MjRenderContextOffscreen

        previous = env.sim._render_context_offscreen
        env.sim._render_context_offscreen = None
        del previous
        rebuilt = MjRenderContextOffscreen(
            env.sim,
            device_id=env.render_gpu_device_id,
        )
        # Match RobotEnv._reset_internal(). A freshly constructed context shows
        # both visual and collision geom groups by default; leaving collision
        # geoms enabled turns the observation red/green after recovery.
        rebuilt.vopt.geomgroup[0] = 1 if env.render_collision_mesh else 0
        rebuilt.vopt.geomgroup[1] = 1 if env.render_visual_mesh else 0

    def create_env(self, task: str, episode_idx: int):
        import robosuite
        from robosuite.controllers import load_composite_controller_config

        numpy_version = np.__version__
        try:
            np.__version__ = "1.23.5"
            import robocasa  # noqa: F401
        finally:
            np.__version__ = numpy_version

        scene = ROBOCASA_SCENES[(episode_idx // 10) % len(ROBOCASA_SCENES)]
        env_seed = self.seed * episode_idx * 256
        controller = load_composite_controller_config(robot="PandaOmron")
        return robosuite.make(
            env_name=task,
            robots="PandaMobile",
            controller_configs=controller,
            camera_names=[
                "robot0_agentview_left",
                "robot0_agentview_right",
                "robot0_eye_in_hand",
            ],
            camera_widths=self.image_size,
            camera_heights=self.image_size,
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=True,
            use_object_obs=True,
            use_camera_obs=True,
            camera_depths=False,
            seed=env_seed,
            obj_instance_split="B",
            generative_textures=None,
            randomize_cameras=False,
            layout_and_style_ids=(scene,),
            translucent_robot=False,
        )

    def run_episode(
        self,
        task: str,
        episode_idx: int,
        *,
        output_dir: Path,
        max_steps: int | None,
        save_rollout_video: bool,
    ) -> dict[str, Any]:
        env = None
        frames: list[dict[str, np.ndarray]] = []
        success = False
        episode_steps = 0
        model_queries = 0
        instruction = ""
        error: BaseException | None = None
        try:
            env = self.create_env(task, episode_idx)
            raw_obs = env.reset()
            instruction = str(env.get_ep_meta()["lang"])
            for _ in range(10):
                raw_obs, _, _, _ = env.step(np.zeros(env.action_dim, dtype=np.float32))
            raw_obs, rendered = self.camera_frames_with_rerender(env, raw_obs)
            frames.append(rendered)
            horizon = int(max_steps or ROBOCASA_TASK_MAX_STEPS[task])
            action_queue: deque[np.ndarray] = deque()
            while episode_steps < horizon:
                if not action_queue:
                    active = self.infer_action(
                        self.prepare_model_observation(
                            raw_obs, task, episode_idx, model_queries
                        ),
                        instruction,
                    )
                    chunk = master_delta_to_osc(
                        active,
                        env_action_dim=env.action_dim,
                        action_low=env.action_spec[0],
                        action_high=env.action_spec[1],
                    )
                    if len(chunk) != ACTION_HORIZON:
                        raise ValueError(
                            f"model returned horizon {len(chunk)}, expected 32"
                        )
                    action_queue.extend(chunk[: self.execute_steps])
                    model_queries += 1
                raw_obs, _, _, _ = env.step(action_queue.popleft())
                episode_steps += 1
                raw_obs, rendered = self.camera_frames_with_rerender(env, raw_obs)
                frames.append(rendered)
                if env._check_success():
                    success = True
                    break
        except Exception as exc:  # record a video and structured result first
            error = exc
            traceback.print_exc()
        finally:
            if env is not None:
                env.close()
            release_mesa_egl_display()

        video_path: Path | None = None
        if save_rollout_video and frames:
            status = "SUCCESS" if success else "ERROR" if error else "FAILURE"
            video_path = (
                output_dir / "videos" / task / f"episode_{episode_idx:03d}_{status}.mp4"
            )
            save_video(video_path, frames, self.video_fps)

        result: dict[str, Any] = {
            "task": task,
            "episode": episode_idx,
            "instruction": instruction,
            "success": success,
            "steps": episode_steps,
            "model_queries": model_queries,
            "action_mode": self.action_mode,
            "action_space": "master_delta",
            "model_action_dim": self.model_action_dim,
            "active_action_dim": ACTIVE_ACTION_DIM,
            "video": str(video_path) if video_path else None,
        }
        augmenter = getattr(self, "train_image_augmenter", None)
        if augmenter is not None:
            result["image_augmentation"] = {
                "enabled": True,
                "base_seed": augmenter.seed,
            }
        if isinstance(error, ARDecodeFailure):
            result["failure_type"] = type(error).__name__
            result["failure_reason"] = str(error)
        elif error is not None:
            result["error"] = f"{type(error).__name__}: {error}"
            result["error_type"] = type(error).__name__
        return result
