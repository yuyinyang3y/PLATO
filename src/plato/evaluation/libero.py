"""LIBERO environment implementation.

The chunk-level API mirrors standard LIBERO rollout semantics:
- reset_episode enables rendering, sets initial state, and performs warmup steps.
- execute_chunk may skip intermediate image rendering but re-enables rendering
  before returning an observation.
"""

from __future__ import annotations

import gc
import logging
import os
from typing import Optional

import numpy as np

from .libero_sim import (
    create_libero_engine,
    find_image_observables,
    get_instruction,
    get_libero_dummy_action,
    get_task_suite,
    load_initial_states,
    pick_initial_state,
    resolve_task_info,
    set_render_enabled,
)


logger = logging.getLogger(__name__)


class LiberoEnv:
    def __init__(self, cfg: object, worker_id: int) -> None:
        self._cfg = cfg
        self._libero_cfg = cfg.env.libero
        self._worker_id = worker_id
        self._seed = cfg.env.seed
        self._task_suite_name = self._libero_cfg.task_suite_name
        self._libero_plus_root = self._libero_cfg.libero_plus_root

        if self._libero_plus_root:
            from .libero_plus import ensure_liberoplus_root

            ensure_liberoplus_root(
                self._libero_plus_root,
                config_dir=self._libero_cfg.libero_config_path,
            )

        # Task-suite metadata.
        self._task_suite = get_task_suite(self._task_suite_name)
        self._num_tasks = self._task_suite.n_tasks
        self._libero_plus_metadata = None
        if self._libero_plus_root:
            from .libero_plus import (
                load_liberoplus_metadata,
                validate_liberoplus_suite,
            )

            self._libero_plus_metadata = load_liberoplus_metadata(
                self._libero_plus_root, self._task_suite_name
            )
            validate_liberoplus_suite(
                self._task_suite,
                self._libero_plus_metadata,
                self._task_suite_name,
            )
        self._custom_initial_states = load_initial_states(
            self._libero_cfg.initial_states_path
        )

        # Robosuite engine, lazily rebuilt on task changes.
        self._libero_env = None
        self._current_task_id: Optional[int] = None
        self._rebuild_env_per_episode = self._libero_cfg.rebuild_env_per_episode

        # Render-skip state.
        self._skip_intermediate_render = self._libero_cfg.skip_intermediate_render
        self._force_render_task_ids = set(
            self._libero_cfg.force_render_task_indices or []
        )
        self._effective_skip_render = self._skip_intermediate_render
        self._image_obs: list = []
        self._chunk_granular_render_toggle = (
            self._libero_cfg.chunk_granular_render_toggle
        )
        self._render_enabled_state = False

        # Optional complete-episode visualization.
        self._save_rollout_video = bool(self._libero_cfg.save_rollout_video)
        self._rollout_dir = self._libero_cfg.rollout_dir
        self._video_fps = int(self._libero_cfg.video_fps)
        if self._save_rollout_video:
            if not self._rollout_dir:
                raise ValueError(
                    "libero.rollout_dir is required when save_rollout_video=true"
                )
            if self._video_fps < 1:
                raise ValueError("libero.video_fps must be positive")
        self._episode_frames: list[np.ndarray] = []

        # When enabled, save the observation and actions for each control chunk.
        self._bit_dump_dir = os.environ.get("WALLX_BIT_DUMP_DIR", "").strip() or None
        if self._bit_dump_dir:
            os.makedirs(self._bit_dump_dir, exist_ok=True)

        # Per-episode state consumed by execute_chunk.
        self._current_ep: Optional[tuple] = None
        self._current_task_desc: str = ""
        self._current_instruction: str = ""
        self._chunk_counter_in_ep: int = 0
        self._last_obs_for_dump: Optional[dict] = None

    # ---- BaseEnv API ----

    @classmethod
    def enumerate_episodes(cls, cfg: object) -> list[tuple]:
        libero_cfg = cfg.env.libero
        suite = libero_cfg.task_suite_name

        if libero_cfg.task_indices is not None:
            task_indices = [int(x) for x in libero_cfg.task_indices]
        else:
            ts = get_task_suite(suite)
            task_indices = list(range(ts.n_tasks))

        eps = []
        for tid in task_indices:
            for epi in range(libero_cfg.num_trials_per_task):
                eps.append((suite, tid, epi))
        return eps

    @classmethod
    def encode_observation(cls, raw_obs: dict) -> dict:
        from .libero_common import encode_raw_obs

        return encode_raw_obs(raw_obs)

    @classmethod
    def max_infer_rounds(cls, cfg: object) -> int:
        return cfg.env.libero.max_infer_times

    def reset_episode(self, ep_id: tuple) -> dict:
        suite, task_id, ep_idx = ep_id
        if suite != self._task_suite_name:
            raise ValueError(
                f"env bound to suite={self._task_suite_name}, got ep with suite={suite}"
            )

        need_rebuild = self._rebuild_env_per_episode or self._current_task_id != task_id
        if need_rebuild:
            self._rebuild_env(task_id)

        task_desc, default_states = self._resolve_task_info(task_id)
        init_state = pick_initial_state(
            self._libero_cfg.initial_states_path,
            self._custom_initial_states,
            task_desc,
            default_states,
            ep_idx,
        )

        if not need_rebuild:
            self._libero_env.reset()
        obs = self._libero_env.set_init_state(init_state)
        if obs is None:
            raise RuntimeError("set_init_state returned None")

        set_render_enabled(self._image_obs, True)
        self._render_enabled_state = True

        dummy_action = get_libero_dummy_action()
        for _ in range(10):
            obs, _, _, _ = self._libero_env.step(dummy_action)

        self._current_ep = (task_id, ep_idx)
        self._current_task_desc = task_desc
        self._current_instruction = self._instruction_for_task(task_id, task_desc)
        self._chunk_counter_in_ep = 0
        self._last_obs_for_dump = obs
        self._episode_frames = []
        self._capture_video_frame(obs)

        return {
            "obs": obs,
            "instruction": self._current_instruction,
            "task_desc": task_desc,
        }

    def execute_chunk(self, actions: np.ndarray) -> dict:
        actions = np.asarray(actions, dtype=np.float32)
        H = actions.shape[0]

        if self._bit_dump_dir and self._current_ep is not None:
            self._dump_chunk_npz(
                (self._task_suite_name, *self._current_ep),
                self._chunk_counter_in_ep,
                self._last_obs_for_dump or {},
                actions,
            )
        self._chunk_counter_in_ep += 1

        # Disable rendering at the chunk start when render-skip is enabled.
        if self._effective_skip_render and self._image_obs:
            if self._render_enabled_state:
                set_render_enabled(self._image_obs, False)
                self._render_enabled_state = False

        last_obs = None
        done = False
        steps = 0
        for step_idx in range(H):
            # Re-enable rendering before the final step to return a fresh image.
            if (
                self._effective_skip_render
                and self._image_obs
                and step_idx == H - 1
                and not self._render_enabled_state
            ):
                set_render_enabled(self._image_obs, True)
                self._render_enabled_state = True

            action = actions[step_idx].reshape(-1)
            obs, _, done_flag, _ = self._libero_env.step(action)
            last_obs = obs
            self._capture_video_frame(obs)
            steps += 1
            if bool(done_flag):
                done = True
                # Do not add an extra simulator step on early success; just make
                # sure future rendering is enabled.
                if (
                    self._effective_skip_render
                    and self._image_obs
                    and not self._render_enabled_state
                ):
                    set_render_enabled(self._image_obs, True)
                    self._render_enabled_state = True
                break

        self._last_obs_for_dump = last_obs
        return {"obs": last_obs, "done": done, "steps": steps}

    def shutdown(self) -> None:
        if self._libero_env is not None:
            try:
                self._libero_env.close()
            except Exception:
                pass
            self._libero_env = None
        self._episode_frames = []

    def finalize_episode(self, success: bool) -> None:
        if (
            not self._save_rollout_video
            or not self._episode_frames
            or self._current_ep is None
        ):
            return
        import imageio.v2 as imageio

        task_id, episode_idx = self._current_ep
        target_dir = os.path.join(
            os.path.abspath(self._rollout_dir),
            self._task_suite_name,
            f"task_{task_id:04d}",
        )
        os.makedirs(target_dir, exist_ok=True)
        outcome = "SUCCESS" if success else "FAILURE"
        path = os.path.join(target_dir, f"episode_{episode_idx:03d}_{outcome}.mp4")
        imageio.mimsave(
            path,
            self._episode_frames,
            fps=self._video_fps,
            quality=8,
            macro_block_size=1,
        )
        logger.info(
            "Saved complete rollout video (%s frames): %s",
            len(self._episode_frames),
            path,
        )
        self._episode_frames = []

    def _rebuild_env(self, task_id: int) -> None:
        if self._libero_env is not None:
            try:
                self._libero_env.close()
            except Exception:
                pass
            self._libero_env = None
            gc.collect()

        self._libero_env = create_libero_engine(
            task_id=task_id,
            task_suite_name=self._task_suite_name,
            resolution=256,
            seed=self._seed,
        )
        self._current_task_id = task_id
        self._image_obs = find_image_observables(self._libero_env)
        self._effective_skip_render = (
            self._skip_intermediate_render
            and task_id not in self._force_render_task_ids
            and not self._save_rollout_video
        )

    def _resolve_task_info(self, task_id: int):
        if not self._libero_plus_root:
            return resolve_task_info(self._task_suite, task_id)
        from .libero_plus import liberoplus_torch_load_compat

        with liberoplus_torch_load_compat():
            return resolve_task_info(self._task_suite, task_id)

    def _instruction_for_task(self, task_id: int, task_desc: str) -> str:
        if self._libero_plus_metadata is None:
            return get_instruction(task_desc)
        from .libero_plus import canonical_liberoplus_instruction

        return canonical_liberoplus_instruction(
            task_desc, self._libero_plus_metadata[task_id]
        )

    def _capture_video_frame(self, obs: dict | None) -> None:
        if not self._save_rollout_video or obs is None:
            return
        face = obs.get("agentview_image")
        wrist = obs.get("robot0_eye_in_hand_image")
        if face is None or wrist is None:
            raise KeyError(
                "Video capture requires agentview_image and robot0_eye_in_hand_image"
            )
        face = np.asarray(face)[::-1, ::-1]
        wrist = np.asarray(wrist)[::-1, ::-1]
        if face.shape[0] != wrist.shape[0]:
            raise ValueError(
                f"Video camera height mismatch: {face.shape} vs {wrist.shape}"
            )
        frame = np.concatenate([face, wrist], axis=1)
        self._episode_frames.append(np.asarray(frame, dtype=np.uint8).copy())

    def _dump_chunk_npz(
        self, ep_id, chunk_idx: int, raw_obs: dict, chunk_actions: np.ndarray
    ) -> None:
        _, task_id, ep_idx = ep_id
        path = os.path.join(
            self._bit_dump_dir, f"t{task_id}_ep{ep_idx}_c{chunk_idx}.npz"
        )
        fields = {"action_chunk": np.asarray(chunk_actions, dtype=np.float32)}
        for k in (
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "agentview_image",
            "robot0_eye_in_hand_image",
        ):
            v = raw_obs.get(k)
            if v is not None:
                fields[k] = np.asarray(v)
        np.savez_compressed(path, **fields)
