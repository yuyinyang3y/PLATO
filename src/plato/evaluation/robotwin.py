from __future__ import annotations

import importlib
import logging
import os

import numpy as np
import yaml

from .robotwin_paths import prepare_robotwin_import_context
from .robotwin_utils import (
    _quat_wxyz_to_rot6d,
    _rot6d_to_quat_wxyz,
    encode_robotwin_obs,
)

logger = logging.getLogger(__name__)


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def _abs_if_relative(base_dir: str, path: str | None) -> str | None:
    if not path or os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))


def _patch_transforms3d_numpy2() -> None:
    """Make transforms3d 0.4.x work under NumPy 2.0.

    Its conversion funcs do ``np.array(x, dtype=float64, copy=False)``, which NumPy
    2.0 turns into a hard error whenever a copy is needed -- e.g. a float32 SAPIEN
    ``pose.q``. RoboTwin task ``check_success`` (e.g. move_can_pot's
    ``t3d.euler.quat2euler(self.can.get_pose().q)``) then raises ``ValueError:
    Unable to avoid copy``, which the expert-seed filter catches and treats as
    "unsolvable" -> all seeds rejected -> the task silently scores 0. Wrap the
    public conversion funcs so ndarray args are coerced to contiguous float64 first
    (then the inner ``copy=False`` never needs to copy). Idempotent.
    """
    import functools

    try:
        import transforms3d
    except ImportError:
        return

    for modname in ("euler", "quaternions", "axangles", "affines", "_gohlketransforms"):
        mod = getattr(transforms3d, modname, None)
        if mod is None:
            continue
        for fname in list(vars(mod)):
            fn = vars(mod)[fname]
            if (
                not callable(fn)
                or fname.startswith("_")
                or getattr(fn, "_np2patched", False)
                or getattr(fn, "__module__", "") != mod.__name__
            ):
                continue

            def _make(orig):
                @functools.wraps(orig)
                def wrapper(*args, **kwargs):
                    args = tuple(
                        np.ascontiguousarray(a, dtype=np.float64)
                        if isinstance(a, np.ndarray)
                        else a
                        for a in args
                    )
                    return orig(*args, **kwargs)

                wrapper._np2patched = True
                return wrapper

            setattr(mod, fname, _make(fn))


class RobotwinEnv:
    """RoboTwin (SAPIEN) eval env bound to one ``(task_name, task_config)``.

    Implements the chunk-level ``BaseEnv`` contract for the in-process driver:
    ``reset_episode`` opens a fresh SAPIEN scene (searching seeds for a stable,
    optionally expert-verified setup), and ``execute_chunk`` rolls out one
    predicted action chunk. Observation packing happens eagerly inside those two
    methods (``_encode_model_obs``), so the ``encode_observation`` classmethod
    hook is intentionally a no-op identity.
    """

    def __init__(self, cfg: object, worker_id: int) -> None:
        self._cfg = cfg
        self._robotwin_cfg = cfg.env.robotwin
        self._worker_id = worker_id
        self._task_name = self._robotwin_cfg.task_name
        self._task_config = self._robotwin_cfg.task_config
        self._control_mode = self._robotwin_cfg.control_mode
        self._robotwin_path = self._robotwin_cfg.robotwin_path or os.environ.get(
            "ROBOTWIN_PATH", ""
        )
        if not self._robotwin_path:
            raise ValueError("robotwin.robotwin_path or ROBOTWIN_PATH is required")
        if not self._task_name or not self._task_config:
            raise ValueError("robotwin.task_name and robotwin.task_config are required")

        self._set_env_flags()
        prepare_robotwin_import_context(self._robotwin_path)
        # Fix transforms3d-vs-NumPy2 so RoboTwin check_success (e.g. move_can_pot)
        # doesn't crash on float32 quaternions and get silently scored 0.
        _patch_transforms3d_numpy2()

        from envs import CONFIGS_PATH
        from envs.utils.create_actor import UnStableError

        try:
            from generate_episode_instructions import generate_episode_descriptions
        except ImportError:
            generate_episode_descriptions = None

        self._configs_path = CONFIGS_PATH
        self._unstable_error = UnStableError
        self._generate_episode_descriptions = generate_episode_descriptions
        self._task_args = self._load_task_args()
        self._env_args = self._build_env_args()
        self._task_env = self._build_task_env()
        self._episode_open = False
        self._seed_cursor = None

        self._state_data = None
        self._last_obs: dict | None = None
        self._instruction = self._task_name.replace("_", " ")
        self._task_desc = self._instruction

        # Optional complete-episode visualization. Capture the three native
        # RoboTwin RGB views after every executed simulator action.
        self._save_rollout_video = bool(self._robotwin_cfg.save_rollout_video)
        self._rollout_dir = self._robotwin_cfg.rollout_dir
        self._video_fps = int(self._robotwin_cfg.video_fps)
        if self._save_rollout_video:
            if not self._rollout_dir:
                raise ValueError(
                    "robotwin.rollout_dir is required when save_rollout_video=true"
                )
            if self._video_fps < 1:
                raise ValueError("robotwin.video_fps must be positive")
        self._episode_frames: list[np.ndarray] = []
        self._current_ep: tuple | None = None
        self._current_seed: int | None = None

    def reset_episode(self, ep_id: tuple) -> dict:
        """Open a fresh episode for ``ep_id = (task_name, task_config, ep_idx)``.

        Searches seeds from ``seed_base() + ep_idx`` for a stable setup (and, when
        expert filtering is on, an expert-solvable one), sets the instruction, and
        returns ``{"obs": bundle, "instruction": str, "task_desc": str}``.
        """
        task_name, task_config, ep_idx = ep_id
        if task_name != self._task_name or task_config != self._task_config:
            raise ValueError(
                f"env bound to {(self._task_name, self._task_config)}, got {ep_id}"
            )

        if self._episode_open:
            self._close_task_env()

        env_args = {k: v for k, v in self._env_args.items() if k != "seed"}
        max_tries = max(1, int(self._robotwin_cfg.max_seed_tries))
        # First episode of the task (cursor None, ep_idx 0) starts at the seed base;
        # every later episode continues from the carried-forward cursor so the seed
        # stream is contiguous and never revisits a rejected/used scene.
        if self._seed_cursor is not None:
            base_seed = self._seed_cursor
        else:
            base_seed = self._seed_base() + int(ep_idx)
        seed_cursor = base_seed
        last_error = None
        episode_info = None
        while seed_cursor < base_seed + max_tries:
            tries_left = base_seed + max_tries - seed_cursor
            try:
                seed, episode_info = self._resolve_seed_and_episode_info(
                    int(ep_idx), first_seed=seed_cursor, max_tries=tries_left
                )
            except Exception as e:
                raise RuntimeError(
                    f"Could not resolve a stable Robotwin episode for ep={ep_idx} "
                    f"from seed={seed_cursor} within {tries_left} seed tries"
                ) from e
            try:
                self._task_env.setup_demo(
                    now_ep_num=int(ep_idx), seed=seed, is_test=True, **env_args
                )
                break
            except Exception as e:
                last_error = e
                self._close_task_env()
                seed_cursor = seed + 1
        else:
            raise RuntimeError(
                f"Could not set up stable Robotwin eval episode for ep={ep_idx} "
                f"in {max_tries} seed tries; last error={last_error!r}"
            ) from last_error

        # carry forward: next episode continues from the seed after this success
        self._seed_cursor = seed + 1
        self._episode_open = True
        self._current_ep = tuple(ep_id)
        self._current_seed = int(seed)
        self._episode_frames = []
        self._instruction = self._resolve_instruction(episode_info, seed)
        self._task_env.set_instruction(instruction=self._instruction)

        raw_obs = self._task_env.get_obs()
        self._capture_video_frame(raw_obs)
        encoded_obs = self._encode_model_obs(raw_obs)
        return {
            "obs": encoded_obs,
            "instruction": self._instruction,
            "task_desc": self._task_name.replace("_", " "),
        }

    def execute_chunk(self, actions: np.ndarray) -> dict:
        """Roll out one predicted action chunk (up to ``replan_steps`` sim steps).

        Returns ``{"obs": bundle, "done": bool, "steps": int}``; ``done`` means
        the task succeeded during this chunk.
        """
        if self._state_data is None:
            raise RuntimeError("execute_chunk called before reset_episode")

        actions = np.asarray(actions, dtype=np.float32)
        while actions.ndim > 2 and actions.shape[0] == 1:
            actions = actions.squeeze(0)

        env_action_type = "ee"
        env_traj = self._absolute_commands(actions)
        replan_steps = max(1, int(self._robotwin_cfg.replan_steps))
        env_traj = env_traj[:replan_steps]

        steps = 0
        last_obs = None
        done = False
        for action in env_traj:
            self._task_env.take_action(
                np.asarray(action, dtype=np.float32),
                action_type=env_action_type,
            )
            steps += 1
            last_obs = self._task_env.get_obs()
            self._capture_video_frame(last_obs)
            if getattr(self._task_env, "eval_success", False):
                done = True
                break
            # Stop this chunk at the task-specific official limit. The returned
            # ``terminated`` flag tells the driver this is a completed failure,
            # whereas ``done`` remains reserved for task success.
            if self._task_env.take_action_cnt >= getattr(
                self._task_env, "step_lim", 99999
            ):
                break

        if last_obs is None:
            last_obs = self._task_env.get_obs()
        encoded_obs = self._encode_model_obs(last_obs)
        terminated = not done and self._task_env.take_action_cnt >= getattr(
            self._task_env, "step_lim", 99999
        )
        return {
            "obs": encoded_obs,
            "done": done,
            "terminated": terminated,
            "steps": steps,
        }

    def shutdown(self) -> None:
        self._close_task_env(clear_cache=False)
        self._episode_frames = []

    def finalize_episode(self, success: bool) -> None:
        if (
            not self._save_rollout_video
            or not self._episode_frames
            or self._current_ep is None
        ):
            return
        import imageio.v2 as imageio

        task_name, task_config, episode_idx = self._current_ep
        target_dir = os.path.join(
            os.path.abspath(self._rollout_dir), task_name, task_config
        )
        os.makedirs(target_dir, exist_ok=True)
        outcome = "SUCCESS" if success else "FAILURE"
        seed_suffix = (
            f"_seed{self._current_seed}" if self._current_seed is not None else ""
        )
        path = os.path.join(
            target_dir,
            f"episode_{int(episode_idx):03d}{seed_suffix}_{outcome}.mp4",
        )
        imageio.mimsave(
            path,
            self._episode_frames,
            fps=self._video_fps,
            quality=8,
            macro_block_size=1,
        )
        logger.info(
            "Saved complete RoboTwin rollout video (%s frames): %s",
            len(self._episode_frames),
            path,
        )
        self._episode_frames = []

    def _capture_video_frame(self, raw_obs: dict | None) -> None:
        if not self._save_rollout_video or raw_obs is None:
            return
        observation = raw_obs.get("observation", {})
        camera_names = ("head_camera", "left_camera", "right_camera")
        views = []
        for camera_name in camera_names:
            rgb = observation.get(camera_name, {}).get("rgb")
            if rgb is None:
                raise KeyError(
                    f"RoboTwin video capture requires observation.{camera_name}.rgb"
                )
            view = np.asarray(rgb)
            if np.issubdtype(view.dtype, np.floating):
                if view.size and float(np.nanmax(view)) <= 1.0:
                    view = view * 255.0
                view = np.clip(view, 0, 255)
            views.append(np.asarray(view, dtype=np.uint8))
        heights = {view.shape[0] for view in views}
        if len(heights) != 1:
            raise ValueError(
                "RoboTwin video camera height mismatch: "
                + ", ".join(str(view.shape) for view in views)
            )
        frame = np.concatenate(views, axis=1)
        self._episode_frames.append(frame.copy())

    def _set_env_flags(self) -> None:
        if self._robotwin_cfg.disable_topp:
            os.environ["ROBOTWIN_DISABLE_TOPP"] = "1"
        if self._robotwin_cfg.log_ee_plan:
            os.environ["ROBOTWIN_LOG_EE_PLAN"] = "1"
        if self._robotwin_cfg.log_ee_plan_fail_detail:
            os.environ["ROBOTWIN_LOG_EE_PLAN_FAIL_DETAIL"] = "1"
        if self._robotwin_cfg.log_action_debug:
            os.environ["ROBOTWIN_LOG_ACTION_DEBUG"] = "1"
            os.environ["ROBOTWIN_LOG_ACTION_DEBUG_STEPS"] = str(
                self._robotwin_cfg.log_action_debug_steps
            )

    def _build_task_env(self):
        envs_module = importlib.import_module(f"envs.{self._task_name}")
        env_class = getattr(envs_module, self._task_name)
        return env_class()

    def _load_task_args(self) -> dict:
        path = os.path.join(
            self._robotwin_path, "task_config", f"{self._task_config}.yml"
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Robotwin task config not found: {path}")
        return _load_yaml(path)

    def _build_env_args(self) -> dict:
        embodiment_type = self._task_args.get("embodiment")
        embodiment_config_path = os.path.join(
            self._configs_path, "_embodiment_config.yml"
        )
        embodiment_types = _load_yaml(embodiment_config_path)

        def get_embodiment_file(et):
            robot_file = embodiment_types[et]["file_path"]
            if robot_file is None:
                raise ValueError(f"No embodiment file for {et}")
            return robot_file

        if len(embodiment_type) == 1:
            left_file = right_file = get_embodiment_file(embodiment_type[0])
            dual_arm_embodied = True
        elif len(embodiment_type) == 3:
            left_file = get_embodiment_file(embodiment_type[0])
            right_file = get_embodiment_file(embodiment_type[1])
            dual_arm_embodied = False
        else:
            raise ValueError("embodiment items should be 1 or 3")

        left_embodiment = self._load_embodiment_config(left_file)
        right_embodiment = self._load_embodiment_config(right_file)
        left_base = os.path.normpath(os.path.join(self._robotwin_path, left_file))
        right_base = os.path.normpath(os.path.join(self._robotwin_path, right_file))
        for cfg, base in (
            (left_embodiment, left_base),
            (right_embodiment, right_base),
        ):
            cfg["urdf_path"] = _abs_if_relative(base, cfg.get("urdf_path"))
            cfg["srdf_path"] = _abs_if_relative(base, cfg.get("srdf_path"))

        planner_dir = self._robotwin_cfg.planner_yml_dir
        env_args = {
            "task_name": self._task_name,
            "task_config": self._task_config,
            "checkpoint_path": self._cfg.model.checkpoint_path,
            "control_mode": self._control_mode,
            "left_robot_file": os.path.abspath(planner_dir)
            if planner_dir
            else left_file,
            "right_robot_file": os.path.abspath(planner_dir)
            if planner_dir
            else right_file,
            "left_embodiment_config": left_embodiment,
            "right_embodiment_config": right_embodiment,
            "left_arm_dim": len(left_embodiment["arm_joints_name"][0]),
            "right_arm_dim": len(right_embodiment["arm_joints_name"][1]),
            "eval_mode": True,
            **self._task_args,
            "dual_arm_embodied": dual_arm_embodied,
        }
        if len(embodiment_type) == 3:
            env_args["embodiment_dis"] = embodiment_type[2]
        return env_args

    def _load_embodiment_config(self, robot_file: str) -> dict:
        path = os.path.join(self._robotwin_path, robot_file, "config.yml")
        return _load_yaml(path)

    def _seed_base(self) -> int:
        if self._robotwin_cfg.seed_base is not None:
            return int(self._robotwin_cfg.seed_base)
        # Give each env.seed a disjoint 100k-wide block (offset by 1 so seed=0
        # starts at 100000), matching RoboTwin's eval seed convention.
        return 100000 * (1 + int(self._cfg.env.seed))

    def _resolve_seed_and_episode_info(
        self,
        ep_idx: int,
        first_seed: int | None = None,
        max_tries: int | None = None,
    ) -> tuple[int, dict | None]:
        if first_seed is None:
            first_seed = self._seed_base() + ep_idx
        if max_tries is None:
            max_tries = max(1, int(self._robotwin_cfg.max_seed_tries))

        if self._robotwin_cfg.skip_expert_seed_filter:
            return int(first_seed), None

        env_args = {k: v for k, v in self._env_args.items() if k != "seed"}
        last_error = None
        for offset in range(max_tries):
            seed = first_seed + offset
            try:
                self._task_env.setup_demo(
                    now_ep_num=ep_idx, seed=seed, is_test=True, **env_args
                )
                episode_info = self._task_env.play_once()
                if self._task_env.plan_success and self._task_env.check_success():
                    return seed, episode_info
                logger.debug(
                    "ep=%s seed=%s rejected by expert filter (plan_success=%s)",
                    ep_idx,
                    seed,
                    self._task_env.plan_success,
                )
            except Exception as e:
                # Don't let a raising setup/play/check (e.g. a library version
                # bug) be silently treated as "seed unsolvable"; keep retrying
                # but log it, and chain the last one into the final RuntimeError.
                last_error = e
                logger.debug(
                    "ep=%s seed=%s raised during expert filter: %r", ep_idx, seed, e
                )
            finally:
                try:
                    self._task_env.close_env()
                except Exception as close_err:
                    logger.debug(
                        "ep=%s seed=%s close_env failed: %r", ep_idx, seed, close_err
                    )
        raise RuntimeError(
            f"Could not find a stable Robotwin episode for ep={ep_idx} in {max_tries} seed tries"
        ) from last_error

    def _resolve_instruction(self, episode_info: dict | None, seed: int) -> str:
        if self._generate_episode_descriptions is None:
            return self._task_name.replace("_", " ")
        episode_info_list = [episode_info["info"]] if episode_info else [{}]
        results = self._generate_episode_descriptions(
            self._task_name,
            episode_info_list,
            int(self._robotwin_cfg.num_episodes),
        )
        if results:
            if self._robotwin_cfg.instruction_type in results[0]:
                # Draw from a local RNG keyed on the scene seed so the chosen
                # instruction is a pure function of the episode (reproducible and
                # resume-stable), instead of consuming the process-global RNG
                # whose state depends on prior episodes / expert-replay sims.
                rng = np.random.default_rng(int(seed))
                return str(rng.choice(results[0][self._robotwin_cfg.instruction_type]))
            # Don't silently feed the policy a degraded prompt: a missing
            # instruction_type biases the reported success rate, so make it loud.
            logger.warning(
                "instruction_type=%r missing from generated keys %s for task=%s; "
                "falling back to the task name as the instruction",
                self._robotwin_cfg.instruction_type,
                sorted(results[0]),
                self._task_name,
            )
        return self._task_name.replace("_", " ")

    def _encode_model_obs(self, raw_obs):
        obs = encode_robotwin_obs(raw_obs)
        arms = []
        for side in ("left", "right"):
            ee = np.asarray(obs["endpose"][side + "_endpose"])
            arms.extend(
                [
                    ee[:3],
                    _quat_wxyz_to_rot6d(ee[3:]),
                    [float(obs["endpose"][side + "_gripper"])],
                ]
            )
        self._state_data = np.concatenate(arms).astype(np.float32)
        images = dict(
            head=obs["face_view"],
            left_wrist=obs["left_wrist_view"],
            right_wrist=obs["right_wrist_view"],
        )
        return images, self._state_data

    def _absolute_commands(self, actions):
        from .robocasa import rotation_6d_rows_to_matrix

        result = []
        for i in (0, 10):
            state = self._state_data[i : i + 10]
            xyz = actions[:, i : i + 3] + state[:3]
            rotation = rotation_6d_rows_to_matrix(actions[:, i + 3 : i + 9])
            rotation = rotation @ rotation_6d_rows_to_matrix(state[None, 3:9])[0]
            quat = np.stack([_rot6d_to_quat_wxyz(r[:2].reshape(6)) for r in rotation])
            result.extend([xyz, quat, actions[:, i + 9 : i + 10]])
        return np.concatenate(result, axis=-1)

    def _close_task_env(self, clear_cache: bool = False) -> None:
        try:
            self._task_env.close_env(clear_cache=clear_cache)
        except TypeError:
            self._task_env.close_env()
        except Exception as e:
            logger.debug("close_env failed (best-effort teardown): %r", e)
        self._episode_open = False
