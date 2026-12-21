"""Sharded, resumable local evaluation of the published Flow policies."""

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from .results import completed_trials, evaluation_run
from .tasks import ROBOTWIN


def rollout(policy, env, key, rounds, libero):
    episode = env.reset_episode(key)
    obs = episode["obs"]
    for _ in range(rounds):
        if libero:
            raw = env.encode_observation(obs)
            images = {"head": raw["face_view"], "right_wrist": raw["wrist_view"]}
            state = np.concatenate(
                [raw["eef_pos"], raw["eef_axisangle"], raw["gripper"]]
            )
        else:
            images, state = obs
        actions = policy.predict_action(images, episode["instruction"], state)
        result = env.execute_chunk(actions[0].cpu().numpy())
        obs = result["obs"]
        if result["done"] or result.get("terminated", False):
            break
    env.finalize_episode(bool(result["done"]))
    return bool(result["done"])


def main(benchmark):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", type=Path, help="Installed simulator checkout")
    parser.add_argument("--output", type=Path, default=Path("eval_outputs"))
    parser.add_argument(
        "--task", action="append", help="Task name or zero-based LIBERO task index"
    )
    parser.add_argument(
        "--setting", choices=["clean", "randomized", "all"], default="all"
    )
    parser.add_argument("--suite", default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--seed",
        type=int,
        default={"robotwin": 0, "robocasa": 195, "libero": 42}[benchmark],
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default={"robotwin": 100, "robocasa": 50, "libero": 1}[benchmark],
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--tokenizer")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.episodes < 1:
        parser.error("Invalid shard or trial count")
    if benchmark == "libero" and args.episodes != 1:
        parser.error("LIBERO-Plus uses one trial per benchmark instance")
    root = args.root.resolve() if args.root else None
    settings = {}
    if benchmark == "robotwin":
        from .robotwin import RobotwinEnv

        for mode, protocol in [("clean", "seen"), ("randomized", "unseen")]:
            if args.setting in ("all", mode):
                settings["demo_" + mode + "_agilex"] = (ROBOTWIN, protocol)
    elif benchmark == "robocasa":
        from .robocasa import ROBOCASA_TASKS, RoboCasaEvaluator

        settings["human50"] = (ROBOCASA_TASKS, None)
    else:
        from .libero import LiberoEnv
        from .libero_plus import LIBEROPLUS_EXPECTED_COUNTS

        for suite, count in LIBEROPLUS_EXPECTED_COUNTS.items():
            if args.suite in (suite, "all"):
                settings[suite] = (list(map(str, range(count))), None)
    jobs = [
        (s, t, v)
        for s, (tasks, v) in settings.items()
        for t in tasks
        if not args.task or t in args.task
    ]
    if not jobs:
        parser.error("No matching tasks")
    jobs = jobs[args.shard :: args.shards]
    print("Tasks/settings", len(jobs), "trials", len(jobs) * args.episodes)
    if args.dry_run or not jobs:
        return
    if benchmark in ("robotwin", "libero") and not root:
        parser.error("--root must locate your simulator checkout")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from .. import PLATOPolicy

    policy = PLATOPolicy.from_pretrained(
        args.checkpoint, device=args.device, tokenizer=args.tokenizer
    )
    if policy.info["benchmark"] != benchmark:
        parser.error("Use a matching downstream checkpoint")
    output, run_id = evaluation_run(policy, benchmark, args, root)
    print("Evaluation output", output, flush=True)
    if benchmark == "robocasa":
        casa = RoboCasaEvaluator(policy, args.seed)
    video = dict(
        save_rollout_video=args.save_video,
        rollout_dir=str(output / "videos"),
        video_fps=20,
    )
    env = None
    previous = None
    try:
        for setting, task, protocol in jobs:
            dest = output / setting / (task + ".jsonl")
            dest.parent.mkdir(parents=True, exist_ok=True)
            trial = dict(
                run_id=run_id,
                model=policy.info["name"],
                seed=args.seed,
                setting=setting,
                task=task,
            )
            done = completed_trials(dest, **trial, episodes=args.episodes)
            if all(i in done for i in range(args.episodes)):
                continue
            if benchmark == "robotwin":
                if env:
                    env.shutdown()
                planner_dir = output / f"planner_{args.shard}"
                planner_dir.mkdir(exist_ok=True)
                for template in Path(__file__).with_name("planners").glob("*.yml"):
                    (planner_dir / template.name).write_text(
                        template.read_text().replace("__ROBOTWIN_PATH__", str(root))
                    )
                rt = NS(
                    task_name=task,
                    task_config=setting,
                    control_mode="ee",
                    robotwin_path=str(root),
                    num_episodes=args.episodes,
                    disable_topp=True,
                    log_ee_plan=False,
                    log_ee_plan_fail_detail=False,
                    log_action_debug=False,
                    planner_yml_dir=str(planner_dir),
                    skip_expert_seed_filter=False,
                    max_seed_tries=100,
                    seed_base=None,
                    instruction_type=protocol,
                    replan_steps=32,
                    **video,
                )
                env = RobotwinEnv(
                    NS(
                        env=NS(robotwin=rt, seed=args.seed),
                        model=NS(checkpoint_path=str(policy.path)),
                    ),
                    0,
                )
            if benchmark == "libero" and previous != setting:
                if env:
                    env.shutdown()
                rounds = dict(
                    libero_10=52, libero_spatial=22, libero_object=28, libero_goal=30
                )[setting]
                lc = NS(
                    task_suite_name=setting,
                    libero_plus_root=str(root),
                    libero_config_path=str(output / "libero_config"),
                    initial_states_path="DEFAULT",
                    rebuild_env_per_episode=True,
                    skip_intermediate_render=False,
                    force_render_task_indices=[],
                    chunk_granular_render_toggle=False,
                    max_infer_times=rounds,
                    **video,
                )
                env = LiberoEnv(
                    NS(env=NS(libero=lc, seed=args.seed), model=NS(action_horizon=10)),
                    0,
                )
                previous = setting
            for i in range(args.episodes):
                if i in done:
                    if benchmark == "robotwin":
                        env._seed_cursor = done[i]["scene_seed"] + 1
                    continue
                row = dict(episode=i, **trial)
                if benchmark == "robocasa":
                    result = casa.run_episode(
                        task,
                        i,
                        output_dir=output,
                        max_steps=None,
                        save_rollout_video=args.save_video,
                    )
                    if result.get("error"):
                        raise RuntimeError(result["error"])
                    row["success"] = bool(result["success"])
                elif benchmark == "robotwin":
                    row["success"] = rollout(
                        policy, env, (task, setting, i), 100, False
                    )
                    row["scene_seed"] = env._current_seed
                else:
                    row["success"] = rollout(
                        policy, env, (setting, int(task), i), rounds, True
                    )
                    row["category"] = env._libero_plus_metadata[int(task)]["category"]
                print(row, flush=True)
                with dest.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
    finally:
        if env:
            env.shutdown()
