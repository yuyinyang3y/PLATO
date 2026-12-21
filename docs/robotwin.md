# RoboTwin 2.0

Install RoboTwin 2.0, SAPIEN, the AgileX assets, Vulkan drivers and CuRobo with the required CUDA toolchain. Supply the checkout root. The runner materializes portable CuRobo planner paths under the output directory. First use may compile CUDA kernels.

```bash
python scripts/evaluate_robotwin.py --checkpoint ../release/PLATO-WallOSS-2B-RoboTwin \
  --root /path/to/RoboTwin --setting all --seed 0 --episodes 100
```

Use `WallOSS-2B-Action-RoboTwin` for the paired control. Both policies were fine-tuned for 100k steps from their respective 70k initializations with downstream seed 10242. These runs differ from the pair reported in Table 1(b). Compare your evaluation with the [released checkpoint scores](../README.md#results). Use `configs/robotwin/{action_only,plato}.yaml` and the training commands in `docs/pretraining.md`.

Clean uses seen instructions and randomized uses unseen instructions. Each setting evaluates 50 tasks with 100 trials. Use expert filtering, an action horizon and execution length of 32, and a maximum of 100 chunks. Observations are head, left wrist and right wrist. Supply left and right hand poses as xyz, row 6D rotation and gripper. Convert relative positions and rotations into absolute end-effector commands before the simulator step.

For a quick check add `--setting clean --task adjust_bottle --episodes 1`. Use a fresh output directory for a different protocol. Use `--shards 2 --shard 0` and `--shards 2 --shard 1` in separate processes, each with a separate visible GPU. Repeating the same command skips completed episodes after [run validation](model_zoo.md#evaluation-results). Add `--save-video` to record rollouts. Summarize completed trials using `python scripts/summarize_results.py eval_outputs`.

## Training windows

Both Wall-OSS RoboTwin recipes keep the last observations of each episode. A short action chunk repeats its last available command to reach 32 steps. Padded commands participate in training. They never come from the next episode. This increases the share of terminal commands, especially in short episodes. Set `dataset.right_padding: false` in the dataset YAML to keep only complete chunks.

Choose the time convention that matches the source columns.

| What the action column stores | Dataset settings | First target for observation t |
|---|---|---|
| A LeRobot command already aligned to observation t | `action_offset: 0` (default) | The command in row t |
| An unshifted absolute end-effector pose recorded at each frame | `action_offset: 1`, with both state and action set to `absolute_eef` | The pose in row t+1, relative to the state at t |

The standard [RoboTwin mapping](../configs/datasets/robotwin.yaml) expects aligned relative commands. Keep offset 0 if your converter has already shifted the targets. To read unshifted absolute poses from a dataset, use a mapping such as the following. This example assumes left then right, with xyz, roll/pitch/yaw in radians and gripper per arm.

```yaml
dataset:
  format: lerobot
  cameras:
    head: observation.images.head
    left_wrist: observation.images.left_wrist
    right_wrist: observation.images.right_wrist
  state: {key: observation.state, representation: absolute_eef, rotation: euler_xyz}
  action: {key: action, representation: absolute_eef, rotation: euler_xyz}
  right_padding: true
  action_offset: 1
  language: {key: task}
```

With offset 1 the final observation has no later pose. The reference training processor fills a zero pose in the converted representation before subtracting the current position. The resulting target has negative current xyz, six zero rotation entries and a zero gripper value per arm. This convention applies only to that terminal training window. Always require a real frame when future RGB supervision is enabled.
