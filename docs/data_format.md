# Training with LeRobot

PLATO reads **LeRobotDataset v3.0** and **v2.1** directly from disk. The v2 reader also accepts the v2.0 LIBERO layout. Install the training extra with `python -m pip install -e '.[train]'`. Parquet is read with PyArrow and MP4 with PyAV. A separate LeRobot training stack is unnecessary.

For zero-shot encoding or reconstruction, pass your RGB images to the examples in the README. No dataset setup is needed.

## First check a dataset on CPU

Run the following from the repository root. Select a field mapping with `--dataset` and an objective with `--config`.

```bash
python scripts/benchmark_data.py \
  --dataset configs/datasets/libero.yaml --data-root /data/libero \
  --config configs/tokenizer/stage2.yaml --workers 2 --steps 32
```

The command checks the first batches, prints shapes and reports initialization time, first-batch time and steady-state windows/s. It does not instantiate a model. A window is one valid starting time in an episode. Use the same flags with the corresponding training script.

The local root contains `meta/info.json`, `data/`, metadata and optionally `videos/`. Use LeRobot's standard metadata and file paths. See the [LeRobotDataset v3.0 specification](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3). The loader supports image bytes inside Parquet, dataset-relative image paths and MP4 camera streams. It looks up the correct frame using the episode timestamp and per-camera video offset. For image-only v3 exports missing episode metadata, PLATO reads the episode index column to recover boundaries. Video shards require the episode metadata.

The `--data-root` argument overrides `dataset.root`. Relative YAML paths are resolved against the YAML directory. To download a dataset explicitly, omit the local root and set `dataset.repo_id` with an optional `revision`. Use a local path with `HF_HUB_OFFLINE=1` for offline training.

## What each recipe reads

| Recipe | Images | Additional inputs |
|---|---|---|
| Tokenizer Stage 1 | Current | None |
| Tokenizer Stage 2 | Current and future | Optional absolute EEF measurements at both times for FDM and IDM |
| Wall-OSS actions or current context | Current | State, instruction and action chunk |
| Wall-OSS future supervision | Current and t+32 | State, instruction and action chunk |
| π₀.₅ | Current, plus t+16 with scene supervision | State, instruction and 16 native actions. See [π₀.₅](pi05.md) for field mapping and normalization |

For ordinary aligned LeRobot commands, the reader takes actions from t through t+H−1. The three Wall-OSS LIBERO recipes use t+1 through t+H to match the original training trajectories. Override `dataset.action_offset` with 0 or 1 in the dataset mapping. Use 0 when your exporter already shifted commands. The offset affects only action indices and available window starts. Images, task and state remain anchored at t. The future offset is independent of H. Both count recorded frames. A 32-step action chunk with supervision at t+32 requires 33 recorded frames. The two [RoboTwin downstream recipes](robotwin.md#training-windows) repeat the last available command for short chunks. Other recipes drop incomplete windows. No window crosses episode boundaries.

Apply any static-frame filtering before exporting the dataset. The standard split is `train`. Set `split` or `episodes: [0, 5]` to select a subset.

## Choose a mapping

For a new robot, start with [the single-arm mapping](../configs/datasets/custom_single_arm.yaml) or [the dual-arm mapping](../configs/datasets/custom_dual_arm.yaml). Check the camera keys, pose representation and action convention before training.

| YAML in `configs/datasets/` | Camera and vector conventions |
|---|---|
| `libero.yaml` | Front and wrist images, first 7 entries of 7D or 8D state, native 7D action |
| `robotwin.yaml` | Head and two wrists, 20D absolute dual-arm state and 20D relative action |
| `robocasa.yaml` | Three views, 10D right-arm state and 10D master delta |
| `custom_single_arm.yaml` | Front and wrist, 7D EEF state and delta action in axis-angle form |
| `custom_dual_arm.yaml` | Three views, two 10D poses, absolute targets converted to relative commands |
| `rgb.yaml` | Head image only, dynamics disabled |
| `npz.yaml` | Pre-windowed NumPy samples |

Check the source feature names in `meta/info.json`. Mapping values may be a string or a list of aliases in priority order. Map cameras to the **physical role**, using the same names and conventions as the policy. For RoboCasa the existing benchmark slots are eye-in-hand, agentview left and agentview right, in this order. Image resolution may differ between cameras. Group tokenizer batches by camera layout and input aspect ratio.

```yaml
dataset:
  format: lerobot
  cameras:
    head: observation.images.front
    right_wrist: observation.images.wrist
  state:
    key: observation.state
    indices: [0, 1, 2, 3, 4, 5, 6]
    representation: absolute_eef
    rotation: axis_angle
    arm: right
    normalization: dataset
  action:
    key: action
    representation: delta_eef
    rotation: axis_angle
  language: {key: task}
  dynamics: true
  policy_layout: robocasa
  policy_normalization: estimate
  action_horizon: 16
  future_offset: 16
```

- **Language** uses a string column or resolves the standard `task_index` via `meta/tasks.parquet` or `meta/tasks.jsonl`.
- **Poses** use xyz, rotation and one gripper coordinate per arm, left before right. Use `indices` to select and reorder source columns. Rotation formats include `axis_angle`, `euler_xyz` in radians, `quaternion_xyzw` and `rotation_6d` (first two matrix rows). Preserve the source coordinate frame and units across state and action. LIBERO uses native controller coordinates.
- **Dynamics** require absolute EEF states. Single-arm measurements occupy the chosen arm slot in the canonical 20D vector. The other arm is masked. Use `normalization: dataset` for bounds from `meta/stats.json` or `meta/episodes_stats.jsonl`, or specify `normalization: {min: [...], max: [...]}` in selected input order. The rotation uses the 6D representation. Pre-normalized 20D measurements can use `representation: normalized_20d`. For joint-only data, provide forward kinematics via a custom factory or disable dynamics. Auto-detection leaves dynamics off until explicitly configured.
- **Actions** use `native` when the input is already in the policy convention. For dual arms, `absolute_eef` computes target minus current translation and target rotation times the inverse current rotation, using the state at the start of the chunk. `relative_eef` preserves existing relative targets. For the single-arm controller, `delta_eef` preserves controller deltas. Gripper values are passed through. No conversion from joint space is inferred.
- **Custom policies** reuse a supported 26D projection layout. Select `libero`, `robocasa` or `robotwin` with the appropriate active width. For `policy_normalization: estimate`, PLATO computes 0.1% and 99.9% quantiles from up to 32 windows per episode across up to 128 training episodes after conversion, without decoding video. Inspect these statistics for your robot. To supply your own, set a path to a JSON file matching the corresponding benchmark's normalization schema. Saved policies include their own statistics. The published benchmark recipes use fixed normalization files.

## Performance

Training uses a global permutation seeded by the sampler seed plus epoch. The sampler pads to a multiple of the rank count, distributes indices by stride and shuffles each rank’s slice with the same NumPy random stream. This matches the Wall-X full-window sampler given the same ordered window pool. The LeRobot policy loaders drop incomplete per-rank batches. All four π₀.₅ recipes reserve t+16 when choosing windows. The tokenizer accepts partial batches. A single LeRobot dataset does not reproduce multi-source balancing.

π₀.₅ uses eight persistent workers per rank, prefetch factor four and out-of-order delivery. Other recipes default to two workers and ordered delivery. Pass `--workers 0` for debugging, `--in-order` to preserve sampler order or `--shuffle-block 128` to group nearby frames and reduce video seeks. Block shuffling can increase the proportion of neighboring windows from one episode in each batch. The data benchmark uses the same loader defaults as training.

Add `--benchmark-warmup 4 --benchmark-steps 12` to a training command to run real optimizer steps and write `benchmark-rank0.json` under the output directory. Benchmark mode skips checkpoint writes. Metrics exclude model loading, codebook initialization, untimed steps and saving. Data wait is the fraction blocked fetching batches, including queue overhead. Use `--benchmark-start-step 5000` with Stage 2 to exercise the fully enabled objectives with a fresh optimizer. This selects a schedule position and does not restore a trained state.

## Legacy windows and custom PyTorch datasets

Without `--dataset`, a root with `meta/info.json` selects LeRobot. Other roots use one `.npz` per window. An explicit `--dataset-factory package.module:function` takes precedence. The factory takes a root and returns a map-style PyTorch Dataset. It supplies the following fields directly.

| Field | Shape / type |
|---|---|
| rgb, future_rgb | Current and optional future uint8 RGB arrays [V,H,W,3] |
| cameras, view_valid | Optional role names and boolean mask [V] |
| robot_state, future_robot_state | Normalized absolute [20] vectors, optional for dynamics |
| robot_state_mask, future_robot_state_mask | Validity masks [20] |
| horizon | Future offset in recorded frames |
| instruction | String |
| state, actions | Raw state [D], raw commands [H,D] in policy convention |
| mask, norm_key | Optional 26D policy mask and normalization key |

The default two-view order is head and right wrist. No training data is bundled.
