# RoboCasa Human-50

Install RoboCasa v0.2, its compatible robosuite checkout, the scene assets, MuJoCo and an offscreen rendering backend. Use the matching Python environment. The reference installation uses MuJoCo 3.2.6. Set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` for headless NVIDIA rendering.

```bash
python scripts/evaluate_robocasa.py --checkpoint ../release/PLATO-WallOSS-2B-RoboCasa \
  --seed 195 --episodes 50
```

Swap to `WallOSS-2B-Action-RoboCasa` for the control. Select a single task with `--task CoffeePressButton --episodes 1`. The full protocol uses 24 tasks, 50 trials each, five layout/style pairs, 224-pixel images and 32-step chunks. Training used direct master-delta commands and no image augmentation. Use the 20k weights on the original 60k cosine schedule. See `configs/robocasa/` and `docs/pretraining.md`.

The three policy slots map to the eye-in-hand, agentview left and agentview right cameras in that order. The state uses the right end-effector position and rotation in the base frame and a scalar gripper state. Model commands use the right-arm 10-dimensional slot. The evaluator converts normalized delta rotations to OSC rotation vectors and keeps the base stationary.

Use `--shard`, `--shards`, `--save-video` and `--output` as in the RoboTwin guide. Evaluation resumes completed trials under the specified output root.
