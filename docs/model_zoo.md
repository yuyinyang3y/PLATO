# PLATO model zoo

All entries use the PLATO Python package. The checkpoint name identifies the directory to pass to the loader. Both 70k models serve as initializations. The seven downstream policies support direct action inference.

| Model | Step | Seed | Parent | Size (GB) | Recorded result |
|---|---:|---:|---|---:|---|
| `PLATO-Tokenizer` | 20944 | — | — | 3.76 | — |
| `WallOSS-2B-Action-70K` | 70000 | 10240 | — | 10.29 | — |
| `PLATO-WallOSS-2B-70K` | 70000 | 10240 | — | 10.43 | — |
| `WallOSS-2B-Action-RoboTwin` | 100000 | 10242 | WallOSS-2B-Action-70K | 10.43 | Clean/seen 4488/5000 (89.76%), randomized/unseen 4451/5000 (89.02%), combined 8939/10000 (89.39%). |
| `WallOSS-2B-Action-RoboCasa` | 20000 | 10240 | WallOSS-2B-Action-70K | 10.43 | RoboCasa Human-50, 584/1200 (48.67%). |
| `WallOSS-2B-Action-LIBERO` | 18612 | 10240 | WallOSS-2B-Action-70K | 10.43 | LIBERO-Plus, 8149/10030 (81.25%). |
| `PLATO-WallOSS-2B-RoboTwin` | 100000 | 10242 | PLATO-WallOSS-2B-70K | 10.43 | Clean/seen 4518/5000 (90.36%), randomized/unseen 4484/5000 (89.68%), combined 9002/10000 (90.02%). |
| `PLATO-WallOSS-2B-RoboCasa` | 20000 | 10240 | PLATO-WallOSS-2B-70K | 10.43 | RoboCasa Human-50, 660/1200 (55.00%). |
| `PLATO-WallOSS-2B-LIBERO` | 18612 | 10240 | PLATO-WallOSS-2B-70K | 10.43 | LIBERO-Plus, 8909/10030 (88.82%). |
| `PLATO-WallOSS-2B-LIBERO-Context` | 18612 | 10240 | PLATO-WallOSS-2B-70K | 10.43 | LIBERO-Plus, 9015/10030 (89.88%). |

## Compatibility

The two base vocabularies share the same first 248,084 entries. The 2,048 FAST IDs start at 248084 for the action base and 264471 for the PLATO base. All downstream models carry 266,519 entries. Use each checkpoint’s own processor. Models trained with PLATO supervision alone have no scene dependency at inference.

The released RoboTwin pair uses downstream training seed 10242 and evaluation seed 0. The [results table](../README.md#results) distinguishes these checkpoints from the runs in Table 1(b) of the paper. RoboCasa evaluation uses seed 195. LIBERO checkpoints are from epoch label 10. We report the original task counts in the results directory. These statistics describe historical experiments. Fresh training with a different data mixture, augmentation, batch size or optimizer can change performance.

## Evaluation results

All three evaluation scripts group results by checkpoint directory name, run ID and seed. The run ID covers policy weights, configuration, processor, normalization, benchmark, seed, episode count and simulator root when supplied. Context policies also include the tokenizer encoder, its configuration and VGGT weights. File hashing adds startup time. The evaluator prints the output directory and records its inputs in `run.json`.

Task subsets and shards share a run. Launch disjoint shards and keep the same shard layout when resuming. Existing records are checked before skipping a completed trial. Older outputs without run IDs are kept separate and are not used for automatic resume. Use a fresh `--output` after changing simulator code or assets in place. Run `python scripts/summarize_results.py eval_outputs` to report each run separately.
