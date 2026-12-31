# WoRV-0 training demonstrations

The two releases cover 24,902 successful demonstrations from the robot training mixture. Each JSONL row follows one expert through an episode. The responses record what the expert inferred and how it moved the arm.

| Training set | Episodes | Control turns | Watch turns | Full download |
|---|---:|---:|---:|---:|
| [LIBERO](https://huggingface.co/datasets/worv-ai/WoRV-0-LIBERO) | 8,963 | 95,643 | 0 | 17.6 GB |
| [RoboMME](https://huggingface.co/datasets/worv-ai/WoRV-0-RoboMME) | 15,939 | 187,097 | 149,748 | 36.9 GB |

LIBERO also includes [20 Hz OSC_POSE actions](https://huggingface.co/datasets/worv-ai/WoRV-0-LIBERO#dense-actions). Each 10 Hz video step has a measured arm state and two consecutive commands. Flatten the pairs and slice to `success_step` for motion through first success or to `num_actions` for the full recording.

RoboMME includes [20 Hz joint targets](https://huggingface.co/datasets/worv-ai/WoRV-0-RoboMME#dense-actions) for the live portion of each episode. Use `action_valid` to exclude video-only slots and padding. PatternLock and RouteStick use seven joints. Other tasks also use the gripper.

## Inspect the text

Run from the repository root with [uv](https://docs.astral.sh/uv/). Download just the conversations to inspect the instructions, states and expert responses.

```bash
uv run --isolated --only-group data hf download worv-ai/WoRV-0-LIBERO rows/train.jsonl \
    --repo-type dataset --local-dir runs/LIBERO
uv run --isolated --only-group data python scripts/read_demo.py runs/LIBERO
```

## See what the expert saw

Download the videos and indices into the same directory. The [reader](../scripts/read_demo.py) prints the first control decision and saves the latest view from each camera as a PNG. Set `dataset=RoboMME` to try the other release.

```bash
dataset=LIBERO
uv run --isolated --only-group data hf download "worv-ai/WoRV-0-$dataset" \
    --repo-type dataset --local-dir "runs/$dataset"
uv run --isolated --only-group data python scripts/read_demo.py "runs/$dataset" \
    --row 0 --out "runs/$dataset-example"
```

Row 0 in LIBERO starts with the stove and moka pot task. In RoboMME it asks the robot to put two red cubes in a bin and press a button.

## Align a turn with its images

1. Look up the row’s `episode_index` in `brcd/episodes.arrow`. Its position in that table selects the episode in `RobotDataset.open("brcd")`.
2. The episode’s `start` and `length` select rows `[start, start + length)` in `steps.arrow`. Epishelf exposes this slice as episode-local streams. For each entry in `tick["obs"]`, find the step whose `k` equals the entry’s `obs` value. Neither ID is a positional offset.
3. Read that step from each stream in `row["cameras"]`. Keep the observations in order. RoboMME can show several frames per turn.

Keep the episode’s `system` prompt and `instruction` with the conversation. On a control turn, `state` includes feedback from the previous action and `out` ends in an Adaptive Keypose command. RoboMME also has `turn: "watch"` entries with video observations and no robot command. Preserve them as context when reconstructing the episode.
