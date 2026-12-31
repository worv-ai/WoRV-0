"""Show the first control decision in a WoRV-0 demonstration."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
from epishelf import RobotDataset
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--row", type=int, default=0, help="Zero-based JSONL row")
    parser.add_argument("--out", type=Path, help="Also save one PNG per camera")
    args = parser.parse_args()
    if args.row < 0:
        parser.error("--row must be nonnegative")
    with (args.dataset / "rows/train.jsonl").open() as f:
        line = next(islice(f, args.row, None), None)
    if not line:
        parser.error("Row outside the dataset")
    row = json.loads(line)
    tick = next(t for t in row["ticks"] if "act: ak4" in t["out"])
    print(row["instruction"], tick["state"], tick["out"], sep="\n")
    if args.out is None:
        return

    root = args.dataset / "brcd"
    if not root.exists():
        root = args.dataset / "frames"  # Earlier releases
    # Both episode IDs and source frame IDs can have gaps.
    table = pa.ipc.open_stream(str(root / "episodes.arrow")).read_all()
    position = table["episode_index"].to_pylist().index(row["episode_index"])
    episode = RobotDataset.open(str(root))[position]
    indices = episode.streams["k"]
    keys = np.asarray(indices.read_many(range(indices.length))).reshape(-1)
    (step,) = np.flatnonzero(keys == tick["obs"][-1]["obs"])
    if "action" in episode.streams:
        pair = episode.streams["action"].read_many([int(step)])[0]
        if "action_valid" in episode.streams:
            valid = episode.streams["action_valid"].read_many([int(step)])[0]
            dim = table["action_dim"][position].as_py()
            print("Joint targets at this observation:", pair[valid, :dim])
        else:
            left = table["num_actions"][position].as_py() - int(keys[step])
            print("OSC_POSE at this observation:", pair[:left])
    args.out.mkdir(parents=True, exist_ok=True)
    for camera in row["cameras"]:
        rgb = episode.streams[camera].read_many([int(step)])[0]
        Image.fromarray(rgb).save(args.out / f"{camera}.png")


if __name__ == "__main__":
    main()
