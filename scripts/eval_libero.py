"""Run WoRV-0 on LIBERO or LIBERO-PRO."""

import argparse
import json
import sqlite3
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def planner_path():
    from vla_eval.dirs import assets_cache

    # The simulator uses CPython 3.11. Mount only the planner built for that ABI.
    release = version("toppra")
    root = assets_cache(f"worv0/toppra-{release}-cp311").resolve()
    if not (root / "toppra" / "__init__.py").is_file():
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--python-version",
                "3.11",
                "--only-binary",
                ":all:",
                "--target",
                str(root),
                "--no-deps",
                f"toppra=={release}",
            ],
            check=True,
        )
    return root / "toppra"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["spatial", "object", "goal", "10"], default="object")
    parser.add_argument("--perturbation", choices=["swap", "object", "lan", "task"])
    parser.add_argument("--task", type=int, choices=range(10), help="Task index (default: all ten)")
    parser.add_argument("--episodes", type=int, default=1, help="Initial states per task")
    parser.add_argument("--server", default="ws://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 50:
        parser.error("--episodes must be between 1 and 50")
    suite = f"libero_{args.suite}"
    if args.perturbation:
        suite += "_" + args.perturbation
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    toppra = planner_path()
    image = "libero-pro" if args.perturbation else "libero"
    adapter = "LiberoPro" if args.perturbation else "Libero"
    config = {
        "docker": {
            "image": f"ghcr.io/allenai/vla-evaluation-harness/{image}:0.11.0",
            "volumes": [f"{repo}/worv0:/opt/control/worv0:ro", f"{toppra}:/opt/control/toppra:ro"],
            "env": ["PYTHONPATH=/opt/control:/workspace/src", "MUJOCO_GL=osmesa", "PYOPENGL_PLATFORM=osmesa"],
        },
        "server": {"url": args.server, "timeout": 1200},
        "output_dir": str(out / "records"),
        "benchmarks": [
            {
                "benchmark": f"worv0.libero.benchmark:{adapter}",
                "subname": suite,
                "episodes_per_task": args.episodes,
                "params": {"suite": suite, "seed": 7, "num_steps_wait": 10, "task_id": args.task},
            }
        ],
    }
    cfg = out / "eval.yaml"
    cfg.write_text(json.dumps(config, indent=2))
    subprocess.run(
        [
            str(Path(sys.executable).with_name("vla-eval")),
            "run",
            "-c",
            str(cfg),
            "--render",
            "cpu",
            "--no-record-video",
            "-y",
        ],
        check=True,
    )
    records = []
    for path in (out / "records").rglob("recording-*.sqlite"):
        with sqlite3.connect(path) as db:
            records.extend(db.execute("SELECT task_name,episode_id,status FROM episode_results"))
    expected = args.episodes * (10 if args.task is None else 1)
    if (
        len(records) != expected
        or len({r[:2] for r in records}) != expected
        or any(s not in ("success", "fail") for _, _, s in records)
    ):
        raise SystemExit(f"Incomplete run. Inspect {out}/records.")
    print(f"{suite}: {sum(s == 'success' for _, _, s in records)}/{expected} successes")


if __name__ == "__main__":
    main()
