"""Run one public layout in the Mind2Act World simulator environment."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--asset-root", required=True, type=Path)
    ap.add_argument("--urdf", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--server", default="ws://127.0.0.1:8000")
    ap.add_argument(
        "--capture-subframes",
        type=int,
        choices=(1, 2),
        default=2,
        help="RTX subframes per capture (upstream 2, report 1)",
    )
    ap.add_argument("--require-success", action="store_true", help="Fail the check if the policy fails the task")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        ap.error("Mind2Act World requires ffmpeg on PATH for camera recording.")
    spec, root, urdf = [f.resolve(strict=True) for f in (args.spec, args.asset_root, args.urdf)]
    if any(len(str(x).split()) != 1 for x in (spec, root)):
        ap.error("Use paths without spaces for the spec and asset root")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "layouts.txt").write_text(f"{spec} {root}\n")
    policy = {
        "urdf": str(urdf),
        "image_size": {"head": [640, 480], "left_wrist": [320, 224], "right_wrist": [320, 224]},
        "format": "shared-v2",
        "codec": "ak4",
        "d_max_s": 1.0,
        "lines": "unified",
        "log": "policy_log.jsonl",
        "v_hold": 0.45,
    }
    (out / "policy.json").write_text(json.dumps(policy, indent=2))
    config = {
        "server": {"url": args.server, "timeout": 1200},
        "output_dir": str(out / "records"),
        "benchmarks": [
            {
                "benchmark": "worv0.mind2act.benchmark:Mind2ActBenchmark",
                "episodes_per_task": 1,
                "params": {
                    "layouts": str(out / "layouts.txt"),
                    "adapter_config": str(out / "policy.json"),
                    "output_root": str(out),
                    "gpu": args.gpu,
                    "capture_subframes": args.capture_subframes,
                },
            }
        ],
    }
    cfg = out / "eval.yaml"
    cfg.write_text(json.dumps(config, indent=2))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from vla_eval.cli.main import main; main()",
            "run",
            "-c",
            str(cfg),
            "--no-docker",
            "-y",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    check_result(out, args.capture_subframes, args.require_success)


def check_result(out, capture_subframes, require_success):
    results = list(out.glob("*/episode-*/result.json"))
    if len(results) != 1:
        raise SystemExit(f"Expected one layout result, found {len(results)}. Check the simulator log and {out}.")
    result = results[0]
    data = json.loads(result.read_text())
    if not data["infra_valid"] or not data["model_tested"] or data.get("error"):
        raise SystemExit(f"Invalid episode. Inspect {result}")
    receipt = json.loads(result.with_name("runtime-receipt.json").read_text())
    if receipt["capture_subframes"] != capture_subframes:
        raise SystemExit(f"Unexpected renderer settings. Inspect {result.parent}")
    turns = [json.loads(line) for line in result.with_name("policy_log.jsonl").read_text().splitlines()]
    parsed = sum(t["parsed"] for t in turns)
    if not parsed:
        raise SystemExit(f"No valid commands. Inspect {result.parent}")
    success = (data.get("score_components") or {}).get("success")
    if success is None:
        success = data["score"] == 100
    print(f"{len(turns)} model calls, {parsed} parsed, {capture_subframes} RTX subframes per capture")
    print({k: data[k] for k in ["instance_id", "termination", "ticks", "score"]} | {"success": success})
    if require_success and not success:
        raise SystemExit(f"Task failed. Inspect {result}")


if __name__ == "__main__":
    main()
