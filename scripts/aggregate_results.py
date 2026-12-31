#!/usr/bin/env python3
"""Score each RoboMME episode once. A retry replaces an error, which otherwise counts as failure."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

SUITES = {
    "Counting": ("BinFill", "PickXtimes", "SwingXtimes", "StopCube"),
    "Permanence": ("VideoUnmask", "VideoUnmaskSwap", "ButtonUnmask", "ButtonUnmaskSwap"),
    "Reference": ("PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder"),
    "Imitation": ("MoveCube", "InsertPeg", "PatternLock", "RouteStick"),
}


TASKS = tuple(t for members in SUITES.values() for t in members)


def read_results(dbs, expected_id=None, expected_keys=None):
    """Read one evaluation. A retry can replace an error, never another verdict."""
    scores = {}
    errors = set()
    run = expected_id
    benchmark = None
    for db in dbs:
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            meta = conn.execute("SELECT eval_id FROM run_metadata").fetchone()
            if not meta or not meta[0]:
                raise ValueError(f"missing run metadata in {db}")
            run = run or meta[0]
            if meta[0] != run:
                raise ValueError(f"mixed evaluations: expected {run}, found {meta[0]} in {db}")
            for eid, task, episode, status in conn.execute(
                "SELECT eval_id, task_name, episode_id, status FROM episode_results"
            ):
                # vla-eval appends the benchmark's safe name to the run ID.
                if not eid or not eid.startswith(run + "-") or (benchmark is not None and eid != benchmark):
                    raise ValueError(f"unexpected benchmark ID {eid} in {db}")
                benchmark = eid
                key = (task, episode)
                if task not in TASKS or not isinstance(episode, int) or not 0 <= episode < 50:
                    raise ValueError(f"invalid RoboMME episode {key}")
                if status == "error":
                    errors.add(key)
                elif status in ("success", "fail"):
                    ok = status == "success"
                    if key in scores and scores[key] != ok:
                        raise ValueError(f"conflicting outcomes for {key} in {db}")
                    scores[key] = ok
                else:
                    raise ValueError(f"unexpected status {status!r} for {key}")
    errors.difference_update(scores)
    keys = scores.keys() | errors
    if not keys:
        raise ValueError("no recorded episodes")
    if expected_keys is not None and keys != expected_keys:
        raise ValueError(
            f"episode mismatch: {len(expected_keys - keys)} missing, {len(keys - expected_keys)} unexpected"
        )
    return scores, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory searched recursively for recording-*.sqlite")
    ap.add_argument("--json", default=None, help="also write the table here")
    ap.add_argument("--expect-episodes", type=int, default=None, help="exit non-zero unless this many episodes ran")
    ap.add_argument("--eval-id")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--episodes", type=int)
    a = ap.parse_args()
    dbs = sorted(Path(a.root).rglob("recording-*.sqlite"))
    if not dbs:
        raise SystemExit(f"no recording-*.sqlite under {a.root}")
    selected = a.tasks.split(",") if a.tasks else TASKS
    expected = {(t, i) for t in selected for i in range(a.episodes)} if a.episodes is not None else None
    try:
        scored, errored = read_results(dbs, a.eval_id, expected)
    except (ValueError, sqlite3.Error) as exc:
        raise SystemExit(f"Cannot aggregate results: {exc}") from exc
    count = len(scored) + len(errored)
    if a.expect_episodes is not None and count != a.expect_episodes:
        raise SystemExit(f"expected {a.expect_episodes} episodes, got {count}")
    tasks = sorted({t for t, _ in [*scored, *errored]})
    rows = []
    for task in tasks:
        v = [ok for (t, _), ok in scored.items() if t == task]
        e = sum(1 for t, _ in errored if t == task)
        rows.append({"task": task, "episodes": len(v) + e, "success": sum(v), "error": e,
                     "success_rate": 100.0 * sum(v) / (len(v) + e) if v or e else 0.0})  # fmt: skip
    by = {r["task"]: r for r in rows}
    suites = {}
    for name, members in SUITES.items():
        got = [by[t] for t in members if t in by]
        n = sum(r["episodes"] for r in got)
        suites[name] = 100.0 * sum(r["success"] for r in got) / n if n else None
    total, succ = sum(r["episodes"] for r in rows), sum(r["success"] for r in rows)
    width = max(len(r["task"]) for r in rows)
    print(f"{'task':<{width}}  episodes  success  error    SR%")
    for r in rows:
        print(
            f"{r['task']:<{width}}  {r['episodes']:>8}  {r['success']:>7}  {r['error']:>5}  {r['success_rate']:5.1f}"
        )
    for name, sr in suites.items():
        print(f"{name:<{width}}  {'':>8}  {'':>7}  {'':>5}  " + ("    -" if sr is None else f"{sr:5.1f}"))
    overall = 100.0 * succ / total if total else 0.0
    print(f"{'All tasks':<{width}}  {total:>8}  {succ:>7}  {len(errored):>5}  {overall:5.2f}")
    if a.json:
        Path(a.json).write_text(
            json.dumps({"tasks": rows, "suites": suites, "success_rate": overall, "episodes": total, "success": succ,
                        "errors": len(errored), "databases": [str(d) for d in dbs]}, indent=2) + "\n"
        )  # fmt: skip


if __name__ == "__main__":
    main()
