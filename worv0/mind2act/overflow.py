"""Mind2Act context after a token limit. Never read the output being predicted."""

import re

_F2_INSTRUCTION = (
    "Place one colored block in each slot, then press and release the confirmation button on the right. "
    "The brief feedback gives the number of correct positions. Infer the hidden permutation in as few attempts as possible."
)
_F2_ROW = re.compile(r"(?:^plan: arrange the blocks: | for row )([a-z]+(?: [a-z]+){2,4})[.]?$")
_F2_COLORS = {"red", "green", "blue", "yellow", "purple"}
_OUTCOMES = ("done", "not done", "failed: ", "aborted: ")


def _ends(results: list[str], plan: str) -> bool:
    """Check whether the transition closes the active plan."""
    if all(r == "done" or r.endswith(": done") for r in results):
        return True
    subtask = plan.removeprefix("plan: ").split(": ")[0]
    return any(r.startswith(_OUTCOMES) or (plan and r.split(": ")[0] == subtask) for r in results)


def window(row: dict, start: int, end: int, keep: int) -> dict:
    """Keep recent turns and carry older facts forward."""
    ticks = row["ticks"]
    if keep < 0 or not 0 <= start < end <= len(ticks):
        raise ValueError("invalid overflow window")
    if start == 0:
        return row if end == len(ticks) else row | {"ticks": ticks[:end]}
    first = max(0, start - keep)
    facts, plan = [], ""
    f2 = row.get("task") == "F2" or (not row.get("task") and row["instruction"] == _F2_INSTRUCTION)
    trial, slots = "", 0
    for i, tick in enumerate(ticks[:start]):
        for line in tick["out"].splitlines():
            if i < first and line.startswith("memory: "):
                facts.append(line)
            # A single placement can finish while the same permutation is still being tested.
            if f2:
                if line.startswith("memory: supply footprints left to right"):
                    slots = line.count("(")
                if line.startswith(("memory: submitted ", "see: count shown:", "transition: task done")):
                    trial, plan = "", ""
                elif line.startswith("plan: ") and (match := _F2_ROW.search(line)):
                    colors = match[1].split()
                    valid = len(set(colors)) == len(colors) and slots in (0, len(colors)) and set(colors) <= _F2_COLORS
                    trial = match[1] if i < first and valid else ""
            if line.startswith("transition: ") and _ends(line.removeprefix("transition: ").split(", "), plan):
                plan = ""
            if line.startswith("plan: "):
                plan = line if i < first else ""
    instruction = row["instruction"]
    if facts:
        instruction += "\nLong-term memory:\n" + "\n".join(facts)
    if trial and trial not in plan:
        instruction += "\nTrial target at window start (left to right): " + trial
    if plan:
        instruction += "\n" + plan
    # Overlapping responses already contributed to the previous window’s loss.
    history = [t | {"agrees": False, "target": None} for t in ticks[first:start]]
    return row | {"instruction": instruction, "ticks": history + ticks[start:end]}
