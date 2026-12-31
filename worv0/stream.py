"""Build one growing chat per episode, preserving image order."""

from __future__ import annotations

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PIXELS = 224 * 224
ASSISTANT = "<|im_start|>assistant\n"
END = "<|im_end|>"


def clean(text: str) -> str:
    return text.strip()


def user_turn(instruction: str | None, obs: list[dict], state: str, tick: int, cameras) -> str:
    """Include the task only on the first tick."""
    lines = [f"Task: {instruction}"] if instruction is not None else []
    lines += [f"t={o['t']:.2f} " + " ".join(f"{cam} {IMAGE}" for cam in cameras) for o in obs]
    if state:
        lines.append(state)
    lines.append(f"Tick t={tick}.")
    return "<|im_start|>user\n" + "\n".join(lines) + f"{END}\n"


def stream_text(row: dict, upto: int | None = None) -> tuple[str, list[tuple[int, str]]]:
    """Serialize the chat and return its images in prompt order."""
    text = f"<|im_start|>system\n{row['system']}{END}\n"
    cameras = row["cameras"]
    imgs: list[tuple[int, str]] = []
    ticks = row["ticks"] if upto is None else row["ticks"][: upto + 1]
    for i, tk in enumerate(ticks):
        text += user_turn(row["instruction"] if i == 0 else None, tk["obs"], tk.get("state", ""), tk["tick"], cameras)
        imgs += [(o["obs"], cam) for o in tk["obs"] for cam in cameras]
        text += ASSISTANT
        if upto is None or i < upto:
            text += clean(tk["out"]) + f"{END}\n"
    return text, imgs
