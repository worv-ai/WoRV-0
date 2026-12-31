"""Map control steps to observation frames, training rows and decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction


def _whole(x: Fraction, what: str) -> int:
    if x.denominator != 1 or x < 1:
        raise ValueError(f"{what} = {x}: must be a whole number >= 1")
    return int(x)


def _frac(x) -> Fraction:
    f = Fraction(x).limit_denominator(1000)
    if abs(float(f) - x) > 1e-9:  # a rate is a simple ratio; anything else would be silently rounded
        raise ValueError(f"{x!r} is not a ratio with a denominator up to 1000")
    return f


@dataclass(frozen=True)
class Rates:
    control_hz: int = 30
    obs_hz: float = 4
    decision_s: float = 1.0
    row_s: float = 1.0
    act_hz: int | None = None  # None: control_hz
    act_max_s: float | None = None  # None: an act commits one row
    obs_at_decision: bool = False
    decision_frames: bool = False

    def __post_init__(self):
        if self.act_hz is None:
            object.__setattr__(self, "act_hz", self.control_hz)
        for name in ("control_hz", "act_hz"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} {v!r}: a positive whole rate")
        for name in ("obs_hz", "decision_s", "row_s"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ValueError(f"{name} {v!r}: a positive number")
            f = _frac(v)
            if float(f) != v:  # stored as the ratio it runs as (1.0000000005 s is 1 s)
                object.__setattr__(self, name, float(f))
        if not 0 < _frac(self.obs_hz) <= self.control_hz:
            raise ValueError(f"obs_hz {self.obs_hz}: frames at most once per control step")
        self.decision_steps, self.row_steps, self.keys_per_row, self.rows_per_decision  # noqa: B018 (validates)
        if self.act_max_s is not None:
            v = self.act_max_s
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ValueError(f"act_max_s {v!r}: a positive number")
            if float(_frac(v)) != v:
                object.__setattr__(self, "act_max_s", float(_frac(v)))
            self.max_rows  # noqa: B018 (validates)
            if self.decision_s != self.row_s:  # each row may start a decision; its act says how long it runs
                raise ValueError(f"act_max_s with decision_s {self.decision_s} != row_s {self.row_s}")
        if not isinstance(self.obs_at_decision, bool):
            raise ValueError(f"obs_at_decision {self.obs_at_decision!r}: a bool")
        if self.obs_at_decision:
            _whole(_frac(self.obs_hz) * _frac(self.row_s), "obs_hz x row_s (obs_at_decision: a frame at every row)")
            # Check two periods for cross-boundary gaps.
            if not all(self.frame(k * self.row_steps) for k in range(2 * self.control_hz // self.row_steps + 1)):
                raise ValueError("obs_at_decision: a row start without a frame")

    @property
    def decision_steps(self) -> int:
        return _whole(_frac(self.decision_s) * self.control_hz, "decision_s x control_hz")

    @property
    def row_steps(self) -> int:
        """Control steps a row commits (its period)."""
        return _whole(_frac(self.row_s) * self.control_hz, "row_s x control_hz")

    @property
    def rows_per_decision(self) -> int:
        return _whole(Fraction(self.decision_steps, self.row_steps), "decision_s / row_s")

    @property
    def max_rows(self) -> int:
        """Rows one act may commit: ``act_max_s / row_s`` (1 without ``act_max_s``)."""
        if self.act_max_s is None:
            return 1
        return _whole(_frac(self.act_max_s) / _frac(self.row_s), "act_max_s / row_s")

    @property
    def watch_rows(self) -> int:
        """Maximum rows per watch turn."""
        if self.act_max_s is None:
            return 1
        second = Fraction(1) / _frac(self.row_s)
        return max(self.max_rows, int(second) if second.denominator == 1 else 1)

    @property
    def keys_per_row(self) -> int:
        """Key slots in a row: indices 0 .. keys_per_row - 1 lie inside it."""
        return _whole(_frac(self.row_s) * self.act_hz, "row_s x act_hz")

    @property
    def steps_per_key(self) -> Fraction:
        return Fraction(self.control_hz, self.act_hz)

    def key_time(self, slot: int) -> Fraction:
        """Return the key offset in control steps."""
        return slot * self.steps_per_key

    @property
    def legacy(self) -> bool:
        """Check for legacy one-second rows and decisions."""
        return self.decision_s == 1 and self.legacy_view

    @property
    def legacy_view(self) -> bool:
        """What a student sees is the legacy rates' (the expert's decision period aside)."""
        plain = self.act_max_s is None and not self.obs_at_decision and not self.decision_frames
        return plain and self.obs_hz == 4 and self.row_s == 1 and self.act_hz == self.control_hz

    def visible(self) -> tuple:
        """Return the rates visible to the policy."""
        seen = (self.control_hz, self.obs_hz, self.row_s, self.act_hz)
        return (*seen, self.act_max_s, self.obs_at_decision, self.decision_frames)

    def decision(self, step: int) -> bool:
        return step % self.decision_steps == 0

    def row(self, step: int) -> bool:
        return step % self.row_steps == 0

    def decision_at(self, step: int) -> int:
        """The latest decision step at or before ``step``."""
        return step - step % self.decision_steps

    def frame(self, step: int) -> bool:
        """Round frame times to the nearest control step, with ties rounded up."""
        if self.decision_frames and step % self.row_steps == 0:
            return True
        per = Fraction(self.control_hz) / _frac(self.obs_hz)  # steps between frames, >= 1
        k = -(-(2 * step - 1) * per.denominator // (2 * per.numerator))  # the least k with k * per >= step - 1/2
        return k * per < step + Fraction(1, 2)

    def json(self) -> dict:
        """Omit default fields to preserve hashes of older records."""
        d = asdict(self)
        for k, default in (("act_max_s", None), ("obs_at_decision", False), ("decision_frames", False)):
            if d[k] == default:
                del d[k]
        return d

    @staticmethod
    def from_json(d: dict) -> Rates:
        return Rates(**d)
