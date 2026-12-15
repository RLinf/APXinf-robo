"""The word of the spelling task (FR3 task 3): which letters to take from the alphabet board and where to lay them.

No planner imports: used by tasks.py (planner side) and by live_episode.sh (operator card). The word comes from FR3_WORD
(default DAI): 1 to 6 different capital letters, because the board holds each letter once.
Placeholders filled in task texts: {WORD} {LETTERS} {N} {SLOTS} {PITCH_CM}."""

from __future__ import annotations

import os
import re

#: The row of slots on the free table left of the board (robot base frame, metres): all at this x, centred on this y.
SLOT_X = 0.50
SLOT_CENTRE_Y = -0.22


def check(word: str) -> str:
    word = str(word).strip().upper()
    if not re.fullmatch(r"[A-Z]{1,6}", word):
        raise ValueError(f"FR3_WORD must be 1 to 6 letters A-Z, got {word!r}")
    if len(set(word)) != len(word):
        raise ValueError(
            f"FR3_WORD {word!r} repeats a letter; the board holds each letter only once"
        )
    return word


def word_from_env() -> str:
    return check(os.environ.get("FR3_WORD") or "DAI")


def pitch_m(n: int) -> float:
    """Centre-to-centre distance of the slots. The fingers close along x and the row runs along y, so the open fingers do not reach
    the neighbours; a slot needs the widest letter (0.044 m) plus a gap. 0.055 m leaves about 0.011 to 0.02 m between letters."""
    return 0.055


def slots(word: str) -> list[tuple[float, float]]:
    """Slot centres [x, y], first letter first: increasing y, which is left to right in the fixed camera's picture."""
    n = len(word)
    return [
        (SLOT_X, round(SLOT_CENTRE_Y + (i - (n - 1) / 2) * pitch_m(n), 3))
        for i in range(n)
    ]


def fill(text: str, word: str | None = None) -> str:
    """Replace the placeholders in one task text; texts without placeholders are returned unchanged."""
    text = str(text)
    if "{" not in text or not re.search(r"\{(WORD|LETTERS|N|SLOTS|PITCH_CM)\}", text):
        return text
    word = check(word) if word is not None else word_from_env()
    values = {
        "WORD": word,
        "LETTERS": ", ".join(word),
        "N": str(len(word)),
        "SLOTS": "; ".join(
            f"{ch} at x = {x:.2f}, y = {y:+.3f}"
            for ch, (x, y) in zip(word, slots(word))
        ),
        "PITCH_CM": f"{100 * pitch_m(len(word)):.1f}".rstrip("0").rstrip("."),
    }
    return re.sub(
        r"\{(WORD|LETTERS|N|SLOTS|PITCH_CM)\}", lambda m: values[m.group(1)], text
    )
