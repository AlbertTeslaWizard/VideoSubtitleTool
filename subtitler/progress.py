from __future__ import annotations

import math
from typing import Optional

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - requirements.txt includes tqdm.
    tqdm = None


class PipelineProgress:
    """tqdm-backed callback adapter for transcription and translation stages."""

    def __init__(self):
        self._bar = None
        self._last_value = 0.0
        self._integer_progress = False

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()

    def __call__(self, event: str, value):
        if event == "transcribe_start":
            self._start(
                total=_as_float(value),
                desc="  识别进度",
                unit="秒",
                unit_scale=False,
            )
        elif event == "transcribe_progress":
            self._update_absolute(_as_float(value))
        elif event == "transcribe_done":
            self._finish(postfix=f"{int(value)} 段")
        elif event == "translate_start":
            self._start(
                total=_as_float(value),
                desc="  翻译进度",
                unit="段",
                unit_scale=False,
            )
        elif event == "translate_progress":
            self._update_absolute(_as_float(value))
        elif event == "translate_done":
            self._finish(postfix=f"{int(value)} 段")

    def _start(self, total: float, desc: str, unit: str, unit_scale: bool):
        self.close()
        self._integer_progress = unit in {"秒", "段"}
        self._last_value = 0 if self._integer_progress else 0.0
        if self._integer_progress:
            total = math.ceil(total)

        if tqdm is None or total <= 0:
            return

        self._bar = tqdm(
            total=total,
            desc=desc,
            unit=unit,
            unit_scale=unit_scale,
            leave=True,
            dynamic_ncols=True,
        )

    def _update_absolute(self, value: float):
        if self._integer_progress:
            value = math.ceil(value)

        if self._bar is None:
            self._last_value = max(self._last_value, value)
            return

        total = self._bar.total
        if total is not None:
            value = min(value, float(total))

        value = max(self._last_value, value)
        delta = value - self._last_value
        if delta > 0:
            self._bar.update(delta)
            self._last_value = value

    def _finish(self, postfix: Optional[str] = None):
        if self._bar is None:
            return

        if postfix:
            self._bar.set_postfix_str(postfix, refresh=False)

        total = self._bar.total
        if total is not None and self._bar.n < total:
            self._bar.update(total - self._bar.n)

        self.close()

    def close(self):
        if self._bar is not None:
            self._bar.close()
            self._bar = None


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
