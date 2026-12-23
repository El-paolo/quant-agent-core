"""
Drawdown and recovery metrics.

For an investor with a loss limit, the question is not only "how deep can it
fall?" but "how long until I am back where I was?". These helpers answer both
from an equity curve.
"""

import numpy as np
import pandas as pd


def drawdown_episodes(equity: pd.Series, min_depth: float = 0.05) -> list[dict[str, object]]:
    """
    Every fall from a peak deeper than ``min_depth``, with its recovery time.

    Each episode has: peak_date, trough_date, recovery_date (None if still
    underwater), depth (negative fraction), days_to_trough, days_to_recover
    (trading days from trough back to the old peak, None if not recovered),
    days_underwater (peak to recovery, or to the last date).
    """
    if len(equity) == 0:
        return []
    values = equity.to_numpy(dtype=float)
    dates = equity.index
    episodes: list[dict[str, object]] = []
    peak_i = 0
    trough_i = 0
    in_dd = False
    for i in range(1, len(values)):
        if values[i] >= values[peak_i]:
            if in_dd:
                depth = values[trough_i] / values[peak_i] - 1.0
                if depth <= -min_depth:
                    episodes.append(_episode(dates, peak_i, trough_i, i, depth))
                in_dd = False
            peak_i = i
            trough_i = i
        else:
            in_dd = True
            if values[i] < values[trough_i]:
                trough_i = i
    if in_dd:
        depth = values[trough_i] / values[peak_i] - 1.0
        if depth <= -min_depth:
            episodes.append(_episode(dates, peak_i, trough_i, None, depth, last_i=len(values) - 1))
    return episodes


def _episode(
    dates: pd.Index,
    peak_i: int,
    trough_i: int,
    recovery_i: int | None,
    depth: float,
    last_i: int | None = None,
) -> dict[str, object]:
    end_i = recovery_i if recovery_i is not None else (last_i if last_i is not None else trough_i)
    return {
        "peak_date": str(pd.Timestamp(dates[peak_i]).date()),
        "trough_date": str(pd.Timestamp(dates[trough_i]).date()),
        "recovery_date": str(pd.Timestamp(dates[recovery_i]).date()) if recovery_i is not None else None,
        "depth": round(float(depth), 4),
        "days_to_trough": int(trough_i - peak_i),
        "days_to_recover": int(recovery_i - trough_i) if recovery_i is not None else None,
        "days_underwater": int(end_i - peak_i),
    }


def recovery_summary(equity: pd.Series, loss_limit: float = 0.20) -> dict[str, object]:
    """
    Headline risk numbers for a loss-limited investor.

    - max_drawdown and the longest time spent below a previous peak,
    - the longest recovery among finished episodes,
    - whether the drawdown ever breached ``loss_limit`` and how many days it spent beyond it.
    """
    values = equity.to_numpy(dtype=float)
    peak = np.maximum.accumulate(values)
    dd = values / peak - 1.0
    eps = drawdown_episodes(equity, min_depth=0.0001)
    recovered = [e["days_to_recover"] for e in eps if e["days_to_recover"] is not None]
    return {
        "max_drawdown": round(float(dd.min()), 4) if len(dd) else 0.0,
        "longest_underwater_days": max((int(e["days_underwater"]) for e in eps), default=0),
        "longest_recovery_days": max((int(r) for r in recovered), default=0),
        "currently_underwater": bool(len(dd) and dd[-1] < 0),
        "loss_limit": loss_limit,
        "breached_loss_limit": bool(len(dd) and dd.min() <= -loss_limit),
        "days_beyond_loss_limit": int(np.sum(dd <= -loss_limit)),
    }
