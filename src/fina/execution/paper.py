"""
Monthly automatic execution against Alpaca's *paper trading* API (skeleton).

Safety by design:

- **Off by default.** ``ExecutionConfig.enabled`` is False and ``dry_run`` is
  True: out of the box this only writes the order it *would* send to a log.
- **Paper only.** The client refuses any base URL other than Alpaca's paper
  endpoint, so it cannot place real-money orders by mistake.
- **Kill switch.** If the file at ``kill_switch_path`` exists, nothing is sent.
  Create it (e.g. ``touch ~/.fina/STOP``) to stop all trading immediately.
- **Every decision is logged** as one JSON line (keys are never logged).
- Keys come from the environment (``FINA_ALPACA_KEY_ID`` /
  ``FINA_ALPACA_SECRET_KEY``), never from code or files in the repo.

Scheduling (cron, systemd timer, Windows Task Scheduler) is left to the
machine that runs it: call :func:`run_rebalance` once a day after the close;
it only acts on the strategy's decision dates (month-end by default).

Known gap vs. the backtest: the backtest assumes trading at the close of the
decision day; an order sent after the close fills at the next open.
"""

import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fina.core.exceptions import StrategyError
from fina.strategies.base import CostModel, Strategy, decision_dates, require_prices

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
_KEY_ENV = "FINA_ALPACA_KEY_ID"
_SECRET_ENV = "FINA_ALPACA_SECRET_KEY"


class ExecutionError(StrategyError):
    """Raised when the paper-trading executor cannot proceed safely."""


@dataclass(frozen=True)
class ExecutionConfig:
    symbol: str
    enabled: bool = False
    dry_run: bool = True
    kill_switch_path: Path = field(default_factory=lambda: Path("~/.fina/STOP").expanduser())
    log_path: Path = field(default_factory=lambda: Path("~/.fina/orders.jsonl").expanduser())
    min_trade_value: float = 25.0

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.replace(".", "").replace("-", "").isalnum():
            raise ExecutionError(f"Invalid symbol '{self.symbol}'")
        if self.min_trade_value < 0:
            raise ExecutionError("min_trade_value must be non-negative")


@dataclass(frozen=True)
class OrderPlan:
    symbol: str
    side: str
    notional: float
    target_position: float
    current_position: float
    equity: float


def plan_rebalance(
    symbol: str,
    target_position: float,
    equity: float,
    current_market_value: float,
    min_trade_value: float,
) -> OrderPlan | None:
    """
    Dollar order that moves the holding to ``target_position`` × equity.

    Returns None when the change is smaller than ``min_trade_value`` (not
    worth a fixed fee).
    """
    if not 0.0 <= target_position <= 1.0:
        raise ExecutionError("target_position must be between 0 and 1 (long-only, no leverage)")
    if equity <= 0:
        raise ExecutionError("Account equity must be positive")
    diff = target_position * equity - current_market_value
    if abs(diff) < max(min_trade_value, 0.01):
        return None
    notional = math.floor(abs(diff) * 100) / 100
    return OrderPlan(
        symbol=symbol,
        side="buy" if diff > 0 else "sell",
        notional=notional,
        target_position=round(target_position, 4),
        current_position=round(current_market_value / equity, 4),
        equity=round(equity, 2),
    )


Opener = Callable[[urllib.request.Request], Any]


class AlpacaPaperClient:
    """Minimal client for Alpaca's paper API. Refuses any non-paper endpoint."""

    def __init__(
        self,
        key_id: str,
        secret_key: str,
        base_url: str = PAPER_BASE_URL,
        opener: Opener | None = None,
        timeout: float = 15.0,
    ) -> None:
        if base_url.rstrip("/") != PAPER_BASE_URL:
            raise ExecutionError("Only Alpaca's paper-trading endpoint is allowed")
        if not key_id or not secret_key:
            raise ExecutionError("Paper API keys are missing")
        self._headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
            "Content-Type": "application/json",
        }
        self._base = PAPER_BASE_URL
        self._timeout = timeout
        self._opener = opener or (lambda req: urllib.request.urlopen(req, timeout=self._timeout))

    @classmethod
    def from_env(cls) -> "AlpacaPaperClient":
        return cls(os.environ.get(_KEY_ENV, ""), os.environ.get(_SECRET_ENV, ""))

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self._base + path, data=data, headers=self._headers, method=method)
        try:
            with self._opener(req) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise ExecutionError(f"Alpaca paper API returned HTTP {exc.code} for {path}") from exc
        except OSError as exc:
            raise ExecutionError(f"Could not reach Alpaca paper API: {exc}") from exc
        return json.loads(raw) if raw else None

    def equity(self) -> float:
        acct = self._call("GET", "/v2/account")
        return float(acct["equity"])

    def market_value(self, symbol: str) -> float:
        pos = self._call("GET", f"/v2/positions/{symbol}")
        return float(pos["market_value"]) if pos else 0.0

    def submit(self, plan: OrderPlan) -> dict[str, Any]:
        body = {
            "symbol": plan.symbol,
            "notional": f"{plan.notional:.2f}",
            "side": plan.side,
            "type": "market",
            "time_in_force": "day",
        }
        result = self._call("POST", "/v2/orders", body)
        return {"id": result.get("id"), "status": result.get("status")} if result else {}


def _log(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def run_rebalance(
    strategy: Strategy[Any],
    prices: pd.Series,
    config: ExecutionConfig,
    client: AlpacaPaperClient | None,
    costs: CostModel | None = None,
) -> dict[str, Any]:
    """
    One daily run: decide today's target and, on a decision date, rebalance.

    The strategy is fitted on all history up to the last price (the same step
    the walk-forward takes at the end of each fold). Returns the logged record.
    """
    prices = require_prices(prices)
    now = datetime.now(UTC).isoformat()
    record: dict[str, Any] = {
        "time": now,
        "symbol": config.symbol,
        "strategy": strategy.name,
        "last_price_date": str(pd.Timestamp(prices.index[-1]).date()),
        "enabled": config.enabled,
        "dry_run": config.dry_run,
    }

    if config.kill_switch_path.exists():
        record["action"] = "stopped_by_kill_switch"
        _log(config.log_path, record)
        return record

    is_decision = bool(
        decision_dates(pd.DatetimeIndex(prices.index), strategy.rebalance_frequency).iloc[-1]
    )
    if not is_decision:
        record["action"] = "not_a_decision_date"
        _log(config.log_path, record)
        return record

    fitted = strategy.fit(prices, costs or CostModel())
    target = float(strategy.positions(prices, fitted).iloc[-1])
    record["target_position"] = round(target, 4)

    if client is None:
        record["action"] = "no_client"
        _log(config.log_path, record)
        return record

    equity = client.equity()
    current = client.market_value(config.symbol)
    plan = plan_rebalance(config.symbol, target, equity, current, config.min_trade_value)
    if plan is None:
        record["action"] = "no_change"
        record["equity"] = round(equity, 2)
        _log(config.log_path, record)
        return record

    record["plan"] = asdict(plan)
    if not config.enabled or config.dry_run:
        record["action"] = "planned_only"
        _log(config.log_path, record)
        return record

    record["order"] = client.submit(plan)
    record["action"] = "submitted"
    _log(config.log_path, record)
    return record
