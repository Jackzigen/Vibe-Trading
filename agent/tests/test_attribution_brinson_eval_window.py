"""Symbol-mode Brinson reads the evaluation window, not the warm-up prefix.

The engine slices the evaluation bars before executing
(``backtest/engines/base.py`` drops the warm-up prefix from ``dates`` and the
position/equity frames) but keeps the full input panel in the
``artifacts/ohlcv_<SYMBOL>.csv`` files, which is useful for inspecting
indicators. The symbol return reader used to take the first and last close of
the whole file, so warm-up prices that no evaluated bar ever saw moved the
Brinson result of runs whose evaluation-period data was byte-identical
(#2527).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.api.attribution_core import (
    _attribution_symbol_cumulative_return,
    _build_attribution_payload,
)

SYMBOLS = ["AAA", "BBB"]
WARMUP_DATE = "2026-03-02"
EVAL_DATES = ["2026-03-03", "2026-03-04", "2026-03-05"]


def _write_ohlcv(run_dir: Path, symbol: str, rows: list[tuple[str, float]]) -> None:
    """Write the engine's OHLCV artifact layout: dated index plus price columns."""
    path = run_dir / "artifacts" / f"ohlcv_{symbol}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["trade_date", "open", "high", "low", "close", "volume"])
        for date, close in rows:
            writer.writerow([date, close, close, close, close, 1000])


def _write_equity(run_dir: Path) -> None:
    """Write the evaluation-only equity rows, as the engine saves them."""
    path = run_dir / "artifacts" / "equity.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "ret", "equity", "drawdown", "benchmark_equity", "active_ret"])
        for date in EVAL_DATES:
            writer.writerow([date, 0.0, 100000.0, 0.0, 100000.0, 0.0])


def _write_positions(run_dir: Path) -> None:
    path = run_dir / "artifacts" / "positions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", *SYMBOLS])
        for date in EVAL_DATES[:-1]:
            writer.writerow([date, 0.75, 0.25])
        writer.writerow([EVAL_DATES[-1], 0.0, 0.0])


def _write_config(run_dir: Path) -> None:
    path = run_dir / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"codes": ["AAA", "BBB"], "interval": "1d", "benchmark": {"ticker": "auto"}}',
        encoding="utf-8",
    )


def _build_run(run_dir: Path, first_warmup_close: float) -> None:
    """A warm-up bar followed by three flat evaluation bars at 100.

    Only the warm-up close differs between the A/B runs of #2527; the
    evaluation period is byte-identical by construction.
    """
    for symbol in SYMBOLS:
        warmup_close = first_warmup_close if symbol == SYMBOLS[0] else 100.0
        rows = [(WARMUP_DATE, warmup_close)]
        rows += [(date, 100.0) for date in EVAL_DATES]
        _write_ohlcv(run_dir, symbol, rows)
    _write_equity(run_dir)
    _write_positions(run_dir)
    _write_config(run_dir)


def _brinson_active_return(run_dir: Path) -> float:
    payload = _build_attribution_payload(run_dir)
    brinson = payload["brinson"]
    assert brinson is not None, f"brinson section skipped: {payload['notes']}"
    assert brinson["mode"] == "symbol", brinson["mode"]
    return brinson["active_return"]


def test_warmup_prices_do_not_move_a_flat_evaluation(tmp_path: Path) -> None:
    """Two runs with identical evaluation data must get identical Brinson."""
    flat_dir = tmp_path / "warmup-flat"
    cheap_dir = tmp_path / "warmup-cheap"
    _build_run(flat_dir, first_warmup_close=100.0)
    _build_run(cheap_dir, first_warmup_close=10.0)

    assert _brinson_active_return(flat_dir) == 0.0
    assert _brinson_active_return(cheap_dir) == 0.0


def test_a_genuine_evaluation_return_is_still_measured(tmp_path: Path) -> None:
    """The in-window control from #2527: AAA rises 100 -> 110 on the last bar."""
    run_dir = tmp_path / "in-window"
    _build_run(run_dir, first_warmup_close=100.0)
    path = run_dir / "artifacts" / "ohlcv_AAA.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[-1] = f"{EVAL_DATES[-1]},110,110,110,110,1000"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Portfolio 0.75 * 10% vs equal-weight benchmark 0.5 * 10% -> 2.5%.
    assert _brinson_active_return(run_dir) == pytest.approx(0.025)


def test_symbol_reader_uses_the_equity_window(tmp_path: Path) -> None:
    """The reader itself stays inside the window it is handed."""
    run_dir = tmp_path / "reader"
    _build_run(run_dir, first_warmup_close=10.0)
    dates = [WARMUP_DATE, *EVAL_DATES]

    # The full artifact, warm-up included: the legacy 100/10 - 1 read.
    assert _attribution_symbol_cumulative_return(run_dir, "AAA") == pytest.approx(9.0)
    # Windowed on the equity dates, the warm-up close is skipped.
    assert _attribution_symbol_cumulative_return(run_dir, "AAA", EVAL_DATES) == 0.0
    # A single in-window bar cannot be measured at all.
    assert _attribution_symbol_cumulative_return(run_dir, "AAA", EVAL_DATES[:1]) is None
    # Dates the artifact does not cover leave too little data, not an error.
    assert _attribution_symbol_cumulative_return(run_dir, "AAA", ["2030-01-01", "2030-01-02"]) is None
    assert dates[-1] == EVAL_DATES[-1]  # window shape sanity for the asserts above
