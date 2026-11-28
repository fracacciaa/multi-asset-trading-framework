"""
Refresh all core/cache report files from current signal parquets.

Usage:  python -m core.refresh_cache
"""
from __future__ import annotations

import contextlib
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).parent / "cache"
HEADER = (
    f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d')} UTC\n"
    f"IS <= 2020-12-31  |  OOS >= 2021-01-01  |  10% vol target\n"
)


def _capture(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def refresh_rates_blend():
    print("[1/4] rates blend comparison …")
    from rates.blend import compare_blend_methods
    df, txt = _capture(compare_blend_methods)
    (CACHE / "rates_blend_comparison.csv").write_text(df.to_csv(index=False))
    (CACHE / "rates_blend_comparison.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_rates_tc():
    print("[2/4] rates TC sweep …")
    from rates.blend import run_rates_tc, tc_sweep_rates, TC_SCENARIOS
    result, txt = _capture(tc_sweep_rates, scenarios=TC_SCENARIOS)
    if isinstance(result, tuple):
        df = result[0]
    else:
        df = result
    (CACHE / "rates_tc_metrics.csv").write_text(df.to_csv(index=False))
    (CACHE / "rates_tc_report.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_asset_blend():
    print("[3/4] cross-asset blend comparison …")
    from core.asset_blend import compare_blend_methods
    df, txt = _capture(compare_blend_methods)
    (CACHE / "asset_blend_comparison.csv").write_text(df.to_csv(index=False))
    (CACHE / "asset_blend_report.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_asset_tc():
    print("[4/4] cross-asset TC sweep …")
    from core.asset_blend import run_assets_tc, TC_SCENARIOS_ASSETS
    result, txt = _capture(run_assets_tc, scenarios=TC_SCENARIOS_ASSETS)
    df = result["metrics"]
    (CACHE / "asset_tc_metrics.csv").write_text(df.to_csv(index=False))
    (CACHE / "asset_tc_report.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_signal_metrics():
    print("[5/8] signal metrics …")
    import contextlib, io as _io
    from core.signal_metrics import run_signal_metrics
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = run_signal_metrics(verbose=True)
    txt = buf.getvalue()
    (CACHE / "signal_metrics.csv").write_text(df.reset_index().to_csv(index=False))
    (CACHE / "signal_metrics_report.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_comm_blend():
    print("[6/8] commodities blend comparison …")
    from commodities.blend import compare_blend_methods
    df, txt = _capture(compare_blend_methods)
    (CACHE / "comm_blend_comparison.csv").write_text(df.to_csv(index=False))
    (CACHE / "comm_blend_comparison.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_fx_blend():
    print("[7/8] FX blend comparison …")
    from fx.blend import compare_blend_methods
    df, txt = _capture(compare_blend_methods)
    (CACHE / "fx_blend_comparison.csv").write_text(df.to_csv(index=False))
    (CACHE / "fx_blend_comparison.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


def refresh_eq_blend():
    print("[8/8] equities blend comparison …")
    from equities.blend import compare_blend_methods
    df, txt = _capture(compare_blend_methods)
    (CACHE / "eq_blend_comparison.csv").write_text(df.to_csv(index=False))
    (CACHE / "eq_blend_comparison.txt").write_text(HEADER + "\n" + txt)
    print("      done.")


if __name__ == "__main__":
    refresh_rates_blend()
    refresh_rates_tc()
    refresh_asset_blend()
    refresh_asset_tc()
    refresh_signal_metrics()
    refresh_comm_blend()
    refresh_fx_blend()
    refresh_eq_blend()
    print("\nAll cache files refreshed.")
