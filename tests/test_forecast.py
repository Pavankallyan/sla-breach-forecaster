"""Unit tests for src/forecast.py (Holt-Winters forecast + p99 envelope).

The series is small on purpose: 4 days of 5-minute samples (1,152 rows),
so the training portion (3 days, 864 rows) still clears the two full
seasonal cycles Holt-Winters needs with seasonal_periods=288, while the
fit takes ~2-3 s instead of the ~2-3 min of the full 60-day series.
The daily shape mirrors the real generator: a business-hours hump peaking
around 14:00 on top of a ~120 ms baseline, plus small Gaussian noise.
"""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecast import TEST_HOURS, forecast

# Holt-Winters warns about optimizer convergence on noisy data; the
# README documents this as expected behaviour for this series.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Optimization failed to converge:statsmodels.tools.sm_exceptions.ConvergenceWarning"
)

N_DAYS = 4
N = N_DAYS * 288  # 1,152 five-minute samples
PEAK_HOUR = 14.0


def make_series(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-07-27", periods=N, freq="5min")
    hour = t.hour + t.minute / 60
    base = 120 + 180 * np.exp(-((hour - PEAK_HOUR) ** 2) / (2 * 3.0**2))
    y = base + rng.normal(0, 12, N)
    return pd.DataFrame({"timestamp": t, "latency_ms": y})


@pytest.fixture(scope="module")
def input_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "latency.csv"
    make_series().to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def forecast_out(input_csv, tmp_path_factory):
    out_path = tmp_path_factory.mktemp("out") / "forecast.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = forecast(input_csv, out_path)
    return out, out_path


def test_output_schema_and_length(forecast_out, input_csv):
    out, _ = forecast_out
    assert list(out.columns) == ["timestamp", "yhat", "yhat_p99"]
    assert len(out) == N
    src = pd.read_csv(input_csv, parse_dates=["timestamp"])
    pd.testing.assert_series_equal(
        out["timestamp"].reset_index(drop=True),
        src["timestamp"].reset_index(drop=True),
        check_names=False,
    )
    assert out["yhat"].notna().all()
    assert out["yhat_p99"].notna().all()


def test_p99_envelope_is_a_nonnegative_constant_offset(forecast_out):
    out, _ = forecast_out
    offset = out["yhat_p99"] - out["yhat"]
    # The envelope is point forecast + one global q99 of training
    # residuals, so the offset is a single value (up to 2-decimal
    # rounding of the two columns) and never negative.
    assert offset.min() >= 0
    assert offset.max() - offset.min() <= 0.05


def test_output_csv_written(forecast_out):
    out, out_path = forecast_out
    assert out_path.exists()
    reread = pd.read_csv(out_path, parse_dates=["timestamp"])
    assert len(reread) == N
    np.testing.assert_allclose(reread["yhat"], out["yhat"])
    np.testing.assert_allclose(reread["yhat_p99"], out["yhat_p99"])


def test_deterministic(input_csv, forecast_out, tmp_path_factory):
    first_out, _ = forecast_out
    out_path = tmp_path_factory.mktemp("det") / "forecast.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        second = forecast(input_csv, out_path)
    np.testing.assert_allclose(second["yhat"], first_out["yhat"])
    np.testing.assert_allclose(second["yhat_p99"], first_out["yhat_p99"])


def test_unsorted_input_is_sorted(input_csv, tmp_path_factory):
    src = pd.read_csv(input_csv, parse_dates=["timestamp"])
    shuffled = src.sample(frac=1.0, random_state=3)
    shuffled_path = tmp_path_factory.mktemp("shuf") / "latency.csv"
    shuffled.to_csv(shuffled_path, index=False)
    out_path = tmp_path_factory.mktemp("shufout") / "forecast.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = forecast(shuffled_path, out_path)
    assert out["timestamp"].is_monotonic_increasing
    pd.testing.assert_series_equal(
        out["timestamp"].reset_index(drop=True),
        src["timestamp"].reset_index(drop=True),
        check_names=False,
    )


def test_forecast_tracks_daily_peak(forecast_out):
    out, _ = forecast_out
    holdout = out.iloc[-TEST_HOURS * 12 :].copy()
    holdout["hour"] = holdout["timestamp"].dt.hour + holdout["timestamp"].dt.minute / 60
    peak_hour = holdout.loc[holdout["yhat"].idxmax(), "hour"]
    # The 24h holdout forecast should still peak in the afternoon
    # business-hours window, not at night.
    assert abs(peak_hour - PEAK_HOUR) <= 2.0
    assert holdout["yhat"].max() > 200  # well above the ~120 ms baseline


def test_main_cli_writes_forecast(input_csv, tmp_path_factory):
    out_path = tmp_path_factory.mktemp("cli") / "forecast.csv"
    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, str(repo_root / "src" / "forecast.py"),
         "--data", str(input_csv), "--out", str(out_path)],
        capture_output=True, text=True, cwd=repo_root, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert out_path.exists()
    out = pd.read_csv(out_path, parse_dates=["timestamp"])
    assert list(out.columns) == ["timestamp", "yhat", "yhat_p99"]
    assert len(out) == N
