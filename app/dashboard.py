"""Interactive dashboard: explore data, backtest models, forecast and detect anomalies.

Run:  streamlit run app/dashboard.py
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

from tsengine.anomaly import DETECTORS, AnomalyEvaluator
from tsengine.backtesting import ModelBenchmark
from tsengine.data import CSVLoader, get_loader
from tsengine.models import ConformalForecaster, LightGBMForecaster, create_model
from tsengine.preprocessing import IMPUTERS, ExpandingWindowSplitter
from tsengine.reporting import (
    plot_anomalies,
    plot_backtest,
    plot_error_by_step,
    plot_forecast,
    plot_imputation,
    plot_leaderboard,
)
from tsengine.utils import steps_per_period

warnings.filterwarnings("ignore")
os.environ.setdefault("TSENGINE_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))
st.set_page_config(page_title="tsengine", layout="wide")

DATASETS = ["nyc_taxi", "household_power", "machine_temperature", "synthetic", "upload CSV"]
FAST_MODELS = ["seasonal_naive", "seasonal_average", "theta", "ridge", "lightgbm", "xgboost"]


@st.cache_data(show_spinner="Loading data ...")
def load(name: str, csv_bytes: bytes | None = None):
    if name == "upload CSV":
        import io
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as fh:
            fh.write(csv_bytes)
        frame = pd.read_csv(io.BytesIO(csv_bytes), nrows=1)
        loader = CSVLoader(fh.name, time_col=frame.columns[0], value_col=frame.columns[1])
        return loader.load(), None
    if name == "synthetic":
        loader = get_loader(name, n_periods=24 * 7 * 16, missing_fraction=0.02, n_anomalies=8)
    else:
        loader = get_loader(name)
    return loader.load(), loader.labels()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("tsengine")
dataset = st.sidebar.selectbox("Dataset", DATASETS)
upload = (
    st.sidebar.file_uploader("CSV (time, value)", type="csv") if dataset == "upload CSV" else None
)
if dataset == "upload CSV" and upload is None:
    st.info("Upload a CSV whose first column is a timestamp and second column a value.")
    st.stop()
y_raw, labels = load(dataset, upload.getvalue() if upload else None)
imputer_name = st.sidebar.selectbox(
    "Imputer", IMPUTERS.names(), index=IMPUTERS.names().index("seasonal")
)
y = IMPUTERS.create(imputer_name).fit_transform(y_raw) if y_raw.isna().any() else y_raw
day = steps_per_period(y.index.freq, "1D")
st.sidebar.caption(
    f"{len(y):,} points · freq `{y.index.freqstr}` · {int(y_raw.isna().sum())} missing · "
    f"{y.index[0]:%Y-%m-%d} → {y.index[-1]:%Y-%m-%d}"
)

tab_data, tab_bt, tab_fc, tab_an = st.tabs(["Data", "Backtest", "Forecast", "Anomalies"])

# ------------------------------------------------------------------- data
with tab_data:
    st.subheader("Series")
    st.line_chart(y.rename("value"), height=280)
    if y_raw.isna().any():
        na = y_raw.isna()
        runs = (na != na.shift()).cumsum()[na]
        longest = runs[runs == runs.value_counts().idxmax()].index
        lo = max(y.index.get_loc(longest[0]) - 2 * day, 0)
        hi = min(y.index.get_loc(longest[-1]) + 2 * day, len(y))
        st.pyplot(
            plot_imputation(
                y_raw.iloc[lo:hi],
                {imputer_name: y.iloc[lo:hi]},
                title=f"Longest gap ({len(longest)} steps) filled by '{imputer_name}'",
            )
        )
    st.dataframe(y_raw.describe().to_frame().T)

# --------------------------------------------------------------- backtest
with tab_bt:
    c1, c2, c3, c4 = st.columns(4)
    chosen = c1.multiselect(
        "Models", FAST_MODELS, default=["seasonal_naive", "lightgbm", "xgboost"]
    )
    horizon = c2.number_input("Horizon (steps)", 1, 10 * day, value=day)
    folds = c3.number_input("Folds", 1, 60, value=10)
    refit = c4.number_input("Refit every k folds", 1, 60, value=5)
    if st.button("Run backtest", type="primary") and chosen:
        initial = len(y) - horizon - horizon * (folds - 1)
        splitter = ExpandingWindowSplitter(initial, int(horizon), step=int(horizon))
        models = {m: create_model(m) for m in chosen}
        with st.spinner("Backtesting ..."):
            bench = ModelBenchmark(models, splitter, refit=int(refit), rank_by="mase")
            board = bench.run(y)
        st.dataframe(board.round(3))
        a, b = st.columns(2)
        a.pyplot(plot_leaderboard(board, "mase"))
        b.pyplot(
            plot_error_by_step({n: r.metrics_by_step()["mae"] for n, r in bench.results.items()})
        )
        st.pyplot(plot_backtest(y, bench.predictions()))

# --------------------------------------------------------------- forecast
with tab_fc:
    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("Model", FAST_MODELS, index=FAST_MODELS.index("lightgbm"))
    fh = c2.number_input("Forecast horizon", 1, 10 * day, value=2 * day)
    coverage = c3.slider("Interval coverage", 0.5, 0.99, 0.9)
    if st.button("Forecast", type="primary"):
        with st.spinner("Fitting + calibrating ..."):
            model = ConformalForecaster(
                create_model(model_name), horizon=int(fh), coverage=coverage
            )
            fc = model.fit(y).predict_interval(int(fh))
        st.pyplot(
            plot_forecast(
                y.iloc[-4 * int(fh) :],
                fc["y_pred"].rename(model_name),
                interval=fc,
                title=f"{model_name} with {coverage:.0%} conformal interval",
            )
        )
        st.dataframe(fc.round(2))
        st.download_button("Download CSV", fc.to_csv().encode(), "forecast.csv", "text/csv")

# -------------------------------------------------------------- anomalies
with tab_an:
    c1, c2, c3 = st.columns(3)
    det_name = c1.selectbox("Detector", [d for d in DETECTORS.names() if d != "ensemble"])
    threshold = c2.slider("Threshold (robust z)", 2.0, 10.0, 4.0, 0.5)
    smoothing = c3.number_input("Smoothing (steps)", 1, 4 * day, value=max(1, day // 4))
    if st.button("Detect", type="primary"):
        params = {"threshold": threshold, "smoothing": int(smoothing)}
        if det_name == "forecast_residual":
            params.update(
                forecaster=LightGBMForecaster(model_params={"n_estimators": 200}),
                horizon=day,
                residual_window=max(1, day // 4),
            )
        elif det_name in {"isolation_forest", "rolling_zscore"}:
            params["window"] = day
        elif det_name == "stl":
            params["period"] = day
        with st.spinner("Scoring ..."):
            res = DETECTORS.create(det_name, **params).fit_detect(y)
        st.pyplot(plot_anomalies(res, labels))
        if labels:
            st.write(
                AnomalyEvaluator(labels, max_gap=max(1, day // 8)).evaluate(
                    res, start=y.index[min(14 * day, len(y) // 4)]
                )
            )
        st.dataframe(res.events(max_gap=max(1, day // 8)))
