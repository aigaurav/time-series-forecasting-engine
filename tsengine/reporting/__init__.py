from tsengine.reporting.plots import (
    plot_anomalies,
    plot_backtest,
    plot_error_by_step,
    plot_feature_importance,
    plot_forecast,
    plot_imputation,
    plot_imputation_benchmark,
    plot_leaderboard,
)


def df_to_markdown(df, floatfmt: str = ".3f") -> str:
    """Render a DataFrame as a GitHub table without needing the `tabulate` package."""
    import pandas as pd

    frame = df.reset_index() if df.index.name or not isinstance(df.index, pd.RangeIndex) else df

    def fmt(v):
        if isinstance(v, float):
            return format(v, floatfmt)
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d %H:%M")
        return str(v)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


__all__ = [
    "df_to_markdown",
    "plot_anomalies",
    "plot_backtest",
    "plot_error_by_step",
    "plot_feature_importance",
    "plot_forecast",
    "plot_imputation",
    "plot_imputation_benchmark",
    "plot_leaderboard",
]
