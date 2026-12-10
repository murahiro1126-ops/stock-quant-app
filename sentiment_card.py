"""Sentiment and Nikkei 225 data preparation for the PostPrime card."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

SENTIMENT_METRIC_COLUMNS = (
    "Net Sentiment",
    "Friction Index",
    "Emotional Density",
    "Fear %",
    "Euphoria %",
    "Mockery + Anger %",
)
SENTIMENT_MOVING_AVERAGE_COLUMNS = {
    column: f"{column} (10d)" for column in SENTIMENT_METRIC_COLUMNS
}
SENTIMENT_GAUGES = {
    "Net Sent (10d)": {
        "minimum": -30.0,
        "maximum": 30.0,
        "ticks": (-30, -10, 0, 10, 30),
        "zones": (
            (-30, -10, "#2563EB", "#DBEAFE"),
            (-10, 10, "#64748B", "#E2E8F0"),
            (10, 30, "#16A34A", "#DCFCE7"),
        ),
        "suffix": "",
        "decimals": 1,
    },
    "Fear Share (10d)": {
        "minimum": 0.0,
        "maximum": 30.0,
        "ticks": (0, 8, 15, 30),
        "zones": (
            (0, 8, "#64748B", "#E2E8F0"),
            (8, 15, "#2563EB", "#DBEAFE"),
            (15, 30, "#DC2626", "#FEE2E2"),
        ),
        "suffix": "%",
        "decimals": 1,
    },
    "Friction Idx": {
        "minimum": 0.0,
        "maximum": 25.0,
        "ticks": (0, 8, 15, 25),
        "zones": (
            (0, 8, "#64748B", "#E2E8F0"),
            (8, 15, "#D97706", "#FEF3C7"),
            (15, 25, "#F97316", "#FFEDD5"),
        ),
        "suffix": "",
        "decimals": 1,
    },
    "Emo. Density": {
        "minimum": 0.0,
        "maximum": 60.0,
        "ticks": (0, 20, 35, 60),
        "zones": (
            (0, 20, "#64748B", "#E2E8F0"),
            (20, 35, "#0F766E", "#CCFBF1"),
            (35, 60, "#059669", "#D1FAE5"),
        ),
        "suffix": "",
        "decimals": 1,
    },
}


def _normalize_datetime_index(values: object, field_name: str) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce"))
    if dates.isna().any():
        raise ValueError(f"{field_name}に有効な日付がありません。")
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    return dates.normalize().astype("datetime64[ns]")


def _emotion_keys() -> tuple[str, ...]:
    from youtube_sentiment import EMOTION_KEYS

    return EMOTION_KEYS


def aggregate_daily_sentiment(
    records: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Aggregate video-level emotion counts by publication date."""
    emotion_keys = _emotion_keys()
    columns = ["sample_count", *emotion_keys, *SENTIMENT_METRIC_COLUMNS]
    if not records:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="date"))

    frame = pd.DataFrame(records)
    required = {"published_date", "sample_count", *emotion_keys}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "センチメント履歴に必要な項目がありません: "
            + ", ".join(sorted(missing))
        )

    dates = _normalize_datetime_index(
        frame["published_date"],
        "センチメント履歴の公開日",
    )
    frame["date"] = pd.Series(dates, index=frame.index, dtype="datetime64[ns]")
    numeric_columns = ["sample_count", *emotion_keys]
    for column in numeric_columns:
        frame[column] = (
            pd.to_numeric(frame[column], errors="coerce").fillna(0).clip(lower=0)
        )

    daily = frame.groupby("date", sort=True)[numeric_columns].sum()
    denominator = daily["sample_count"].where(daily["sample_count"] > 0)
    daily["Net Sentiment"] = (
        (daily["Euphoria"] - daily["Fear"]).div(denominator).mul(100)
    )
    daily["Friction Index"] = (
        (daily["Mockery"] + daily["Anger"]).div(denominator).mul(100)
    )
    daily["Emotional Density"] = (
        (daily["sample_count"] - daily["Calm"]).div(denominator).mul(100)
    )
    daily["Fear %"] = daily["Fear"].div(denominator).mul(100)
    daily["Euphoria %"] = daily["Euphoria"].div(denominator).mul(100)
    daily["Mockery + Anger %"] = (
        (daily["Mockery"] + daily["Anger"]).div(denominator).mul(100)
    )
    daily[list(SENTIMENT_METRIC_COLUMNS)] = daily[
        list(SENTIMENT_METRIC_COLUMNS)
    ].replace([np.inf, -np.inf], np.nan).fillna(0)
    daily.index.name = "date"
    return daily


def _extract_price_field(
    prices: pd.DataFrame | pd.Series,
    field: str,
) -> pd.Series:
    if isinstance(prices, pd.Series):
        if field.lower() != "close":
            raise ValueError(f"日経平均データに{field}列がありません。")
        close = prices.copy()
    elif isinstance(prices, pd.DataFrame):
        if isinstance(prices.columns, pd.MultiIndex):
            close = None
            for level in range(prices.columns.nlevels):
                labels = {
                    str(label).strip().lower()
                    for label in prices.columns.get_level_values(level)
                }
                if field.lower() not in labels:
                    continue
                close_frame = prices.xs(
                    next(
                        label
                        for label in prices.columns.get_level_values(level).unique()
                        if str(label).strip().lower() == field.lower()
                    ),
                    axis=1,
                    level=level,
                )
                close = (
                    close_frame.iloc[:, 0]
                    if isinstance(close_frame, pd.DataFrame)
                    else close_frame
                )
                break
            if close is None:
                raise ValueError(f"日経平均データに{field}列がありません。")
        else:
            close_column = next(
                (
                    column
                    for column in prices.columns
                    if str(column).strip().lower() == field.lower()
                ),
                None,
            )
            if close_column is None:
                raise ValueError(f"日経平均データに{field}列がありません。")
            close = prices[close_column]
    else:
        raise TypeError("日経平均データは pandas.DataFrame または Series が必要です。")

    close.index = _normalize_datetime_index(close.index, "日経平均データ")
    close = pd.to_numeric(close, errors="coerce").dropna().sort_index()
    close = close[~close.index.duplicated(keep="last")]
    return close.rename(field)


def _extract_close_prices(prices: pd.DataFrame | pd.Series) -> pd.Series:
    return _extract_price_field(prices, "Close")


def _optional_price_field(
    prices: pd.DataFrame | pd.Series,
    field: str,
    close: pd.Series,
) -> pd.Series:
    if isinstance(prices, pd.Series):
        return close.rename(field)
    if isinstance(prices.columns, pd.MultiIndex):
        available = any(
            str(label).strip().lower() == field.lower()
            for level in range(prices.columns.nlevels)
            for label in prices.columns.get_level_values(level)
        )
    else:
        available = any(
            str(column).strip().lower() == field.lower()
            for column in prices.columns
        )
    if not available:
        return close.rename(field)
    return _extract_price_field(prices, field).reindex(close.index).fillna(close)


def build_sentiment_market_frame(
    records: Sequence[Mapping[str, Any]],
    prices: pd.DataFrame | pd.Series,
) -> pd.DataFrame:
    """Align weighted daily sentiment to Nikkei sessions and add rolling signals."""
    daily = aggregate_daily_sentiment(records)
    if daily.empty:
        raise ValueError("センチメント履歴に集計できるデータがありません。")

    close = _extract_close_prices(prices)
    start_date = daily.index.min()
    end_date = daily.index.max()
    market = pd.DataFrame(
        {
            "Close": close,
            "High": _optional_price_field(prices, "High", close),
            "Low": _optional_price_field(prices, "Low", close),
        }
    ).loc[start_date:end_date]
    if market.empty:
        raise ValueError("履歴期間に該当する日経平均の終値がありません。")

    market_frame = market.rename_axis("date").reset_index()
    daily_frame = daily.rename_axis("date").reset_index()
    market_frame["date"] = _normalize_datetime_index(
        market_frame["date"],
        "日経平均データ",
    )
    daily_frame["date"] = _normalize_datetime_index(
        daily_frame["date"],
        "センチメント履歴",
    )
    frame = pd.merge_asof(
        market_frame.sort_values("date"),
        daily_frame.sort_values("date"),
        on="date",
        direction="backward",
    ).set_index("date")

    metric_columns = list(SENTIMENT_METRIC_COLUMNS)
    emotion_keys = _emotion_keys()
    frame[["sample_count", *emotion_keys, *metric_columns]] = frame[
        ["sample_count", *emotion_keys, *metric_columns]
    ].fillna(0)
    for column in metric_columns:
        frame[SENTIMENT_MOVING_AVERAGE_COLUMNS[column]] = frame[column].rolling(
            window=10,
            min_periods=1,
        ).mean()
    for window in (25, 75, 200):
        frame[f"SMA_{window}"] = frame["Close"].rolling(
            window=window,
            min_periods=window,
        ).mean()

    return add_sentiment_signal_flags(frame)


def add_sentiment_signal_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Add full-period percentile Peak Warning and Bottom Reversal flags."""
    column = "Net Sentiment (10d)"
    if column not in frame.columns:
        raise ValueError(f"シグナル判定に必要な列がありません: {column}")
    result = frame.copy()
    net_average = pd.to_numeric(result[column], errors="coerce")
    peak_threshold = net_average.quantile(0.85)
    bottom_threshold = net_average.quantile(0.15)
    previous_net_average = net_average.shift(1)
    result["Peak Warning"] = (
        (net_average >= peak_threshold) & (net_average < previous_net_average)
    ).fillna(False)
    result["Bottom Reversal"] = (
        (net_average <= bottom_threshold) & (net_average > previous_net_average)
    ).fillna(False)
    return result


def sentiment_percentile_rank(values: pd.Series) -> float:
    """Return the inclusive empirical percentile rank of the latest value."""
    finite_values = pd.to_numeric(values, errors="coerce").dropna()
    if finite_values.empty:
        return 0.0
    latest = float(finite_values.iloc[-1])
    return float((finite_values <= latest).mean() * 100)


def clip_sentiment_gauge_value(name: str, value: float) -> float:
    """Clip a sentiment reading to its configured gauge range."""
    if name not in SENTIMENT_GAUGES:
        raise ValueError(f"未定義のセンチメントゲージです: {name}")
    if not np.isfinite(value):
        raise ValueError("ゲージ値は有限の数値である必要があります。")
    gauge = SENTIMENT_GAUGES[name]
    return float(np.clip(value, gauge["minimum"], gauge["maximum"]))


def sentiment_gauge_state(name: str, value: float) -> str:
    """Classify a gauge value into its short English state label."""
    clipped = clip_sentiment_gauge_value(name, value)
    if name == "Net Sent (10d)":
        if clipped < -10:
            return "Bearish / Low"
        if clipped <= 10:
            return "Neutral / Weak"
        return "Optimistic"
    if name == "Fear Share (10d)":
        if clipped <= 8:
            return "Low Fear"
        if clipped <= 15:
            return "Moderate Fear"
        return "Elevated Fear"
    if name == "Friction Idx":
        if clipped <= 8:
            return "Low Friction"
        if clipped <= 15:
            return "Mixed Views"
        return "High Friction"
    if clipped <= 20:
        return "Low Density"
    if clipped <= 35:
        return "Moderate Density"
    return "High Density"


def fetch_nikkei_prices(start_date: str, end_date: str) -> pd.DataFrame:
    """Download ^N225 daily close prices for an inclusive date range."""
    import yfinance as yf

    inclusive_end = pd.Timestamp(end_date).date() + timedelta(days=1)
    downloaded = yf.download(
        "^N225",
        start=start_date,
        end=inclusive_end.isoformat(),
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if downloaded is None or downloaded.empty:
        raise ValueError(
            f"{start_date}〜{end_date}の日経平均データを取得できませんでした。"
        )
    close = _extract_close_prices(downloaded)
    if close.empty:
        raise ValueError("日経平均の有効な終値を取得できませんでした。")
    return pd.DataFrame(
        {
            "Close": close,
            "High": _optional_price_field(downloaded, "High", close),
            "Low": _optional_price_field(downloaded, "Low", close),
        }
    )
