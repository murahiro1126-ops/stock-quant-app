import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from postprime_export import (
    POSTPRIME_STOCK_CARD_HEIGHT,
    POSTPRIME_STOCK_CARD_WIDTH,
    build_postprime_sentiment_card_figure,
    render_postprime_sentiment_card_png,
)
from sentiment_card import (
    SENTIMENT_GAUGES,
    add_sentiment_signal_flags,
    aggregate_daily_sentiment,
    build_sentiment_market_frame,
    clip_sentiment_gauge_value,
    fetch_nikkei_prices,
    sentiment_gauge_state,
    sentiment_percentile_rank,
)


def _record(published_date, *, sample_count, **emotions):
    return {
        "published_date": published_date,
        "sample_count": sample_count,
        "Euphoria": emotions.get("Euphoria", 0),
        "Fear": emotions.get("Fear", 0),
        "Mockery": emotions.get("Mockery", 0),
        "Anger": emotions.get("Anger", 0),
        "Calm": emotions.get("Calm", 0),
    }


def test_aggregate_daily_sentiment_uses_sample_count_weighting_and_zero_guard():
    daily = aggregate_daily_sentiment(
        [
            _record(
                "2026-01-05",
                sample_count=18,
                Euphoria=8,
                Fear=2,
                Mockery=1,
                Anger=1,
                Calm=6,
            ),
            _record(
                "2026-01-05",
                sample_count=10,
                Euphoria=1,
                Fear=5,
                Mockery=1,
                Anger=1,
                Calm=2,
            ),
            _record("2026-01-06", sample_count=0),
        ]
    )

    assert daily.loc[pd.Timestamp("2026-01-05"), "Net Sentiment"] == pytest.approx(
        100 * (9 - 7) / 28
    )
    assert daily.loc[pd.Timestamp("2026-01-05"), "Friction Index"] == pytest.approx(
        100 * 4 / 28
    )
    assert daily.loc[pd.Timestamp("2026-01-05"), "Emotional Density"] == pytest.approx(
        100 * (28 - 8) / 28
    )
    assert daily.loc[pd.Timestamp("2026-01-05"), "Fear %"] == pytest.approx(25)
    assert daily.loc[pd.Timestamp("2026-01-06"), "Net Sentiment"] == 0
    assert daily.loc[pd.Timestamp("2026-01-06"), "Fear %"] == 0


def test_market_frame_uses_trading_session_rolling_means_and_short_ma_periods():
    dates = pd.bdate_range("2026-01-05", periods=12)
    records = [
        _record(
            date.date().isoformat(),
            sample_count=100,
            Euphoria=50 + index,
            Fear=50 - index,
        )
        for index, date in enumerate(dates)
    ]
    closes = np.arange(100, 112)
    prices = pd.DataFrame(
        {"Close": closes, "High": closes + 2, "Low": closes - 2},
        index=dates,
    )

    frame = build_sentiment_market_frame(records, prices)

    assert frame["Net Sentiment (10d)"].iloc[9] == pytest.approx(9)
    assert frame["Net Sentiment (10d)"].iloc[10] == pytest.approx(11)
    assert frame["SMA_25"].isna().all()
    assert frame["Peak Warning"].dtype == bool
    assert frame["Bottom Reversal"].dtype == bool


@pytest.mark.parametrize("date_format", ["seconds", "timezone"])
def test_market_merge_normalizes_datetime_unit_and_timezone(date_format):
    dates = pd.bdate_range("2026-02-02", periods=3)
    if date_format == "seconds":
        price_index = dates.astype("datetime64[s]")
    else:
        price_index = dates.tz_localize("Asia/Tokyo")
    records = [
        _record(
            date.date().isoformat(),
            sample_count=10,
            Euphoria=5,
            Fear=5,
        )
        for date in dates
    ]
    prices = pd.DataFrame(
        {"Close": [100.0, 101.0, 102.0]},
        index=price_index,
    )

    frame = build_sentiment_market_frame(records, prices)

    assert str(frame.index.dtype) == "datetime64[ns]"
    assert frame.index.equals(pd.DatetimeIndex(dates).astype("datetime64[ns]"))
    assert len(frame) == len(dates)


def test_signal_flags_use_full_period_percentiles_and_direction():
    peak_values = pd.Series([50] * 86 + [100] * 10 + [99], dtype=float)
    peak = add_sentiment_signal_flags(
        pd.DataFrame({"Net Sentiment (10d)": peak_values})
    )
    bottom_values = pd.Series([100] * 86 + [0] * 10 + [1], dtype=float)
    bottom = add_sentiment_signal_flags(
        pd.DataFrame({"Net Sentiment (10d)": bottom_values})
    )

    assert peak["Peak Warning"].iloc[-1]
    assert not peak["Bottom Reversal"].iloc[-1]
    assert bottom["Bottom Reversal"].iloc[-1]
    assert not bottom["Peak Warning"].iloc[-1]


@pytest.mark.parametrize(
    ("name", "value", "expected_value", "expected_state"),
    [
        ("Net Sent (10d)", -50, -30, "Bearish / Low"),
        ("Net Sent (10d)", 10, 10, "Neutral / Weak"),
        ("Fear Share (10d)", 8, 8, "Low Fear"),
        ("Fear Share (10d)", 16, 16, "Elevated Fear"),
        ("Friction Idx", 15, 15, "Mixed Views"),
        ("Emo. Density", 60, 60, "High Density"),
    ],
)
def test_gauge_clipping_and_state_boundaries(
    name, value, expected_value, expected_state
):
    assert clip_sentiment_gauge_value(name, value) == expected_value
    assert sentiment_gauge_state(name, value) == expected_state


def test_percentile_rank_and_invalid_gauge_inputs():
    assert sentiment_percentile_rank(pd.Series([-10, 0, 10])) == pytest.approx(100)
    assert sentiment_percentile_rank(pd.Series([np.nan])) == 0
    with pytest.raises(ValueError, match="未定義"):
        clip_sentiment_gauge_value("unknown", 1)
    with pytest.raises(ValueError, match="有限"):
        clip_sentiment_gauge_value("Net Sent (10d)", np.nan)


def test_sentiment_card_layout_and_png_dimensions(monkeypatch):
    dates = pd.bdate_range("2026-01-05", periods=12)
    records = [
        _record(
            date.date().isoformat(),
            sample_count=100,
            Euphoria=50 + index,
            Fear=50 - index,
            Mockery=10,
            Anger=5,
            Calm=35,
        )
        for index, date in enumerate(dates)
    ]
    frame = build_sentiment_market_frame(
        records,
        pd.DataFrame(
            {
                "Close": np.arange(100, 112),
                "High": np.arange(102, 114),
                "Low": np.arange(98, 110),
            },
            index=dates,
        ),
    )

    figure = build_postprime_sentiment_card_figure(frame)
    assert figure.layout.width == POSTPRIME_STOCK_CARD_WIDTH == 1600
    assert figure.layout.height == POSTPRIME_STOCK_CARD_HEIGHT == 900
    assert figure.layout.title.text.endswith("(2026-01-20)")
    assert "NIKKEI 225 x YOUTUBE SENTIMENT" in figure.layout.title.text
    assert "86.7%" in {annotation.text for annotation in figure.layout.annotations}
    annotations = list(figure.layout.annotations)
    annotation_labels = {annotation.text for annotation in annotations}
    assert {
        "Fear % (10d)",
        "Euphoria % (10d)",
        "Mock+Anger % (10d)",
        "Net Sent (10d)",
        "Friction (10d)",
    }.issubset(annotation_labels)
    fear_legend = next(
        annotation
        for annotation in annotations
        if annotation.text == "Fear % (10d)" and annotation.y < 0.5
    )
    net_legend = next(
        annotation
        for annotation in annotations
        if annotation.text == "Net Sent (10d)" and annotation.y < 0.3
    )
    assert fear_legend.y == pytest.approx(0.465)
    assert net_legend.y == pytest.approx(0.245)
    assert figure.layout.yaxis2.domain == (0.3, 0.44)
    assert figure.layout.yaxis3.domain == (0.08, 0.22)
    assert fear_legend.y > figure.layout.yaxis2.domain[1]
    assert fear_legend.y < figure.layout.yaxis.domain[0]
    assert net_legend.y > figure.layout.yaxis3.domain[1]
    assert net_legend.y < figure.layout.yaxis2.domain[0]
    assert all(
        not trace.showlegend
        for trace in figure.data
        if trace.name
        in {
            "Fear % (10d)",
            "Euphoria % (10d)",
            "Mock+Anger % (10d)",
            "Net Sent (10d)",
            "Friction (10d)",
        }
    )
    assert len(
        [shape for shape in figure.layout.shapes if shape.type == "path"]
    ) >= len(SENTIMENT_GAUGES) * 3

    rendered = {}

    def fake_to_image(self, **kwargs):
        rendered.update(kwargs)
        return b"sentiment-card-png"

    monkeypatch.setattr(go.Figure, "to_image", fake_to_image)
    assert render_postprime_sentiment_card_png(frame) == b"sentiment-card-png"
    assert rendered == {
        "format": "png",
        "width": 1600,
        "height": 900,
        "scale": 1,
    }


def test_fetch_nikkei_prices_requests_the_inclusive_history_period(monkeypatch):
    observed = {}
    dates = pd.to_datetime(["2026-01-05"])
    prices = pd.DataFrame(
        {
            ("Close", "^N225"): [100.0],
            ("High", "^N225"): [105.0],
            ("Low", "^N225"): [95.0],
        },
        index=dates,
    )
    prices.columns = pd.MultiIndex.from_tuples(prices.columns)

    def fake_download(ticker, **kwargs):
        observed["ticker"] = ticker
        observed.update(kwargs)
        return prices

    monkeypatch.setattr("yfinance.download", fake_download)

    result = fetch_nikkei_prices("2026-01-05", "2026-01-05")

    assert observed["ticker"] == "^N225"
    assert observed["start"] == "2026-01-05"
    assert observed["end"] == "2026-01-06"
    assert result.iloc[0].to_dict() == {
        "Close": 100.0,
        "High": 105.0,
        "Low": 95.0,
    }
