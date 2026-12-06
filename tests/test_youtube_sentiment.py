import csv
import io
import urllib.error
from datetime import datetime, timezone
from typing import Any

import pytest

from youtube_sentiment import (
    YouTubeSentimentError,
    calculate_sentiment_metrics,
    classify_comments_batch,
    fetch_json,
    filter_channel_videos,
    get_latest_video,
    get_recent_videos,
    get_video_stats_and_comments,
    filter_channel_videos,
    save_sentiment_history,
    scan_channels,
    summarize_scan_errors,
    to_jst_published_date,
)


def test_calculate_sentiment_metrics():
    result = calculate_sentiment_metrics(
        {
            "Euphoria": 3,
            "Fear": 1,
            "Mockery": 2,
            "Anger": 1,
            "Calm": 3,
        }
    )

    assert result == {
        "net_sentiment": 20.0,
        "friction_index": 30.0,
        "emotional_density": 70.0,
        "total": 10,
    }


def test_calculate_sentiment_metrics_with_zero_total():
    result = calculate_sentiment_metrics(
        {
            "Euphoria": 0,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 0,
            "Calm": 0,
        }
    )

    assert result == {
        "net_sentiment": 0.0,
        "friction_index": 0.0,
        "emotional_density": 0.0,
        "total": 0,
    }


def test_calculate_sentiment_metrics_rounds_to_one_decimal_place():
    result = calculate_sentiment_metrics(
        {
            "Euphoria": 1,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 1,
            "Calm": 1,
        }
    )

    assert result == {
        "net_sentiment": 33.3,
        "friction_index": 33.3,
        "emotional_density": 66.7,
        "total": 3,
    }


def test_to_jst_published_date_converts_utc_to_jst_date():
    assert to_jst_published_date("2026-01-01T18:00:00Z") == "2026-01-02"


def test_filter_channel_videos_applies_channel_rules_in_jst():
    videos = [
        {
            "video_id": "wednesday-low",
            "title": "市況解説",
            "published_at": "2026-01-06T15:00:00Z",
            "view_count": 100,
        },
        {
            "video_id": "wednesday-top",
            "title": "市況まとめ",
            "published_at": "2026-01-06T16:00:00Z",
            "view_count": 200,
        },
        {
            "video_id": "friday",
            "title": "相場展望",
            "published_at": "2026-01-08T15:00:00Z",
            "view_count": 50,
        },
        {
            "video_id": "thursday",
            "title": "市況解説",
            "published_at": "2026-01-07T15:00:00Z",
            "view_count": 500,
        },
        {
            "video_id": "seminar",
            "title": "セミナー",
            "published_at": "2026-01-06T17:00:00Z",
            "view_count": 1000,
        },
        {
            "video_id": "highlight",
            "title": "ハイライト",
            "published_at": "2026-01-08T16:00:00Z",
            "view_count": 1000,
        },
    ]

    assert [
        video["video_id"]
        for video in filter_channel_videos("bull_asakura", videos)
    ] == ["wednesday-top", "friday"]
    assert filter_channel_videos("bear_buffett", videos) == videos
    assert [
        video["video_id"]
        for video in filter_channel_videos(
            "entertainer_kamioka",
            [
                {"video_id": "excluded", "title": "帝王学の話"},
                {"video_id": "kept", "title": "相場解説"},
            ],
        )
    ] == ["kept"]


def test_scan_channels_returns_timeseries_fields(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "youtube_sentiment.HISTORY_PATH",
        tmp_path / "scan-history.csv",
    )
    monkeypatch.setattr(
        "youtube_sentiment.CHANNELS",
        {
            "bull_asakura": {
                "name": "テストチャンネル",
                "channel_id": "UCtest-channel-id",
            }
        },
    )

    def fake_get_recent_videos(channel_id, api_key, days, exclude_video_ids):
        assert channel_id == "UCtest-channel-id"
        assert api_key == "youtube-key"
        assert days == 30
        assert exclude_video_ids == set()
        return [
            {
                "video_id": "video-1",
                "title": "テスト動画",
                "published_at": "2026-01-01T18:00:00Z",
            }
        ]

    def fake_get_video_stats(video_id, api_key):
        assert video_id == "video-1"
        assert api_key == "youtube-key"
        return {"viewCount": "123", "commentCount": "9"}

    def fake_get_video_comments(video_id, api_key, max_comments):
        assert video_id == "video-1"
        assert api_key == "youtube-key"
        assert max_comments == 30
        return ["テストコメント"]

    def fake_classify_comments_batch(channel_name, title, comments, api_key):
        assert channel_name == "テストチャンネル"
        assert title == "テスト動画"
        assert comments == ["テストコメント"]
        assert api_key == "gemini-key"
        return {
            "Euphoria": 1,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 0,
            "Calm": 0,
            "comment_details": [],
        }

    monkeypatch.setattr(
        "youtube_sentiment.get_recent_videos",
        fake_get_recent_videos,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_stats",
        fake_get_video_stats,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_comments",
        fake_get_video_comments,
    )
    monkeypatch.setattr(
        "youtube_sentiment.classify_comments_batch",
        fake_classify_comments_batch,
    )

    result = scan_channels("youtube-key", "gemini-key")[0]

    required_fields = {
        "published_at",
        "published_date",
        "scanned_at",
        "channel_key",
        "channel_name",
        "video_id",
        "video_title",
        "view_count",
        "comment_total_youtube",
        "sample_count",
        "Euphoria",
        "Fear",
        "Mockery",
        "Anger",
        "Calm",
        "net_sentiment",
        "friction_index",
        "emotional_density",
    }
    assert required_fields <= result.keys()
    assert result["published_date"] == "2026-01-02"
    assert result["scanned_at"].endswith("+09:00")
    assert result["channel_key"] == "bull_asakura"
    assert result["channel_name"] == "テストチャンネル"
    assert result["video_title"] == "テスト動画"
    assert result["view_count"] == 123
    assert result["comment_total_youtube"] == 9
    assert result["sample_count"] == 1
    assert isinstance(result["net_sentiment"], float)


def test_asakura_scan_classifies_only_highest_view_video_per_jst_day(
    monkeypatch,
    tmp_path,
    capsys,
):
    monkeypatch.setattr(
        "youtube_sentiment.HISTORY_PATH",
        tmp_path / "scan-history.csv",
    )
    monkeypatch.setattr(
        "youtube_sentiment.CHANNELS",
        {
            "bull_asakura": {
                "name": "朝倉テスト",
                "channel_id": "UCtest-channel-id",
            }
        },
    )
    videos = [
        {
            "video_id": "lower-views",
            "title": "市況解説",
            "published_at": "2026-01-06T15:00:00Z",
        },
        {
            "video_id": "higher-views",
            "title": "市況まとめ",
            "published_at": "2026-01-06T16:00:00Z",
        },
        {
            "video_id": "excluded-seminar",
            "title": "セミナー",
            "published_at": "2026-01-06T17:00:00Z",
        },
    ]
    monkeypatch.setattr(
        "youtube_sentiment.get_recent_videos",
        lambda *args, **kwargs: videos,
    )
    stats_calls = []
    comment_calls = []

    def fake_get_video_stats(video_id, api_key):
        stats_calls.append(video_id)
        return {
            "viewCount": "200" if video_id == "higher-views" else "100",
            "commentCount": "1",
        }

    def fake_get_video_comments(video_id, api_key, max_comments):
        comment_calls.append(video_id)
        return ["コメント"]

    monkeypatch.setattr("youtube_sentiment.get_video_stats", fake_get_video_stats)
    monkeypatch.setattr(
        "youtube_sentiment.get_video_comments",
        fake_get_video_comments,
    )
    monkeypatch.setattr(
        "youtube_sentiment.classify_comments_batch",
        lambda *args: {
            "Euphoria": 1,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 0,
            "Calm": 0,
            "comment_details": [],
        },
    )

    records = scan_channels(
        "youtube-key",
        "gemini-key",
        gemini_request_interval=0,
    )

    assert stats_calls == ["lower-views", "higher-views"]
    assert comment_calls == ["higher-views"]
    assert [record["video_id"] for record in records] == ["higher-views"]
    assert "2026-01-07:higher-views(200)" in capsys.readouterr().out


def test_scan_and_save_keeps_same_day_videos_as_separate_records(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        "youtube_sentiment.HISTORY_PATH",
        tmp_path / "scan-history.csv",
    )
    monkeypatch.setattr(
        "youtube_sentiment.CHANNELS",
        {
            "bear_buffett": {
                "name": "テストチャンネル",
                "channel_id": "UCtest-channel-id",
            }
        },
    )

    def fake_get_recent_videos(channel_id, api_key, days, exclude_video_ids):
        assert channel_id == "UCtest-channel-id"
        assert api_key == "youtube-key"
        assert days == 30
        assert exclude_video_ids == set()
        return [
            {
                "video_id": video_id,
                "title": f"動画 {video_id}",
                "published_at": f"2026-01-01T{hour}:00:00Z",
            }
            for video_id, hour in (("video-1", "01"), ("video-2", "08"))
        ]

    def fake_get_video_stats(video_id, api_key):
        assert api_key == "youtube-key"
        return {"viewCount": "100", "commentCount": "1"}

    def fake_get_video_comments(video_id, api_key, max_comments):
        assert api_key == "youtube-key"
        assert max_comments == 30
        return [f"コメント {video_id}"]

    def fake_classify_comments_batch(channel_name, title, comments, api_key):
        assert channel_name == "テストチャンネル"
        assert title in {"動画 video-1", "動画 video-2"}
        assert len(comments) == 1
        assert api_key == "gemini-key"
        return {
            "Euphoria": 1,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 0,
            "Calm": 0,
            "comment_details": [],
        }

    monkeypatch.setattr(
        "youtube_sentiment.get_recent_videos",
        fake_get_recent_videos,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_stats",
        fake_get_video_stats,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_comments",
        fake_get_video_comments,
    )
    monkeypatch.setattr(
        "youtube_sentiment.classify_comments_batch",
        fake_classify_comments_batch,
    )
    sleep_calls = []
    monkeypatch.setattr("youtube_sentiment.time.sleep", sleep_calls.append)

    records = scan_channels("youtube-key", "gemini-key", days=30)
    history_path = tmp_path / "sentiment_history.csv"
    status = save_sentiment_history(records, history_path)

    with history_path.open("r", newline="", encoding="utf-8") as history_file:
        rows = list(csv.DictReader(history_file))

    assert len(records) == 2
    assert len(sleep_calls) == 1
    assert 0 < sleep_calls[0] <= 2
    assert status == {"added": 2, "updated": 0, "total": 2}
    assert {(row["channel_key"], row["video_id"]) for row in rows} == {
        ("bear_buffett", "video-1"),
        ("bear_buffett", "video-2"),
    }
    assert {row["published_date"] for row in rows} == {"2026-01-01"}
    assert len({row["scanned_at"] for row in rows}) == 1
    assert all(row["scanned_at"].endswith("+09:00") for row in rows)
    assert all(
        row[field] != ""
        for row in rows
        for field in (
            "Euphoria",
            "Fear",
            "Mockery",
            "Anger",
            "Calm",
            "net_sentiment",
            "friction_index",
            "emotional_density",
        )
    )


def test_scan_skips_saved_videos_unless_force_refresh_is_enabled(
    monkeypatch,
    tmp_path,
):
    history_path = tmp_path / "sentiment_history.csv"
    monkeypatch.setattr("youtube_sentiment.HISTORY_PATH", history_path)
    saved_record = _history_record(
        "saved-video",
        "2026-01-01",
        "2026-01-02T10:00:00+09:00",
    )
    saved_record["channel_key"] = "bear_buffett"
    save_sentiment_history([saved_record], history_path)
    monkeypatch.setattr(
        "youtube_sentiment.CHANNELS",
        {
            "bear_buffett": {
                "name": "テストチャンネル",
                "channel_id": "UCtest-channel-id",
            }
        },
    )
    exclude_calls = []

    def fake_get_recent_videos(channel_id, api_key, days, exclude_video_ids):
        assert channel_id == "UCtest-channel-id"
        assert api_key == "youtube-key"
        assert days == 30
        exclude_calls.append(exclude_video_ids)
        return [
            {
                "video_id": video_id,
                "title": f"動画 {video_id}",
                "published_at": "2026-01-01T01:00:00Z",
            }
            for video_id in ("saved-video", "new-video")
        ]

    monkeypatch.setattr(
        "youtube_sentiment.get_recent_videos",
        fake_get_recent_videos,
    )
    stats_calls = []
    classification_calls = []

    def fake_get_video_stats(video_id, api_key):
        assert api_key == "youtube-key"
        stats_calls.append(video_id)
        return {"viewCount": "100", "commentCount": "1"}

    def fake_get_video_comments(video_id, api_key, max_comments):
        assert api_key == "youtube-key"
        assert max_comments == 30
        return ["コメント"]

    def fake_classify_comments_batch(channel_name, title, comments, api_key):
        assert channel_name == "テストチャンネル"
        assert comments == ["コメント"]
        assert api_key == "gemini-key"
        classification_calls.append(title)
        return {
            "Euphoria": 1,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 0,
            "Calm": 0,
            "comment_details": [],
        }

    monkeypatch.setattr(
        "youtube_sentiment.get_video_stats",
        fake_get_video_stats,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_comments",
        fake_get_video_comments,
    )
    monkeypatch.setattr(
        "youtube_sentiment.classify_comments_batch",
        fake_classify_comments_batch,
    )

    incremental_results = scan_channels(
        "youtube-key",
        "gemini-key",
        gemini_request_interval=0,
    )
    assert [record["video_id"] for record in incremental_results] == ["new-video"]
    assert exclude_calls == [{"saved-video"}]
    assert stats_calls == ["new-video"]
    assert classification_calls == ["動画 new-video"]

    stats_calls.clear()
    classification_calls.clear()
    refreshed_results = scan_channels(
        "youtube-key",
        "gemini-key",
        force_refresh=True,
        gemini_request_interval=0,
    )
    assert [record["video_id"] for record in refreshed_results] == [
        "saved-video",
        "new-video",
    ]
    assert exclude_calls == [{"saved-video"}, set()]
    assert stats_calls == ["saved-video", "new-video"]
    assert classification_calls == ["動画 saved-video", "動画 new-video"]


def test_scan_keeps_successful_videos_when_another_video_fails(
    monkeypatch,
    tmp_path,
):
    history_path = tmp_path / "sentiment_history.csv"
    monkeypatch.setattr("youtube_sentiment.HISTORY_PATH", history_path)
    monkeypatch.setattr(
        "youtube_sentiment.CHANNELS",
        {
            "bear_buffett": {
                "name": "テストチャンネル",
                "channel_id": "UCtest-channel-id",
            }
        },
    )

    def fake_get_recent_videos(channel_id, api_key, days, exclude_video_ids):
        assert channel_id == "UCtest-channel-id"
        assert api_key == "youtube-key"
        assert days == 30
        assert exclude_video_ids == set()
        return [
            {
                "video_id": video_id,
                "title": f"動画 {video_id}",
                "published_at": "2026-01-01T01:00:00Z",
            }
            for video_id in ("failed-video", "successful-video")
        ]

    def fake_get_video_stats(video_id, api_key):
        assert api_key == "youtube-key"
        if video_id == "failed-video":
            raise YouTubeSentimentError("一時的なAPIエラー")
        return {"viewCount": "100", "commentCount": "1"}

    def fake_get_video_comments(video_id, api_key, max_comments):
        assert api_key == "youtube-key"
        assert max_comments == 30
        return ["コメント"]

    monkeypatch.setattr(
        "youtube_sentiment.get_recent_videos",
        fake_get_recent_videos,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_stats",
        fake_get_video_stats,
    )
    monkeypatch.setattr(
        "youtube_sentiment.get_video_comments",
        fake_get_video_comments,
    )

    def fake_classify_comments_batch(channel_name, title, comments, api_key):
        assert channel_name == "テストチャンネル"
        assert title == "動画 successful-video"
        assert comments == ["コメント"]
        assert api_key == "gemini-key"
        return {
            "Euphoria": 1,
            "Fear": 0,
            "Mockery": 0,
            "Anger": 0,
            "Calm": 0,
            "comment_details": [],
        }

    monkeypatch.setattr(
        "youtube_sentiment.classify_comments_batch",
        fake_classify_comments_batch,
    )

    results = scan_channels(
        "youtube-key",
        "gemini-key",
        gemini_request_interval=0,
    )
    successful_records = [result for result in results if "error" not in result]
    status = save_sentiment_history(successful_records, history_path)

    with history_path.open("r", newline="", encoding="utf-8") as history_file:
        rows = list(csv.DictReader(history_file))

    assert [result["video_id"] for result in results if "error" in result] == [
        "failed-video"
    ]
    assert [row["video_id"] for row in rows] == ["successful-video"]
    assert status == {"added": 1, "updated": 0, "total": 1}


def _history_record(
    video_id: str,
    published_date: str,
    scanned_at: str,
) -> dict[str, Any]:
    return {
        "published_at": f"{published_date}T00:00:00Z",
        "published_date": published_date,
        "scanned_at": scanned_at,
        "channel_key": "bull_asakura",
        "channel_name": "テストチャンネル",
        "video_id": video_id,
        "video_title": f"動画 {video_id}",
        "view_count": 100,
        "comment_total_youtube": 10,
        "sample_count": 3,
        "Euphoria": 1,
        "Fear": 0,
        "Mockery": 1,
        "Anger": 0,
        "Calm": 1,
        "net_sentiment": 33.3,
        "friction_index": 33.3,
        "emotional_density": 66.7,
    }


def test_save_sentiment_history_upserts_and_sorts_records(tmp_path):
    history_path = tmp_path / "data" / "sentiment_history.csv"
    first = _history_record(
        "video-later",
        "2026-01-03",
        "2026-01-04T10:00:00+09:00",
    )
    older = _history_record(
        "video-earlier",
        "2026-01-01",
        "2026-01-02T10:00:00+09:00",
    )

    first_save = save_sentiment_history([first, older], history_path)
    updated = {
        **first,
        "scanned_at": "2026-01-05T10:00:00+09:00",
        "sample_count": 4,
        "Euphoria": 2,
        "net_sentiment": 50.0,
    }
    second_save = save_sentiment_history([updated], history_path)
    stale = {
        **first,
        "scanned_at": "2026-01-03T10:00:00+09:00",
        "sample_count": 99,
    }
    stale_save = save_sentiment_history([stale], history_path)

    with history_path.open("r", newline="", encoding="utf-8") as history_file:
        rows = list(csv.DictReader(history_file))

    assert first_save == {"added": 2, "updated": 0, "total": 2}
    assert second_save == {"added": 0, "updated": 1, "total": 2}
    assert stale_save == {"added": 0, "updated": 0, "total": 2}
    assert [row["video_id"] for row in rows] == ["video-earlier", "video-later"]
    assert rows[1]["scanned_at"] == "2026-01-05T10:00:00+09:00"
    assert rows[1]["sample_count"] == "4"
    assert rows[1]["net_sentiment"] == "50.0"


def test_summarize_scan_errors_groups_repeated_channel_reasons():
    assert summarize_scan_errors(
        [
            {"name": "テストチャンネル", "error": "HTTP 429"},
            {"name": "テストチャンネル", "error": "HTTP 429"},
            {"name": "別チャンネル", "error": "接続失敗"},
        ]
    ) == [
        ("テストチャンネル", "HTTP 429", 2),
        ("別チャンネル", "接続失敗", 1),
    ]


def test_fetch_json_logs_youtube_error_details_without_api_key(monkeypatch, capsys):
    api_key = "private-api-key"
    response_body = (
        b'{"error":{"message":"Daily Limit Exceeded",'
        b'"errors":[{"reason":"quotaExceeded","location":"key",'
        b'"message":"Request quota exceeded"}]}}'
    )

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            403,
            "Forbidden",
            {},
            io.BytesIO(response_body),
        )

    monkeypatch.setattr("youtube_sentiment.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("youtube_sentiment.API_REQUEST_INTERVAL_SECONDS", 0)

    with pytest.raises(YouTubeSentimentError):
        fetch_json(
            f"https://www.googleapis.com/youtube/v3/videos?key={api_key}"
        )

    output = capsys.readouterr().out
    assert "Daily Limit Exceeded" in output
    assert "quotaExceeded" in output
    assert "Request quota exceeded" in output
    assert api_key not in output
    assert "key=" not in output


def test_fetch_json_logs_first_500_characters_for_non_json_youtube_error(
    monkeypatch,
    capsys,
):
    response_body = b"x" * 600

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            502,
            "Bad Gateway",
            {},
            io.BytesIO(response_body),
        )

    monkeypatch.setattr("youtube_sentiment.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("youtube_sentiment.API_REQUEST_INTERVAL_SECONDS", 0)

    def fake_sleep(seconds):
        assert seconds > 0

    monkeypatch.setattr("youtube_sentiment.time.sleep", fake_sleep)

    with pytest.raises(YouTubeSentimentError):
        fetch_json("https://www.googleapis.com/youtube/v3/videos?key=test-key")

    output = capsys.readouterr().out
    assert "non-JSON response: " + "x" * 500 in output
    assert "x" * 501 not in output


def test_fetch_json_retries_http_429_with_exponential_backoff(monkeypatch):
    calls = []
    delays = []

    class FakeResponse:
        status = 200

        def read(self):
            return b'{"ok": true}'

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return exc_type is None and exc_value is None and traceback is None

    def fake_urlopen(request, timeout):
        assert timeout == 30
        calls.append(request.full_url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(
                request.full_url,
                429,
                "Too Many Requests",
                {},
                io.BytesIO(b"rate limited"),
            )
        return FakeResponse()

    monkeypatch.setattr("youtube_sentiment.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("youtube_sentiment.time.sleep", delays.append)
    monkeypatch.setattr("youtube_sentiment.API_REQUEST_INTERVAL_SECONDS", 0)

    result = fetch_json("https://generativelanguage.googleapis.com/test")

    assert result == {"ok": True}
    assert len(calls) == 3
    assert delays == [1.0, 2.0]


def test_fetch_json_retries_connection_errors(monkeypatch):
    calls = []
    delays = []

    class FakeResponse:
        status = 200

        def read(self):
            return b'{"ok": true}'

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return exc_type is None and exc_value is None and traceback is None

    def fake_urlopen(request, timeout):
        assert timeout == 30
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("temporary connection failure")
        return FakeResponse()

    monkeypatch.setattr("youtube_sentiment.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("youtube_sentiment.time.sleep", delays.append)
    monkeypatch.setattr("youtube_sentiment.API_REQUEST_INTERVAL_SECONDS", 0)

    result = fetch_json("https://generativelanguage.googleapis.com/test")

    assert result == {"ok": True}
    assert len(calls) == 2
    assert delays == [1.0]


def test_fetch_json_spaces_separate_api_requests(monkeypatch):
    clock = [0.0]
    delays = []

    class FakeResponse:
        status = 200

        def read(self):
            return b'{"ok": true}'

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    def fake_sleep(seconds):
        delays.append(seconds)
        clock[0] += seconds

    def fake_urlopen(request, timeout):
        clock[0] += 0.1
        return FakeResponse()

    monkeypatch.setattr("youtube_sentiment.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("youtube_sentiment.time.sleep", fake_sleep)
    monkeypatch.setattr(
        "youtube_sentiment.API_REQUEST_INTERVAL_SECONDS",
        0.5,
    )
    monkeypatch.setattr("youtube_sentiment._last_api_request_at", None)
    monkeypatch.setattr("youtube_sentiment.urllib.request.urlopen", fake_urlopen)

    fetch_json("https://generativelanguage.googleapis.com/first")
    fetch_json("https://generativelanguage.googleapis.com/second")

    assert delays == pytest.approx([0.4])


def test_get_latest_video(monkeypatch):
    captured = {}

    def fake_fetch_json(url):
        captured["url"] = url
        return {
            "items": [
                {
                    "snippet": {
                        "resourceId": {"videoId": "video-1"},
                        "title": "Latest title",
                        "publishedAt": "2026-11-28T00:00:00Z",
                    }
                }
            ]
        }

    monkeypatch.setattr(
        "youtube_sentiment.fetch_json",
        fake_fetch_json,
    )

    result = get_latest_video("UCtest-channel-id", "youtube-key")

    assert result["video_id"] == "video-1"
    assert "playlistId=UUtest-channel-id" in captured["url"]


def test_get_recent_videos_filters_to_public_videos_in_date_window(monkeypatch):
    responses = [
        {
            "items": [
                {
                    "snippet": {
                        "resourceId": {"videoId": "video-1"},
                        "title": "playlist title 1",
                        "publishedAt": "2026-01-30T00:00:00Z",
                    }
                },
                {
                    "snippet": {
                        "resourceId": {"videoId": "video-2"},
                        "title": "playlist title 2",
                        "publishedAt": "2026-01-29T00:00:00Z",
                    }
                },
                {
                    "snippet": {
                        "resourceId": {"videoId": "old-video"},
                        "title": "古い動画",
                        "publishedAt": "2026-01-01T11:59:59Z",
                    }
                },
            ]
        },
        {
            "items": [
                {
                    "id": "video-1",
                    "snippet": {
                        "title": "公開動画1",
                        "publishedAt": "2026-01-30T00:00:00Z",
                    },
                    "status": {"privacyStatus": "public"},
                },
                {
                    "id": "video-2",
                    "snippet": {
                        "title": "限定公開動画",
                        "publishedAt": "2026-01-29T00:00:00Z",
                    },
                    "status": {"privacyStatus": "unlisted"},
                },
            ]
        },
    ]
    monkeypatch.setattr("youtube_sentiment.fetch_json", lambda url: responses.pop(0))

    videos = get_recent_videos(
        "UCtest-channel-id",
        "youtube-key",
        days=30,
        now=datetime(2026, 1, 31, 12, 0, tzinfo=timezone.utc),
    )

    assert videos == [
        {
            "video_id": "video-1",
            "title": "公開動画1",
            "published_at": "2026-01-30T00:00:00Z",
        }
    ]
    assert responses == []


def test_get_recent_videos_skips_metadata_lookup_for_saved_ids(monkeypatch):
    calls = []

    def fake_fetch_json(url):
        calls.append(url)
        return {
            "items": [
                {
                    "snippet": {
                        "resourceId": {"videoId": "saved-video"},
                        "title": "保存済み動画",
                        "publishedAt": "2026-01-30T00:00:00Z",
                    }
                }
            ]
        }

    monkeypatch.setattr("youtube_sentiment.fetch_json", fake_fetch_json)

    videos = get_recent_videos(
        "UCtest-channel-id",
        "youtube-key",
        days=30,
        now=datetime(2026, 1, 31, 12, 0, tzinfo=timezone.utc),
        exclude_video_ids={"saved-video"},
    )

    assert videos == []
    assert len(calls) == 1
    assert "playlistItems" in calls[0]


def test_get_video_stats_and_comments(monkeypatch):
    responses = [
        {"items": [{"statistics": {"viewCount": "123", "commentCount": "4"}}]},
        {
            "items": [
                {
                    "snippet": {
                        "topLevelComment": {
                            "snippet": {"textDisplay": "  strong market  "}
                        }
                    }
                },
                {
                    "snippet": {
                        "topLevelComment": {
                            "snippet": {"textDisplay": None}
                        }
                    }
                },
            ]
        },
    ]

    monkeypatch.setattr(
        "youtube_sentiment.fetch_json",
        lambda url: responses.pop(0),
    )

    stats, comments = get_video_stats_and_comments(
        "video-1",
        "youtube-key",
        max_comments=30,
    )

    assert stats["viewCount"] == "123"
    assert comments == ["strong market"]


def test_classify_comments_batch(monkeypatch):
    def fake_fetch_json(url, payload):
        assert "gemini-key" in url
        assert "/gemini-3.1-flash-lite:" in url
        assert payload["generationConfig"]["response_mime_type"] == "application/json"
        system_text = payload["system_instruction"]["parts"][0]["text"]
        assert "Euphoria: 相場上昇・利益・強気予想" in system_text
        assert "Fear: 暴落懸念" in system_text
        assert "ちゃお" in system_text
        assert "顔文字（^^、😂など）だけでMockeryと判断しない" in system_text
        assert payload["generationConfig"]["response_schema"]["properties"]["classifications"][
            "items"
        ]["properties"]["label"]["enum"] == [
            "Euphoria",
            "Fear",
            "Mockery",
            "Anger",
            "Calm",
        ]
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    '{"Euphoria": 1, "Fear": 1, "Mockery": 1, '
                                    '"Anger": 1, "Calm": 1, '
                                    '"classifications": ['
                                    '{"index": 1, "label": "Euphoria", "reason": "利益期待"}, '
                                    '{"index": 2, "label": "Fear", "reason": "暴落不安"}, '
                                    '{"index": 3, "label": "Mockery", "reason": "皮肉"}, '
                                    '{"index": 4, "label": "Anger", "reason": "強い批判"}, '
                                    '{"index": 5, "label": "Calm", "reason": "感謝と挨拶"}'
                                    ']}'
                                )
                            }
                        ]
                    }
                }
            ]
        }

    monkeypatch.setattr(
        "youtube_sentiment.fetch_json",
        fake_fetch_json,
    )

    result = classify_comments_batch(
        "チャンネル",
        "動画",
        [
            "株価上昇で利益が期待できる",
            "暴落が怖くて不安",
            "また予想を外したね",
            "配信者の発言に強く不満",
            "いつもありがとうございます",
        ],
        "gemini-key",
    )

    assert {key: result[key] for key in ("Euphoria", "Fear", "Mockery", "Anger", "Calm")} == {
        "Euphoria": 1,
        "Fear": 1,
        "Mockery": 1,
        "Anger": 1,
        "Calm": 1,
    }
    assert result["comment_details"] == [
        {
            "index": 1,
            "text": "株価上昇で利益が期待できる",
            "label": "Euphoria",
            "reason": "利益期待",
        },
        {"index": 2, "text": "暴落が怖くて不安", "label": "Fear", "reason": "暴落不安"},
        {"index": 3, "text": "また予想を外したね", "label": "Mockery", "reason": "皮肉"},
        {
            "index": 4,
            "text": "配信者の発言に強く不満",
            "label": "Anger",
            "reason": "強い批判",
        },
        {
            "index": 5,
            "text": "いつもありがとうございます",
            "label": "Calm",
            "reason": "感謝と挨拶",
        },
    ]
