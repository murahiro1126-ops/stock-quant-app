"""YouTube market-sentiment collection and Gemini comment classification."""

from __future__ import annotations

import csv
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()


CHANNELS = {
    "bull_asakura": {
        "name": "朝倉慶のASK1（強気派）",
        "channel_id": "UCax09PmcRoY1R8mfJFBfv0g",
    },
    "bear_buffett": {
        "name": "バフェット太郎（弱気派）",
        "channel_id": "UCQPPXy9LCznUQHHG_kh6Bpg",
    },
    "entertainer_kamioka": {
        "name": "上岡正明（風見鶏・エンタメ派）",
        "channel_id": "UC0gvn7xAe2wHtFZYPqsf6bA",
    },
}

EMOTION_KEYS = ("Euphoria", "Fear", "Mockery", "Anger", "Calm")
ASAKURA_EXCLUDED_TITLE_KEYWORDS = ("セミナー", "ハイライト")
KAMIOKA_EXCLUDED_TITLE_KEYWORDS = ("帝王学",)
ASAKURA_ALLOWED_WEEKDAYS = {2, 4}
JST = timezone(timedelta(hours=9), name="JST")
HISTORY_PATH = Path(__file__).resolve().parent / "data" / "sentiment_history.csv"
HISTORY_FIELDS = (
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
    *EMOTION_KEYS,
    "net_sentiment",
    "friction_index",
    "emotional_density",
)
API_MAX_RETRIES = 6
API_RETRY_BASE_SECONDS = 3.0
API_RETRY_MAX_SECONDS = 60.0
API_RETRY_JITTER_SECONDS = 1.0
API_REQUEST_INTERVAL_SECONDS = 0.5
GEMINI_REQUEST_INTERVAL_SECONDS = 2.0
_api_request_lock = threading.Lock()
_last_api_request_at: float | None = None
ProgressCallback = Callable[[dict[str, Any]], None]


class YouTubeSentimentError(RuntimeError):
    """An expected YouTube, Gemini, or configuration error."""


def _is_youtube_data_api_url(url: str) -> bool:
    parsed_url = urllib.parse.urlsplit(url)
    return (
        parsed_url.hostname == "www.googleapis.com"
        and parsed_url.path.startswith("/youtube/v3/")
    )


def _api_name_for_url(url: str) -> str:
    if _is_youtube_data_api_url(url):
        return "YouTube Data API"
    if urllib.parse.urlsplit(url).hostname == "generativelanguage.googleapis.com":
        return "Gemini API"
    return "API"


def _redact_youtube_api_key(value: str, url: str) -> str:
    api_keys = [
        query_value
        for name, query_value in urllib.parse.parse_qsl(
            urllib.parse.urlsplit(url).query
        )
        if name.lower() == "key"
    ]
    for api_key in api_keys:
        if api_key:
            for encoded_key in {
                api_key,
                urllib.parse.quote(api_key, safe=""),
                urllib.parse.quote_plus(api_key),
            }:
                value = value.replace(encoded_key, "[REDACTED]")
    return re.sub(
        r"(?i)([?&]key=)[^&\s\"'<>]+",
        r"\1[REDACTED]",
        value,
    )


def _log_youtube_api_error(url: str, status: int, body: bytes) -> None:
    body_text = body.decode("utf-8", errors="replace")
    try:
        response_data = json.loads(body_text)
    except json.JSONDecodeError:
        preview = _redact_youtube_api_key(body_text, url)[:500]
        print(
            f"YouTube Data API error (HTTP {status}): non-JSON response: {preview}",
            flush=True,
        )
        return

    error = response_data.get("error") if isinstance(response_data, dict) else None
    if not isinstance(error, dict):
        error = {}
    message = error.get("message", "")
    if not isinstance(message, str):
        message = str(message)
    message = _redact_youtube_api_key(message, url)

    raw_errors = error.get("errors", [])
    details = []
    if isinstance(raw_errors, list):
        for raw_detail in raw_errors:
            if not isinstance(raw_detail, dict):
                continue
            detail = {}
            for field in ("reason", "location", "message"):
                value = raw_detail.get(field, "")
                if not isinstance(value, str):
                    value = str(value)
                detail[field] = _redact_youtube_api_key(value, url)
            details.append(detail)

    print(
        f"YouTube Data API error (HTTP {status}): "
        f"error.message={message}; "
        f"error.errors={json.dumps(details, ensure_ascii=False)}",
        flush=True,
    )


def calculate_sentiment_metrics(emotions: dict[str, Any]) -> dict[str, float | int]:
    """Calculate normalized sentiment metrics from five emotion counts."""
    counts = {key: emotions.get(key, 0) for key in EMOTION_KEYS}
    total = sum(counts.values())
    if total == 0:
        return {
            "net_sentiment": 0.0,
            "friction_index": 0.0,
            "emotional_density": 0.0,
            "total": total,
        }

    return {
        "net_sentiment": round(
            (counts["Euphoria"] - counts["Fear"]) / total * 100,
            1,
        ),
        "friction_index": round(
            (counts["Mockery"] + counts["Anger"]) / total * 100,
            1,
        ),
        "emotional_density": round(
            (total - counts["Calm"]) / total * 100,
            1,
        ),
        "total": total,
    }


def to_jst_published_date(published_at: str) -> str:
    """Convert a YouTube ISO publication timestamp to a JST calendar date."""
    parsed = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(JST).date().isoformat()


def filter_channel_videos(
    channel_key: str,
    videos: list[dict[str, Any]],
    *,
    choose_daily_top: bool = True,
) -> list[dict[str, Any]]:
    """Apply channel-specific scan-time rules without changing video records."""
    filtered = []
    for video in videos:
        title = str(video.get("title") or video.get("video_title") or "")
        if channel_key == "bull_asakura":
            if any(
                keyword in title
                for keyword in ASAKURA_EXCLUDED_TITLE_KEYWORDS
            ):
                continue
            published_date = video.get("published_date")
            if not published_date:
                published_at = video.get("published_at")
                if not isinstance(published_at, str):
                    raise ValueError("動画レコードに published_at がありません")
                published_date = to_jst_published_date(published_at)
            if (
                datetime.fromisoformat(str(published_date)).weekday()
                not in ASAKURA_ALLOWED_WEEKDAYS
            ):
                continue
        elif channel_key == "entertainer_kamioka":
            if any(
                keyword in title
                for keyword in KAMIOKA_EXCLUDED_TITLE_KEYWORDS
            ):
                continue
        filtered.append(video)

    if channel_key != "bull_asakura" or not choose_daily_top:
        return filtered

    best_by_date: dict[str, dict[str, Any]] = {}
    for video in filtered:
        published_date = video.get("published_date")
        if not published_date:
            published_date = to_jst_published_date(video["published_at"])
        previous = best_by_date.get(str(published_date))
        view_count = int(video.get("view_count") or 0)
        if previous is None or view_count > int(previous.get("view_count") or 0):
            best_by_date[str(published_date)] = video
    return list(best_by_date.values())


def _parse_scanned_at(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=JST)
    return parsed


def _is_at_least_as_recent(candidate: str, current: str) -> bool:
    if not current:
        return True
    return _parse_scanned_at(candidate) >= _parse_scanned_at(current)


def load_sentiment_history_keys(
    history_path: str | Path | None = None,
) -> set[tuple[str, str]]:
    """Load channel/video keys already present in the history CSV."""
    path = Path(history_path) if history_path is not None else HISTORY_PATH
    if not path.exists():
        return set()

    with path.open("r", newline="", encoding="utf-8") as history_file:
        reader = csv.DictReader(history_file)
        if reader.fieldnames is None or not {
            "channel_key",
            "video_id",
        } <= set(reader.fieldnames):
            raise ValueError("履歴CSVに channel_key または video_id がありません")

        keys = set()
        for row in reader:
            key = (
                str(row.get("channel_key") or "").strip(),
                str(row.get("video_id") or "").strip(),
            )
            if not all(key):
                raise ValueError("履歴CSVに channel_key または video_id がありません")
            keys.add(key)
    return keys


def load_sentiment_history(
    history_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Load all saved video-level sentiment records from the history CSV."""
    path = Path(history_path) if history_path is not None else HISTORY_PATH
    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as history_file:
        reader = csv.DictReader(history_file)
        if reader.fieldnames is None or not set(HISTORY_FIELDS) <= set(
            reader.fieldnames
        ):
            raise ValueError("履歴CSVに必要な項目がありません")

        records = []
        for row in reader:
            if not row.get("channel_key") or not row.get("video_id"):
                raise ValueError("履歴CSVに channel_key または video_id がありません")
            records.append(
                {field: str(row.get(field) or "") for field in HISTORY_FIELDS}
            )
    return records


def save_sentiment_history(
    records: list[dict[str, Any]],
    history_path: str | Path | None = None,
) -> dict[str, int]:
    """Upsert video-level sentiment records into the local CSV history."""
    path = Path(history_path) if history_path is not None else HISTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        missing_fields = [field for field in HISTORY_FIELDS if field not in record]
        if missing_fields:
            raise ValueError(
                f"履歴レコードに必須フィールドがありません: {', '.join(missing_fields)}"
            )
        history_record = {field: record[field] for field in HISTORY_FIELDS}
        key = (
            str(history_record["channel_key"] or ""),
            str(history_record["video_id"] or ""),
        )
        if not all(key):
            raise ValueError("履歴レコードには channel_key と video_id が必要です")
        if not str(history_record["scanned_at"] or ""):
            raise ValueError("履歴レコードには scanned_at が必要です")
        previous = records_by_key.get(key)
        if previous is None or _is_at_least_as_recent(
            str(history_record["scanned_at"]),
            str(previous["scanned_at"]),
        ):
            records_by_key[key] = history_record

    existing_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as history_file:
            for row in csv.DictReader(history_file):
                history_record = {
                    field: row.get(field, "") or "" for field in HISTORY_FIELDS
                }
                key = (
                    str(history_record["channel_key"] or ""),
                    str(history_record["video_id"] or ""),
                )
                if not all(key):
                    raise ValueError("履歴CSVに channel_key または video_id がありません")
                if not str(history_record["scanned_at"] or ""):
                    raise ValueError("履歴CSVに scanned_at がありません")
                previous = existing_by_key.get(key)
                if previous is None or _is_at_least_as_recent(
                    str(history_record["scanned_at"]),
                    str(previous["scanned_at"]),
                ):
                    existing_by_key[key] = history_record

    added = 0
    updated = 0
    for key, record in records_by_key.items():
        existing = existing_by_key.get(key)
        if existing is None:
            added += 1
            existing_by_key[key] = record
        elif _is_at_least_as_recent(
            str(record["scanned_at"]),
            str(existing["scanned_at"]),
        ):
            updated += 1
            existing_by_key[key] = record

    sorted_records = sorted(
        existing_by_key.values(),
        key=lambda record: (
            str(record["published_date"]),
            str(record["channel_key"]),
            str(record["video_id"]),
        ),
    )
    with path.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(sorted_records)

    return {"added": added, "updated": updated, "total": len(sorted_records)}


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(retry_after)
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                return max(
                    0.0,
                    (retry_time - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass
    exponential_delay = min(
        API_RETRY_BASE_SECONDS * (2**attempt),
        API_RETRY_MAX_SECONDS,
    )
    jitter = random.uniform(0.0, API_RETRY_JITTER_SECONDS)
    return min(exponential_delay + jitter, API_RETRY_MAX_SECONDS)


def _wait_for_api_request() -> None:
    global _last_api_request_at
    with _api_request_lock:
        now = time.monotonic()
        if _last_api_request_at is not None:
            wait_seconds = API_REQUEST_INTERVAL_SECONDS - (
                now - _last_api_request_at
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
        _last_api_request_at = time.monotonic()


def fetch_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
    on_retry: ProgressCallback | None = None,
) -> dict[str, Any]:
    if payload is None:
        request = urllib.request.Request(url)
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    for attempt in range(API_MAX_RETRIES + 1):
        try:
            _wait_for_api_request()
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response_body = response.read()
                status = response.status
                if status != 200:
                    if _is_youtube_data_api_url(url):
                        _log_youtube_api_error(url, status, response_body)
                    raise YouTubeSentimentError(
                        f"{_api_name_for_url(url)}のリクエストに失敗しました"
                        f"（HTTP {status}）"
                    )
                try:
                    return json.loads(
                        response_body.decode("utf-8", errors="replace")
                    )
                except json.JSONDecodeError:
                    if _is_youtube_data_api_url(url):
                        _log_youtube_api_error(url, status, response_body)
                    raise
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504} and attempt < API_MAX_RETRIES:
                retry_after = (
                    exc.headers.get("Retry-After")
                    if exc.headers is not None
                    else None
                )
                retry_delay = _retry_delay(attempt, retry_after)
                exc.close()
                if on_retry is not None:
                    on_retry(
                        {
                            "http_status": exc.code,
                            "attempt": attempt + 1,
                            "max_retries": API_MAX_RETRIES,
                            "delay_seconds": retry_delay,
                        }
                    )
                time.sleep(retry_delay)
                continue
            if _is_youtube_data_api_url(url):
                error_body = exc.read()
                exc.close()
                _log_youtube_api_error(url, exc.code, error_body)
            else:
                exc.close()
            raise YouTubeSentimentError(
                f"{_api_name_for_url(url)}のリクエストに失敗しました"
                f"（HTTP {exc.code}）"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < API_MAX_RETRIES:
                retry_delay = _retry_delay(attempt)
                if on_retry is not None:
                    on_retry(
                        {
                            "http_status": None,
                            "error": type(exc).__name__,
                            "attempt": attempt + 1,
                            "max_retries": API_MAX_RETRIES,
                            "delay_seconds": retry_delay,
                        }
                    )
                time.sleep(retry_delay)
                continue
            if _is_youtube_data_api_url(url):
                print(
                    f"YouTube Data API request failed ({type(exc).__name__})",
                    flush=True,
                )
            raise YouTubeSentimentError(
                f"{_api_name_for_url(url)}への接続に失敗しました"
                f"（{type(exc).__name__}）"
            ) from exc
        except json.JSONDecodeError as exc:
            raise YouTubeSentimentError(
                f"{_api_name_for_url(url)}のレスポンス解析に失敗しました"
            ) from exc


def _fetch_json_for_stage(
    stage: str,
    url: str,
    payload: dict[str, Any] | None = None,
    on_retry: ProgressCallback | None = None,
) -> dict[str, Any]:
    try:
        if payload is None:
            return (
                fetch_json(url, on_retry=on_retry)
                if on_retry is not None
                else fetch_json(url)
            )
        return (
            fetch_json(url, payload, on_retry=on_retry)
            if on_retry is not None
            else fetch_json(url, payload)
        )
    except YouTubeSentimentError as exc:
        raise YouTubeSentimentError(f"{stage}: {exc}") from exc


def summarize_scan_errors(
    results: list[dict[str, Any]],
) -> list[tuple[str, str, int]]:
    """Group scan failures by channel and reason while retaining their counts."""
    grouped: dict[tuple[str, str], int] = {}
    for result in results:
        error = result.get("error")
        if not error:
            continue
        channel = str(
            result.get("channel_name")
            or result.get("name")
            or result.get("channel_key")
            or "不明なチャンネル"
        )
        key = (channel, str(error))
        grouped[key] = grouped.get(key, 0) + 1
    return [
        (channel, error, count)
        for (channel, error), count in grouped.items()
    ]


def summarize_scan_errors_by_reason(
    results: list[dict[str, Any]],
) -> list[tuple[str, int]]:
    """Group scan failures by API, processing stage, and reason."""
    grouped: dict[str, int] = {}
    for result in results:
        error = result.get("error")
        if error:
            reason = str(error)
            grouped[reason] = grouped.get(reason, 0) + 1
    return sorted(grouped.items(), key=lambda item: (-item[1], item[0]))


def get_latest_video(
    channel_id: str,
    youtube_api_key: str,
) -> dict[str, str] | None:
    """Get the newest upload using the channel uploads playlist."""
    uploads_playlist_id = "UU" + channel_id[2:]
    params = urllib.parse.urlencode(
        {
            "part": "snippet",
            "playlistId": uploads_playlist_id,
            "maxResults": 1,
            "key": youtube_api_key,
        }
    )
    data = _fetch_json_for_stage(
        "YouTube動画一覧取得",
        f"https://www.googleapis.com/youtube/v3/playlistItems?{params}",
    )
    items = data.get("items", [])
    if not items:
        return None

    snippet = items[0]["snippet"]
    return {
        "video_id": snippet["resourceId"]["videoId"],
        "title": snippet["title"],
        "published_at": snippet["publishedAt"],
    }


def get_recent_videos(
    channel_id: str,
    youtube_api_key: str,
    days: int = 30,
    now: datetime | None = None,
    exclude_video_ids: set[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    on_retry: ProgressCallback | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[dict[str, str]]:
    """Get public uploads within an explicit date range or trailing day window."""
    if days < 1:
        raise ValueError("対象期間は1日以上で指定してください")
    if (start_date is None) != (end_date is None):
        raise ValueError("開始日と終了日は両方指定してください")
    if start_date is not None and end_date is not None:
        if start_date > end_date:
            raise ValueError("開始日は終了日以前の日付を指定してください")
        cutoff = datetime.combine(start_date, datetime.min.time(), JST).astimezone(
            timezone.utc
        )
        end_exclusive = datetime.combine(
            end_date + timedelta(days=1),
            datetime.min.time(),
            JST,
        ).astimezone(timezone.utc)
    else:
        current_time = now or datetime.now(timezone.utc)
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=timezone.utc)
        cutoff = current_time.astimezone(timezone.utc) - timedelta(days=days)
        end_exclusive = None

    excluded_video_ids = exclude_video_ids or set()
    uploads_playlist_id = "UU" + channel_id[2:]
    playlist_videos: list[dict[str, str]] = []
    saved_videos: list[dict[str, str]] = []
    page_token = None

    while True:
        params = {
            "part": "snippet",
            "playlistId": uploads_playlist_id,
            "maxResults": 50,
            "key": youtube_api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        playlist_url = (
            "https://www.googleapis.com/youtube/v3/playlistItems?"
            + urllib.parse.urlencode(params)
        )
        data = _fetch_json_for_stage(
            "YouTube動画一覧取得",
            playlist_url,
            on_retry=on_retry,
        )
        items = data.get("items", [])
        found_older_video = False
        for item in items:
            snippet = item.get("snippet", {})
            resource = snippet.get("resourceId", {})
            video_id = resource.get("videoId")
            published_at = snippet.get("publishedAt")
            if not isinstance(video_id, str) or not isinstance(published_at, str):
                continue
            published_time = datetime.fromisoformat(
                published_at.replace("Z", "+00:00")
            )
            if published_time.tzinfo is None:
                published_time = published_time.replace(tzinfo=timezone.utc)
            published_time = published_time.astimezone(timezone.utc)
            if published_time < cutoff:
                found_older_video = True
                continue
            if end_exclusive is not None and published_time >= end_exclusive:
                continue
            if on_progress is not None:
                on_progress(
                    {
                        "event": "discover",
                        "video_id": video_id,
                        "video_title": snippet.get("title", ""),
                        "published_date": to_jst_published_date(published_at),
                    }
                )
            if video_id in excluded_video_ids:
                saved_videos.append(
                    {
                        "video_id": video_id,
                        "title": snippet.get("title", ""),
                        "published_at": published_at,
                    }
                )
                continue
            playlist_videos.append(
                {
                    "video_id": video_id,
                    "title": snippet.get("title", ""),
                    "published_at": published_at,
                }
            )

        if found_older_video:
            break
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    if on_progress is not None:
        for video in saved_videos:
            on_progress(
                {
                    "event": "skip",
                    "video_id": video["video_id"],
                    "video_title": video["title"],
                    "published_date": to_jst_published_date(
                        video["published_at"]
                    ),
                    "reason": "履歴CSVに保存済み",
                }
            )

    if not playlist_videos:
        return []

    videos_by_id = {video["video_id"]: video for video in playlist_videos}
    recent_videos = []
    video_ids = list(videos_by_id)
    for start in range(0, len(video_ids), 50):
        params = urllib.parse.urlencode(
            {
                "part": "snippet,status",
                "id": ",".join(video_ids[start : start + 50]),
                "key": youtube_api_key,
            }
        )
        metadata_url = f"https://www.googleapis.com/youtube/v3/videos?{params}"
        data = _fetch_json_for_stage(
            "YouTube動画情報取得",
            metadata_url,
            on_retry=on_retry,
        )
        returned_video_ids = set()
        for item in data.get("items", []):
            item_video_id = item.get("id")
            if isinstance(item_video_id, str):
                returned_video_ids.add(item_video_id)
            snippet = item.get("snippet", {})
            published_at = snippet.get("publishedAt")
            if item.get("status", {}).get("privacyStatus") != "public":
                if on_progress is not None and isinstance(item_video_id, str):
                    on_progress(
                        {
                            "event": "skip",
                            "video_id": item_video_id,
                            "reason": "公開動画ではありません",
                        }
                    )
                continue
            if not isinstance(published_at, str):
                if on_progress is not None and isinstance(item_video_id, str):
                    on_progress(
                        {
                            "event": "skip",
                            "video_id": item_video_id,
                            "reason": "公開日時を取得できません",
                        }
                    )
                continue
            published_time = datetime.fromisoformat(
                published_at.replace("Z", "+00:00")
            )
            if published_time.tzinfo is None:
                published_time = published_time.replace(tzinfo=timezone.utc)
            published_time = published_time.astimezone(timezone.utc)
            if published_time < cutoff or (
                end_exclusive is not None and published_time >= end_exclusive
            ):
                if on_progress is not None and isinstance(item_video_id, str):
                    on_progress(
                        {
                            "event": "skip",
                            "video_id": item_video_id,
                            "reason": "指定期間外",
                        }
                    )
                continue
            if isinstance(item_video_id, str):
                recent_videos.append(
                    {
                        "video_id": item_video_id,
                        "title": snippet["title"],
                        "published_at": published_at,
                    }
                )
        if on_progress is not None:
            for video_id in set(video_ids[start : start + 50]) - returned_video_ids:
                on_progress(
                    {
                        "event": "skip",
                        "video_id": video_id,
                        "reason": "動画情報を取得できません",
                    }
                )
    return sorted(
        recent_videos,
        key=lambda video: video["published_at"],
        reverse=True,
    )


def get_video_stats(
    video_id: str,
    youtube_api_key: str,
    on_retry: ProgressCallback | None = None,
) -> dict[str, str]:
    v_params = urllib.parse.urlencode(
        {
            "part": "statistics",
            "id": video_id,
            "key": youtube_api_key,
        }
    )
    video_url = f"https://www.googleapis.com/youtube/v3/videos?{v_params}"
    video_data = _fetch_json_for_stage(
        "YouTube統計取得",
        video_url,
        on_retry=on_retry,
    )
    return (
        video_data["items"][0]["statistics"]
        if video_data.get("items")
        else {}
    )


def get_video_comments(
    video_id: str,
    youtube_api_key: str,
    max_comments: int = 30,
    on_retry: ProgressCallback | None = None,
) -> list[str]:
    c_params = urllib.parse.urlencode(
        {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": max_comments,
            "order": "relevance",
            "textFormat": "plainText",
            "key": youtube_api_key,
        }
    )
    try:
        comments_url = (
            f"https://www.googleapis.com/youtube/v3/commentThreads?{c_params}"
        )
        comment_data = _fetch_json_for_stage(
            "YouTubeコメント取得",
            comments_url,
            on_retry=on_retry,
        )
    except YouTubeSentimentError as exc:
        if "HTTP 403" in str(exc):
            return []
        raise

    comments = []
    for item in comment_data.get("items", []):
        text = (
            item.get("snippet", {})
            .get("topLevelComment", {})
            .get("snippet", {})
            .get("textDisplay")
        )
        if isinstance(text, str) and text.strip():
            comments.append(text.strip())
    return comments


def get_video_stats_and_comments(
    video_id: str,
    youtube_api_key: str,
    max_comments: int = 30,
) -> tuple[dict[str, str], list[str]]:
    stats = get_video_stats(video_id, youtube_api_key)
    comments = get_video_comments(
        video_id,
        youtube_api_key,
        max_comments=max_comments,
    )
    return stats, comments


def classify_comments_batch(
    channel_name: str,
    video_title: str,
    comments: list[str],
    gemini_api_key: str,
    on_retry: ProgressCallback | None = None,
) -> dict[str, Any]:
    if not comments:
        return {key: 0 for key in EMOTION_KEYS} | {"comment_details": []}
    if not gemini_api_key:
        raise YouTubeSentimentError("GEMINI_API_KEYが設定されていません")

    model = "gemini-3.1-flash-lite"
    params = urllib.parse.urlencode({"key": gemini_api_key})
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?{params}"
    )
    numbered_comments = "\n".join(
        f"{index + 1}. {comment[:200]}"
        for index, comment in enumerate(comments)
    )

    system_prompt = (
        "あなたは冷徹で正確な金融センチメント分析官です。"
        "投資系YouTube動画の各コメントを以下の5カテゴリのいずれか1つに厳密に分類してください。\n"
        "- Euphoria: 相場上昇・利益・強気予想への過度な熱狂、盲信、歓喜のみ。"
        "相場と無関係な応援や番組への感想には使わない。\n"
        "- Fear: 暴落懸念、相場への恐怖、損失の痛み・後悔、投げ売り、悲観、先行き不安。\n"
        "- Mockery: 嘲笑、煽り、皮肉、逆神扱い、他者や予想への見下し。\n"
        "- Anger: 配信者や市場への強い怒り、批判、不満、掌返しへの非難。\n"
        "- Calm: 冷静な市場分析、客観的意見、質問、挨拶、視聴感謝、"
        "出演者や番組への応援・雑談。\n"
        "ノイズ除外を厳守: チャンネル固有の挨拶・定型句（「ちゃお」「結界」「グッドラック」など）、"
        "歌やトークへの感想、社員・配信者への単なる応援や感謝は、熱量が高くても必ずCalm。"
        "これらをEuphoriaにしない。\n"
        "顔文字（^^、😂など）だけでMockeryと判断しない。文脈が冷静な分析ならCalm。\n"
        "各コメントにindex（1始まり）、label、reason（判定理由15文字以内）を付け、"
        "5カテゴリの件数と分類明細を同じJSONに含めてください。件数は明細の分類と一致させてください。"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"チャンネル: {channel_name}\n"
                            f"動画タイトル: {video_title}\n\n"
                            f"コメント一覧（全{len(comments)}件）:\n"
                            f"{numbered_comments}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "Euphoria": {"type": "INTEGER"},
                    "Fear": {"type": "INTEGER"},
                    "Mockery": {"type": "INTEGER"},
                    "Anger": {"type": "INTEGER"},
                    "Calm": {"type": "INTEGER"},
                    "classifications": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "index": {"type": "INTEGER"},
                                "label": {
                                    "type": "STRING",
                                    "enum": list(EMOTION_KEYS),
                                },
                                "reason": {"type": "STRING"},
                            },
                            "required": ["index", "label", "reason"],
                        },
                    },
                },
                "required": [*EMOTION_KEYS, "classifications"],
            },
        },
    }

    response = _fetch_json_for_stage(
        "Gemini感情分類",
        url,
        payload,
        on_retry=on_retry,
    )
    try:
        text = response["candidates"][0]["content"]["parts"][0]["text"]
        result = json.loads(text)
    except (KeyError, IndexError, json.JSONDecodeError, TypeError) as exc:
        raise YouTubeSentimentError("Geminiから分類結果を解析できませんでした") from exc

    normalized = {}
    for key in EMOTION_KEYS:
        value = result.get(key, 0)
        normalized[key] = int(value) if isinstance(value, int) else 0

    detail_by_index: dict[int, dict[str, str]] = {}
    raw_details = result.get("classifications", [])
    if isinstance(raw_details, list):
        for detail in raw_details:
            if not isinstance(detail, dict):
                continue
            try:
                index = int(detail["index"])
            except (KeyError, TypeError, ValueError):
                continue
            label = detail.get("label")
            if label not in EMOTION_KEYS:
                continue
            reason = detail.get("reason")
            if not isinstance(reason, str):
                reason = ""
            detail_by_index[index] = {
                "label": label,
                "reason": reason.strip()[:15],
            }

    comment_details = []
    counts = {key: 0 for key in EMOTION_KEYS}
    for index, comment in enumerate(comments, start=1):
        detail = detail_by_index.get(index, {})
        label = detail.get("label", "Calm")
        if label not in EMOTION_KEYS:
            label = "Calm"
        reason = detail.get("reason", "分類可能な感情なし")
        counts[label] += 1
        comment_details.append(
            {
                "index": index,
                "text": comment,
                "label": label,
                "reason": reason[:15],
            }
        )

    normalized["comment_details"] = comment_details
    for key in EMOTION_KEYS:
        normalized[key] = counts[key]
    return normalized


def scan_channels(
    youtube_api_key: str,
    gemini_api_key: str,
    max_comments: int = 30,
    days: int = 30,
    force_refresh: bool = False,
    gemini_request_interval: float = GEMINI_REQUEST_INTERVAL_SECONDS,
    start_date: date | None = None,
    end_date: date | None = None,
    on_success: Callable[[dict[str, Any]], None] | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    if not youtube_api_key:
        raise YouTubeSentimentError("YOUTUBE_API_KEYが設定されていません")
    if days < 1:
        raise ValueError("対象期間は1日以上で指定してください")
    if (start_date is None) != (end_date is None):
        raise ValueError("開始日と終了日は両方指定してください")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("開始日は終了日以前の日付を指定してください")
    if gemini_request_interval < 0:
        raise ValueError("Gemini APIの待機時間は0秒以上で指定してください")

    existing_keys = set() if force_refresh else load_sentiment_history_keys()
    results = []
    scanned_at = datetime.now(JST).isoformat(timespec="seconds")
    last_gemini_request_at = None
    progress_counts = {
        "total": 0,
        "completed": 0,
        "success": 0,
        "skipped": 0,
        "failed": 0,
    }
    active_context: dict[str, Any] = {}

    def emit_progress(event: str, **details: Any) -> None:
        if event == "discover":
            progress_counts["total"] += int(details.pop("count", 1))
        elif event in {"success", "skip", "failure"}:
            progress_counts["completed"] += 1
            count_key = {
                "success": "success",
                "skip": "skipped",
                "failure": "failed",
            }[event]
            progress_counts[count_key] += 1
        if on_progress is not None:
            on_progress(
                {
                    "event": event,
                    **active_context,
                    **progress_counts,
                    **details,
                }
            )

    def relay_progress(event: dict[str, Any]) -> None:
        event_details = dict(event)
        event_name = str(event_details.pop("event", "status"))
        emit_progress(event_name, **event_details)

    def report_retry(retry: dict[str, Any]) -> None:
        emit_progress(
            "retry",
            status="API再試行待ち",
            **retry,
        )

    retry_callback = report_retry if on_progress is not None else None
    progress_callback = relay_progress if on_progress is not None else None
    for channel_key, info in CHANNELS.items():
        active_context.clear()
        active_context.update(
            channel_key=channel_key,
            channel_name=info["name"],
        )
        channel_total_before = progress_counts["total"]
        channel_completed_before = progress_counts["completed"]
        emit_progress("status", status="チャンネルの動画一覧を取得中")
        try:
            existing_video_ids = {
                video_id
                for saved_channel_key, video_id in existing_keys
                if saved_channel_key == channel_key
            }
            recent_options: dict[str, Any] = {
                "days": days,
                "exclude_video_ids": existing_video_ids,
            }
            if start_date is not None and end_date is not None:
                recent_options["start_date"] = start_date
                recent_options["end_date"] = end_date
            if retry_callback is not None:
                recent_options["on_retry"] = retry_callback
                recent_options["on_progress"] = progress_callback
            videos = get_recent_videos(
                info["channel_id"],
                youtube_api_key,
                **recent_options,
            )
            if not videos:
                if existing_video_ids:
                    continue
                empty_period = (
                    f"指定期間（{start_date}〜{end_date}）"
                    if start_date is not None and end_date is not None
                    else f"直近{days}日以内"
                )
                error = f"{empty_period}の公開動画がありません"
                emit_progress("discover", count=1)
                results.append(
                    {
                        **info,
                        "error": error,
                    }
                )
                emit_progress("failure", status=error)
                continue

            if progress_callback is None:
                progress_counts["total"] += len(videos)

            eligible_videos = filter_channel_videos(
                channel_key,
                videos,
                choose_daily_top=False,
            )
            eligible_video_ids = {
                video["video_id"] for video in eligible_videos
            }
            for video in videos:
                if video["video_id"] not in eligible_video_ids:
                    emit_progress(
                        "skip",
                        video_id=video["video_id"],
                        video_title=video.get("title", ""),
                        published_date=to_jst_published_date(
                            video["published_at"]
                        ),
                        reason="チャンネルの対象条件外",
                    )
            print(
                f"sentiment filter {channel_key}: "
                f"{len(videos)} -> {len(eligible_videos)} eligible"
            )
            scored_videos = []
            for video in eligible_videos:
                active_context.update(
                    video_id=video["video_id"],
                    video_title=video.get("title", ""),
                    published_date=to_jst_published_date(
                        video["published_at"]
                    ),
                )
                emit_progress("status", status="動画統計を取得中")
                video_key = (channel_key, video["video_id"])
                if not force_refresh and video_key in existing_keys:
                    emit_progress(
                        "skip",
                        reason="履歴CSVに保存済み",
                    )
                    continue
                try:
                    stats = (
                        get_video_stats(
                            video["video_id"],
                            youtube_api_key,
                            on_retry=retry_callback,
                        )
                        if retry_callback is not None
                        else get_video_stats(
                            video["video_id"],
                            youtube_api_key,
                        )
                    )
                    scored_videos.append(
                        {
                            **video,
                            "published_date": to_jst_published_date(
                                video["published_at"]
                            ),
                            "view_count": int(stats.get("viewCount") or 0),
                            "stats": stats,
                        }
                    )
                except YouTubeSentimentError as exc:
                    results.append(
                        {
                            **info,
                            **video,
                            "error": str(exc),
                        }
                    )
                    emit_progress(
                        "failure",
                        status=f"動画統計の取得に失敗: {exc}",
                    )

            selected_videos = filter_channel_videos(
                channel_key,
                scored_videos,
            )
            if channel_key == "bull_asakura":
                selected_summary = ", ".join(
                    f"{video['published_date']}:{video['video_id']}"
                    f"({video['view_count']})"
                    for video in selected_videos
                )
                print(
                    f"sentiment daily selection {channel_key}: "
                    f"{len(scored_videos)} -> {len(selected_videos)}; "
                    f"{selected_summary or 'no videos selected'}"
                )

            selected_video_ids = {
                video["video_id"] for video in selected_videos
            }
            for video in scored_videos:
                if video["video_id"] not in selected_video_ids:
                    active_context.update(
                        channel_key=channel_key,
                        channel_name=info["name"],
                        video_id=video["video_id"],
                        video_title=video.get("title", ""),
                        published_date=video["published_date"],
                    )
                    emit_progress(
                        "skip",
                        reason="同日内の再生数トップではありません",
                    )

            for video in selected_videos:
                active_context.update(
                    channel_key=channel_key,
                    channel_name=info["name"],
                    video_id=video["video_id"],
                    video_title=video.get("title", ""),
                    published_date=video["published_date"],
                )
                try:
                    stats = video["stats"]
                    emit_progress("status", status="コメントを取得中")
                    comments = (
                        get_video_comments(
                            video["video_id"],
                            youtube_api_key,
                            max_comments=max_comments,
                            on_retry=retry_callback,
                        )
                        if retry_callback is not None
                        else get_video_comments(
                            video["video_id"],
                            youtube_api_key,
                            max_comments=max_comments,
                        )
                    )
                    if comments:
                        if last_gemini_request_at is not None:
                            elapsed = time.monotonic() - last_gemini_request_at
                            wait_seconds = gemini_request_interval - elapsed
                            if wait_seconds > 0:
                                emit_progress(
                                    "status",
                                    status="Gemini APIの間隔を待機中",
                                    delay_seconds=wait_seconds,
                                )
                                time.sleep(wait_seconds)
                        last_gemini_request_at = time.monotonic()
                    emit_progress("status", status="Geminiで感情を分類中")
                    emotions = (
                        classify_comments_batch(
                            info["name"],
                            video["title"],
                            comments,
                            gemini_api_key,
                            on_retry=retry_callback,
                        )
                        if retry_callback is not None
                        else classify_comments_batch(
                            info["name"],
                            video["title"],
                            comments,
                            gemini_api_key,
                        )
                    )
                    metrics = calculate_sentiment_metrics(emotions)
                    view_count = int(stats.get("viewCount") or 0)
                    comment_total_youtube = int(stats.get("commentCount") or 0)
                    record = {
                        **info,
                        **video,
                        "published_date": to_jst_published_date(
                            video["published_at"]
                        ),
                        "scanned_at": scanned_at,
                        "channel_key": channel_key,
                        "channel_name": info["name"],
                        "video_title": video["title"],
                        "view_count": view_count,
                        "comment_total_youtube": comment_total_youtube,
                        "sample_count": int(metrics["total"]),
                        **{key: int(emotions[key]) for key in EMOTION_KEYS},
                        "net_sentiment": float(metrics["net_sentiment"]),
                        "friction_index": float(metrics["friction_index"]),
                        "emotional_density": float(
                            metrics["emotional_density"]
                        ),
                        "stats": stats,
                        "comment_count": len(comments),
                        "emotions": emotions,
                        "metrics": metrics,
                        "comment_details": emotions.get(
                            "comment_details", []
                        ),
                    }
                    results.append(record)
                    if on_success is not None:
                        on_success(record)
                    emit_progress("success", status="分析完了")
                except YouTubeSentimentError as exc:
                    results.append(
                        {
                            **info,
                            **video,
                            "error": str(exc),
                        }
                    )
                    emit_progress("failure", status=f"取得・分析に失敗: {exc}")
        except YouTubeSentimentError as exc:
            channel_total = progress_counts["total"] - channel_total_before
            channel_completed = (
                progress_counts["completed"] - channel_completed_before
            )
            pending_count = max(0, channel_total - channel_completed)
            for _ in range(pending_count):
                emit_progress(
                    "failure",
                    status=f"チャンネル処理に失敗: {exc}",
                )
            results.append(
                {
                    **info,
                    "error": str(exc),
                }
            )
            if not pending_count:
                emit_progress("discover", count=1)
                emit_progress("failure", status=f"チャンネル処理に失敗: {exc}")
    active_context.clear()
    emit_progress("complete", status="全チャンネルのスキャンが完了")
    return results
