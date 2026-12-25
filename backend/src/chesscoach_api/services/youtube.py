"""YouTube Data API v3 integration."""

import asyncio
import logging
import time
from typing import Any

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from httplib2 import Http

logger = logging.getLogger(__name__)


class YouTubeService:
    """Search relevant chess opening videos through YouTube Data API."""

    def __init__(
        self,
        api_key: str,
        max_results: int = 5,
        cache_ttl: int = 3600,
        timeout: float = 10.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.max_results = max(1, min(max_results, 10))
        self.cache_ttl = max(0, cache_ttl)
        self.timeout = max(1.0, timeout)
        self._client = None
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if not self.enabled:
            return None

        if self._client is None:
            self._client = build(
                "youtube",
                "v3",
                developerKey=self.api_key,
                cache_discovery=False,
                http=Http(timeout=self.timeout),
            )

        return self._client

    async def search_videos(
        self,
        opening: str,
    ) -> list[dict[str, Any]]:
        """Return relevant, public and embeddable videos for a chess opening."""
        opening = opening.strip()

        if not opening or not self.enabled:
            return []

        cache_key = opening.casefold()
        cached = self._cache.get(cache_key)

        if cached and cached[0] > time.monotonic():
            return cached[1]

        try:
            videos = await asyncio.wait_for(
                asyncio.to_thread(self._search_sync, opening),
                timeout=min(self.timeout, 4.0),
            )
        except asyncio.TimeoutError:
            logger.warning("YouTube search timed out; continuing without videos.")
            return []
        except HttpError as exc:
            logger.warning("YouTube API request failed: %s", exc)
            return []
        except Exception:
            logger.exception("Unexpected YouTube search error.")
            return []

        if self.cache_ttl > 0:
            self._cache[cache_key] = (
                time.monotonic() + self.cache_ttl,
                videos,
            )

        return videos

    def _search_sync(self, opening: str) -> list[dict[str, Any]]:
        client = self._get_client()

        if client is None:
            return []

        query = f"{opening} chess opening tutorial explanation"

        search_response = (
            client.search()
            .list(
                part="snippet",
                type="video",
                q=query,
                maxResults=self.max_results,
                order="relevance",
                videoEmbeddable="true",
                safeSearch="moderate",
            )
            .execute()
        )

        items = search_response.get("items", [])
        video_ids = [
            item.get("id", {}).get("videoId")
            for item in items
            if item.get("id", {}).get("videoId")
        ]

        if not video_ids:
            return []

        details_response = (
            client.videos()
            .list(
                part="snippet,contentDetails,statistics,status",
                id=",".join(video_ids),
            )
            .execute()
        )

        details_by_id = {
            item["id"]: item
            for item in details_response.get("items", [])
        }

        videos = []

        # Preserve YouTube's relevance order.
        for video_id in video_ids:
            item = details_by_id.get(video_id)

            if not item:
                continue

            status = item.get("status", {})
            snippet = item.get("snippet", {})

            if status.get("privacyStatus") != "public":
                continue

            if not status.get("embeddable", False):
                continue

            thumbnails = snippet.get("thumbnails", {})
            thumbnail = (
                thumbnails.get("high")
                or thumbnails.get("medium")
                or thumbnails.get("default")
                or {}
            )

            videos.append(
                {
                    "video_id": video_id,
                    "title": snippet.get("title", ""),
                    "description": snippet.get("description", ""),
                    "channel": snippet.get("channelTitle", ""),
                    "published_at": snippet.get("publishedAt"),
                    "thumbnail_url": thumbnail.get("url"),
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "duration": item.get("contentDetails", {}).get("duration"),
                    "view_count": int(
                        item.get("statistics", {}).get("viewCount", 0)
                    ),
                }
            )

        return videos

    def clear_cache(self) -> None:
        """Clear cached search results."""
        self._cache.clear()
