from unittest.mock import MagicMock, patch

import pytest

from chesscoach_api.services.youtube import YouTubeService


def test_youtube_service_is_disabled_without_api_key():
    service = YouTubeService(api_key="")

    assert service.enabled is False


def test_youtube_service_limits_max_results_and_timeout():
    service = YouTubeService(
        api_key="test-key",
        max_results=50,
        timeout=0.1,
    )

    assert service.max_results == 10
    assert service.timeout == 1.0


def test_youtube_client_uses_configured_http_timeout():
    service = YouTubeService(api_key="test-key", timeout=7)

    with patch("chesscoach_api.services.youtube.build") as build:
        service._get_client()

    build.assert_called_once()
    kwargs = build.call_args.kwargs
    assert kwargs["http"].timeout == 7
    assert kwargs["cache_discovery"] is False


@pytest.mark.anyio
async def test_search_videos_returns_empty_when_disabled():
    service = YouTubeService(api_key="")

    assert await service.search_videos("Sicilian Defense") == []


@pytest.mark.anyio
async def test_search_videos_uses_cache():
    service = YouTubeService(api_key="test-key", cache_ttl=60)

    with patch.object(
        service,
        "_search_sync",
        return_value=[{"video_id": "abc123"}],
    ) as search:
        first = await service.search_videos("Sicilian Defense")
        second = await service.search_videos("sicilian defense")

    assert first == second == [{"video_id": "abc123"}]
    search.assert_called_once_with("Sicilian Defense")


@pytest.mark.anyio
async def test_search_videos_handles_unexpected_error():
    service = YouTubeService(api_key="test-key")

    with patch.object(
        service,
        "_search_sync",
        side_effect=RuntimeError("YouTube unavailable"),
    ):
        result = await service.search_videos("Sicilian Defense")

    assert result == []


def test_search_sync_filters_private_and_non_embeddable_videos():
    service = YouTubeService(api_key="test-key")

    search_request = MagicMock()
    search_request.execute.return_value = {
        "items": [
            {"id": {"videoId": "public"}},
            {"id": {"videoId": "private"}},
            {"id": {"videoId": "not-embeddable"}},
        ]
    }

    details_request = MagicMock()
    details_request.execute.return_value = {
        "items": [
            {
                "id": "public",
                "status": {
                    "privacyStatus": "public",
                    "embeddable": True,
                },
                "snippet": {
                    "title": "Sicilian Defense",
                    "description": "Chess opening tutorial",
                    "channelTitle": "Chess Channel",
                    "publishedAt": "2026-01-01T00:00:00Z",
                    "thumbnails": {
                        "high": {"url": "https://example.com/thumb.jpg"}
                    },
                },
                "contentDetails": {"duration": "PT10M"},
                "statistics": {"viewCount": "1200"},
            },
            {
                "id": "private",
                "status": {
                    "privacyStatus": "private",
                    "embeddable": True,
                },
                "snippet": {},
            },
            {
                "id": "not-embeddable",
                "status": {
                    "privacyStatus": "public",
                    "embeddable": False,
                },
                "snippet": {},
            },
        ]
    }

    client = MagicMock()
    client.search.return_value.list.return_value = search_request
    client.videos.return_value.list.return_value = details_request

    with patch.object(service, "_get_client", return_value=client):
        result = service._search_sync("Sicilian Defense")

    assert len(result) == 1
    assert result[0]["video_id"] == "public"
    assert result[0]["view_count"] == 1200
    assert result[0]["duration"] == "PT10M"


@pytest.mark.anyio
async def test_search_videos_handles_timeout():
    service = YouTubeService(api_key="test-key")

    with patch(
        "chesscoach_api.services.youtube.asyncio.to_thread",
        side_effect=TimeoutError,
    ):
        result = await service.search_videos("Sicilian Defense")

    assert result == []
