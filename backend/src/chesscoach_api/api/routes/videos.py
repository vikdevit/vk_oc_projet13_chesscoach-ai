"""YouTube video search endpoint."""

from fastapi import APIRouter, HTTPException, Request

from chesscoach_api.schemas.videos import VideosResponse

router = APIRouter(tags=["videos"])


@router.get("/videos/{opening}", response_model=VideosResponse)
async def search_opening_videos(
    opening: str,
    request: Request,
) -> VideosResponse:
    """Search relevant YouTube videos for a chess opening."""
    normalized_opening = opening.strip()

    if not normalized_opening:
        raise HTTPException(
            status_code=400,
            detail="Opening name cannot be empty.",
        )

    service = getattr(request.app.state, "youtube_service", None)

    if service is None or not service.enabled:
        return VideosResponse(
            opening=normalized_opening,
            videos=[],
            count=0,
            message="YouTube API is not configured.",
        )

    videos = await service.search_videos(normalized_opening)

    return VideosResponse(
        opening=normalized_opening,
        videos=videos,
        count=len(videos),
        message=None if videos else "No relevant videos found.",
    )
