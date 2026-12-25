"""YouTube video response schemas."""

from pydantic import BaseModel


class VideoResponse(BaseModel):
    video_id: str
    title: str
    description: str = ""
    channel: str = ""
    published_at: str | None = None
    thumbnail_url: str | None = None
    url: str
    duration: str | None = None
    view_count: int = 0


class VideosResponse(BaseModel):
    opening: str
    videos: list[VideoResponse] = []
    count: int = 0
    message: str | None = None
