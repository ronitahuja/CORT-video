from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
import re


class Coordinate(BaseModel):
    """Bounding box coordinate for a single frame"""
    frame: int = Field(..., ge=0, description="Frame number (0-indexed)")
    x1: int = Field(..., ge=0, description="Top-left X coordinate")
    y1: int = Field(..., ge=0, description="Top-left Y coordinate")
    x2: int = Field(..., ge=0, description="Bottom-right X coordinate")
    y2: int = Field(..., ge=0, description="Bottom-right Y coordinate")

    @field_validator('x2')
    @classmethod
    def x2_must_be_greater_than_x1(cls, v, info):
        if 'x1' in info.data and v <= info.data['x1']:
            raise ValueError('x2 must be greater than x1')
        return v

    @field_validator('y2')
    @classmethod
    def y2_must_be_greater_than_y1(cls, v, info):
        if 'y1' in info.data and v <= info.data['y1']:
            raise ValueError('y2 must be greater than y1')
        return v


class VideoSegment(BaseModel):
    """Video segment with face detection information"""
    s3Url: str = Field(..., min_length=1, description="Presigned S3 URL to video")
    startTime: List[float] = Field(..., description="List of start times in seconds")
    endTime: List[float] = Field(..., description="List of end times in seconds")
    boxes: List[List[Coordinate]] = Field(default=[], description="Lists of face bounding boxes per segment")
    fps: Optional[float] = Field(None, ge=0, description="Frames per second of the video segment")
    frameWidth: Optional[int] = Field(None, ge=0, description="Width of video frames")
    frameHeight: Optional[int] = Field(None, ge=0, description="Height of video frames")

    @field_validator('endTime')
    @classmethod
    def end_time_must_be_after_start(cls, v, info):
        if 'startTime' in info.data:
            start_times = info.data['startTime']
            if len(v) != len(start_times):
                raise ValueError('Length of endTime must match startTime')
            for st, et in zip(start_times, v):
                if et < st:
                    raise ValueError('endTime must be greater than or equal to startTime')
        return v

    @field_validator('s3Url')
    @classmethod
    def validate_s3_url(cls, v):
        if not v or not v.strip():
            raise ValueError('s3Url cannot be empty')
        return v.strip()


class ProcessImageRequest(BaseModel):
    """Request to process an image for face recognition"""
    s3Key: str = Field(..., min_length=1, max_length=1024, description="S3 object key")
    bucket: str = Field(..., min_length=1, max_length=255, description="S3 bucket name")
    fileName: str = Field(..., min_length=1, max_length=255, description="Original filename")

    @field_validator('s3Key', 'bucket', 'fileName')
    @classmethod
    def strip_whitespace(cls, v):
        if not v or not v.strip():
            raise ValueError('Field cannot be empty or whitespace')
        return v.strip()

    @field_validator('s3Key')
    @classmethod
    def validate_s3Key(cls, v):
        # Basic S3 key validation
        if v.startswith('/') or v.endswith('/'):
            raise ValueError('s3Key should not start or end with /')
        if '//' in v:
            raise ValueError('s3Key should not contain consecutive slashes')
        return v

    @field_validator('bucket')
    @classmethod
    def validate_bucket_name(cls, v):
        # Basic S3 bucket name validation
        if not re.match(r'^[a-z0-9][a-z0-9\-]*[a-z0-9]$', v):
            raise ValueError('Invalid bucket name format')
        return v

    class Config:
        populate_by_name = True  # Allow both snake_case and camelCase
        json_schema_extra = {
            "example": {
                "s3Key": "images/person.jpg",
                "bucket": "my-bucket",
                "fileName": "person.jpg"
            }
        }


class ProcessImageResponse(BaseModel):
    """Response from image processing"""
    segments: List[VideoSegment] = Field(default=[], description="Matching video segments")
    error: Optional[str] = Field(None, description="Error message if processing failed")

    class Config:
        json_schema_extra = {
            "example": {
                "segments": [
                    {
                        "s3Url": "https://example.com/video.mp4",
                        "startTime": 10.5,
                        "endTime": 15.2,
                        "boxes": [
                            {"frame": 1, "x1": 100, "y1": 150, "x2": 200, "y2": 250}
                        ]
                    }
                ],
                "error": None
            }
        }


class ProcessVideoRequest(BaseModel):
    """Request to process a video for face detection and tracking"""
    s3Key: str = Field(..., min_length=1, max_length=1024, description="S3 object key")
    bucket: str = Field(..., min_length=1, max_length=255, description="S3 bucket name")
    fileName: str = Field(..., min_length=1, max_length=255, description="Original filename")
    videoId: str = Field(..., min_length=1, max_length=100, description="Unique video identifier")

    @field_validator('s3Key', 'bucket', 'fileName', 'videoId')
    @classmethod
    def strip_whitespace(cls, v):
        if not v or not v.strip():
            raise ValueError('Field cannot be empty or whitespace')
        return v.strip()

    @field_validator('s3Key')
    @classmethod
    def validate_s3Key(cls, v):
        if v.startswith('/') or v.endswith('/'):
            raise ValueError('s3Key should not start or end with /')
        if '//' in v:
            raise ValueError('s3Key should not contain consecutive slashes')
        return v

    @field_validator('bucket')
    @classmethod
    def validate_bucket_name(cls, v):
        if not re.match(r'^[a-z0-9][a-z0-9\-]*[a-z0-9]$', v):
            raise ValueError('Invalid bucket name format')
        return v

    @field_validator('videoId')
    @classmethod
    def validate_video_id(cls, v):
        # Alphanumeric, hyphens, underscores only
        if not re.match(r'^[a-zA-Z0-9_\-]+$', v):
            raise ValueError('videoId must contain only alphanumeric characters, hyphens, and underscores')
        return v

    class Config:
        populate_by_name = True  # Allow both snake_case and camelCase
        json_schema_extra = {
            "example": {
                "s3Key": "videos/meeting.mp4",
                "bucket": "my-bucket",
                "fileName": "meeting.mp4",
                "videoId": "video-123-abc"
            }
        }


class ProcessVideoResponse(BaseModel):
    """Response from video processing"""
    result: str = Field(..., description="Processing result message")
    error: Optional[str] = Field(None, description="Error message if processing failed")
    stats: Optional[dict] = Field(None, description="Processing statistics")

    class Config:
        json_schema_extra = {
            "example": {
                "result": "Video processed successfully",
                "error": None,
                "stats": {
                    "frames_processed": 1500,
                    "faces_detected": 25,
                    "tracks_created": 3,
                    "processing_time_seconds": 45.2
                }
            }
        }
