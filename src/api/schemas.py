"""
API Request/Response Schemas

Pydantic models for API validation and serialization.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field


class AnalysisOptions(BaseModel):
    """Options for video analysis request."""

    frames_per_second: int = Field(
        default=1,
        ge=1,
        le=30,
        description="Number of frames to sample per second"
    )
    aggregation_method: Literal[
        "majority",
        "average",
        "weighted_average",
        "max_confidence",
        "threshold"
    ] = Field(
        default="weighted_average",
        description="Method to aggregate frame predictions"
    )
    enable_gradcam: bool = Field(
        default=True,
        description="Generate GradCAM visualization video"
    )
    gradcam_alpha: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="GradCAM overlay transparency (0=transparent, 1=opaque)"
    )
    batch_size: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Batch size for inference"
    )


class FrameResult(BaseModel):
    """Result for a single frame."""

    prediction: str = Field(description="Predicted class (FAKE or REAL)")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score for the prediction"
    )
    probabilities: dict[str, float] = Field(
        description="Probability for each class"
    )


class AggregationMetadata(BaseModel):
    """Metadata about score aggregation."""

    method: str = Field(description="Aggregation method used")
    frame_count: int = Field(description="Number of frames analyzed")
    fake_ratio: Optional[float] = Field(
        default=None,
        description="Ratio of frames predicted as FAKE"
    )
    real_ratio: Optional[float] = Field(
        default=None,
        description="Ratio of frames predicted as REAL"
    )
    average_fake_confidence: Optional[float] = Field(
        default=None,
        description="Average confidence for FAKE predictions"
    )
    average_real_confidence: Optional[float] = Field(
        default=None,
        description="Average confidence for REAL predictions"
    )


class AnalysisResponse(BaseModel):
    """Response for video analysis."""

    success: bool = Field(description="Whether analysis completed successfully")
    prediction: str = Field(description="Overall prediction (FAKE or REAL)")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall confidence score"
    )
    authenticity_score: float = Field(
        ge=0.0,
        le=100.0,
        description="Authenticity score (100 = definitely real, 0 = definitely fake)"
    )
    num_frames_analyzed: int = Field(description="Number of frames analyzed")
    aggregation: AggregationMetadata = Field(
        description="Aggregation details"
    )
    frame_results: Optional[list[FrameResult]] = Field(
        default=None,
        description="Per-frame results (if requested)"
    )
    gradcam_video_url: Optional[str] = Field(
        default=None,
        description="URL to download GradCAM visualization video"
    )
    processing_time_seconds: float = Field(
        description="Total processing time in seconds"
    )


class BoundingBox(BaseModel):
    """Face box in the original photo, in pixels."""

    x: int = Field(description="Left edge")
    y: int = Field(description="Top edge")
    width: int = Field(description="Box width")
    height: int = Field(description="Box height")


class FaceAnalysis(BaseModel):
    """Result for one face in a photo."""

    label: Literal["real", "fake"] = Field(description="Overall verdict: fake if face-swapped or AI-generated")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the label (0-1)")
    probabilities: dict[str, float] = Field(description="Face-swap model probability for each class (REAL, FAKE)")
    face_swap_label: Literal["real", "fake"] = Field(description="Verdict of the face-swap (deepfake) model alone")
    ai_generated_probability: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Probability the face is fully AI-generated (FLUX, SDXL, DALL-E, Gemini...); null if that model is not installed")
    ai_generated: Optional[bool] = Field(default=None, description="ai_generated_probability is above the model's threshold")
    bbox: BoundingBox = Field(description="Face location in the photo")
    heatmap_png_base64: str = Field(description="GradCAM overlay of this face crop, base64 PNG")


class ImageAnalysisResponse(BaseModel):
    """Response for photo analysis."""

    success: bool = Field(default=True)
    num_faces: int = Field(description="Number of faces analyzed (one result each)")
    total_faces_detected: int = Field(description="Faces found; only the first max_faces are analyzed")
    faces: list[FaceAnalysis] = Field(description="Results per face, most confident detection first")
    overlay_png_base64: str = Field(description="Whole photo with GradCAM on every analyzed face, base64 PNG")
    image_width: int = Field(description="Original photo width in pixels")
    image_height: int = Field(description="Original photo height in pixels")
    processing_time_seconds: float = Field(description="Total processing time in seconds")


class ErrorResponse(BaseModel):
    """Error response model."""

    success: bool = Field(default=False)
    error: str = Field(description="Error message")
    detail: Optional[str] = Field(
        default=None,
        description="Detailed error information"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    model_loaded: bool = Field(description="Whether the model is loaded")
    device: str = Field(description="Inference device (cpu/cuda)")
    version: str = Field(description="API version")
