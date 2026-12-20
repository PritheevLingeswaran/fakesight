"""
API Services

Business logic layer wrapping the inference engine for API use.
"""

import time
import uuid
import base64
import shutil
from pathlib import Path
from logging import getLogger, Logger
from typing import Optional

import cv2
import numpy as np

from config import AI_FACE_DETECTOR_PATH
from inference.ai_image_detector import AIFaceDetector
from inference.inference_engine import InferenceEngine
from utils.config_dataclasses import InferenceConfig
from utils.config_services import ConfigService
from utils.inference_results_dataclasses import VideoInferenceResult
from api.config import APISettings
from api.schemas import (
    AnalysisOptions,
    AnalysisResponse,
    AggregationMetadata,
    FrameResult,
    BoundingBox,
    FaceAnalysis,
    ImageAnalysisResponse,
)


class InferenceService:
    """Service layer for deepfake inference operations."""

    def __init__(self, settings: APISettings):
        """Initialize the inference service.

        Parameters:
            settings: API settings containing configuration paths
        """
        self.logger: Logger = getLogger("api.services")
        self.settings = settings
        self._engine: Optional[InferenceEngine] = None
        self._config: Optional[InferenceConfig] = None
        self._ai_detector: Optional[AIFaceDetector] = None
        self._ai_detector_tried = False

    def _load_config(self) -> InferenceConfig:
        """Load inference configuration from file or use defaults.

        Returns:
            InferenceConfig: Loaded or default configuration
        """
        if self.settings.inference_config_path and self.settings.inference_config_path.exists():
            self.logger.info(f"Loading config from {self.settings.inference_config_path}")
            config_dict = ConfigService.load_config(self.settings.inference_config_path)
            return InferenceConfig.from_dict(config_dict)

        self.logger.info("Using default inference configuration")
        return InferenceConfig()

    def initialize(self) -> None:
        """Initialize the inference engine.

        This should be called during application startup.
        """
        self.logger.info("Initializing inference service...")
        self._config = self._load_config()
        self._engine = InferenceEngine(config=self._config)
        self.logger.info("Inference service initialized successfully")

    @property
    def engine(self) -> InferenceEngine:
        """Get the inference engine, initializing if needed."""
        if self._engine is None:
            self.initialize()
        return self._engine

    @property
    def ai_detector(self) -> Optional[AIFaceDetector]:
        """AI-generated face detector, loaded on first photo; None when its weights are not installed."""
        if not self._ai_detector_tried:
            self._ai_detector_tried = True
            if AI_FACE_DETECTOR_PATH.exists():
                self._ai_detector = AIFaceDetector(AI_FACE_DETECTOR_PATH, self.engine.device)
            else:
                self.logger.warning(f"{AI_FACE_DETECTOR_PATH} not found: photos are checked for face swaps only")
        return self._ai_detector

    @property
    def is_ready(self) -> bool:
        """Check if the service is ready for inference."""
        return self._engine is not None

    @property
    def device(self) -> str:
        """Get the current inference device."""
        if self._engine is None:
            return "not_initialized"
        return str(self._engine.device)

    def analyze_video(
        self,
        video_path: Path,
        options: AnalysisOptions,
        include_frame_results: bool = False
    ) -> tuple[AnalysisResponse, Optional[Path]]:
        """Analyze a video for deepfake detection.

        Parameters:
            video_path: Path to the video file
            options: Analysis options
            include_frame_results: Whether to include per-frame results

        Returns:
            Tuple of (AnalysisResponse, Optional[Path to gradcam video])
        """
        start_time = time.time()

        gradcam_output_path: Optional[Path] = None
        if options.enable_gradcam:
            video_id = uuid.uuid4().hex[:8]
            gradcam_output_path = self.settings.output_dir / f"gradcam_{video_id}.mp4"

        self.logger.info(f"Starting video analysis: {video_path.name}")
        self.logger.info(f"Options: fps={options.frames_per_second}, "
                        f"aggregation={options.aggregation_method}, "
                        f"gradcam={options.enable_gradcam}")

        result: VideoInferenceResult = self.engine.predict_video(
            video_path=video_path,
            frames_per_second=options.frames_per_second,
            aggregation_method=options.aggregation_method,
            batch_size=options.batch_size,
            enable_gradcam=options.enable_gradcam,
            gradcam_output_path=gradcam_output_path,
            gradcam_alpha=options.gradcam_alpha
        )

        processing_time = time.time() - start_time

        authenticity_score = self._calculate_authenticity_score(result)

        aggregation_metadata = AggregationMetadata(
            method=result.aggregation_metadata.get("method", options.aggregation_method),
            frame_count=result.num_frames_analyzed,
            fake_ratio=result.aggregation_metadata.get("fake_ratio"),
            real_ratio=result.aggregation_metadata.get("real_ratio"),
            average_fake_confidence=result.aggregation_metadata.get("average_fake_confidence"),
            average_real_confidence=result.aggregation_metadata.get("average_real_confidence"),
        )

        frame_results_list: Optional[list[FrameResult]] = None
        if include_frame_results:
            frame_results_list = [
                FrameResult(
                    prediction=fr.prediction,
                    confidence=fr.confidence,
                    probabilities=fr.probabilities
                )
                for fr in result.frame_results
            ]

        response = AnalysisResponse(
            success=True,
            prediction=result.aggregate_prediction,
            confidence=result.aggregate_confidence,
            authenticity_score=authenticity_score,
            num_frames_analyzed=result.num_frames_analyzed,
            aggregation=aggregation_metadata,
            frame_results=frame_results_list,
            gradcam_video_url=None,  # Will be set by router
            processing_time_seconds=round(processing_time, 3)
        )

        self.logger.info(f"Analysis complete: {result.aggregate_prediction} "
                        f"(confidence={result.aggregate_confidence:.4f}, "
                        f"authenticity={authenticity_score:.1f}%, "
                        f"time={processing_time:.2f}s)")

        return response, gradcam_output_path if options.enable_gradcam else None

    def analyze_image(self, image: np.ndarray) -> ImageAnalysisResponse:
        """Analyze every face in a photo.

        Parameters:
            image: Photo in BGR format [H, W, 3]

        Returns:
            ImageAnalysisResponse with one result per face and base64 PNG overlays

        Raises:
            NoFaceDetectedError: if the photo has no detectable face
        """
        start_time = time.time()

        result = self.engine.predict_faces(
            image,
            max_faces=self.settings.max_faces_per_image,
            gradcam_alpha=self.settings.gradcam_alpha
        )

        ai = self.ai_detector
        ai_probs = ai.predict(image, [f.bbox for f in result.faces]) if ai else [None] * len(result.faces)

        faces = []
        for face, ai_prob in zip(result.faces, ai_probs):
            swap_fake = face.result.prediction == "FAKE"
            ai_fake = None if ai_prob is None else bool(ai_prob >= ai.threshold)
            if swap_fake:
                confidence = face.result.confidence
            elif ai_fake:
                confidence = float(ai_prob)
            elif ai_prob is not None:
                confidence = min(face.result.confidence, 1.0 - float(ai_prob))  # real only if both models agree
            else:
                confidence = face.result.confidence
            faces.append(FaceAnalysis(
                label="fake" if swap_fake or ai_fake else "real",
                confidence=confidence,
                probabilities=face.result.probabilities,
                face_swap_label=face.result.prediction.lower(),
                ai_generated_probability=None if ai_prob is None else float(ai_prob),
                ai_generated=ai_fake,
                bbox=BoundingBox(x=face.bbox[0], y=face.bbox[1], width=face.bbox[2], height=face.bbox[3]),
                heatmap_png_base64=self._to_png_base64(face.heatmap_overlay),
            ))

        height, width = image.shape[:2]
        response = ImageAnalysisResponse(
            num_faces=len(faces),
            total_faces_detected=result.total_faces_detected,
            faces=faces,
            overlay_png_base64=self._to_png_base64(result.overlay, max_side=self.OVERLAY_MAX_SIDE),
            image_width=width,
            image_height=height,
            processing_time_seconds=round(time.time() - start_time, 3)
        )
        self.logger.info(f"Image analysis complete: {len(faces)} face(s) in {response.processing_time_seconds:.2f}s")
        return response

    # shortcut: whole-photo overlay is downscaled so the JSON stays small; bbox values still use original pixels
    OVERLAY_MAX_SIDE = 1600

    @staticmethod
    def _to_png_base64(image: np.ndarray, max_side: Optional[int] = None) -> str:
        """Encode a BGR image as base64 PNG, optionally shrinking its longest side."""
        if max_side is not None and max(image.shape[:2]) > max_side:
            scale = max_side / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Failed to encode PNG")
        return base64.b64encode(png.tobytes()).decode("ascii")

    def _calculate_authenticity_score(self, result: VideoInferenceResult) -> float:
        """Calculate authenticity score (0-100) from inference result.

        Score of 100 = definitely real, 0 = definitely fake.

        Parameters:
            result: Video inference result

        Returns:
            Authenticity score between 0 and 100
        """
        if result.aggregate_prediction == "REAL":
            return round(result.aggregate_confidence * 100, 2)
        else:
            return round((1 - result.aggregate_confidence) * 100, 2)

    def cleanup_file(self, file_path: Path) -> None:
        """Clean up a file after processing.

        Parameters:
            file_path: Path to file to delete
        """
        try:
            if file_path.exists():
                file_path.unlink()
                self.logger.debug(f"Cleaned up file: {file_path}")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup file {file_path}: {e}")

    def cleanup_directory(self, dir_path: Path) -> None:
        """Clean up a directory and its contents.

        Parameters:
            dir_path: Path to directory to delete
        """
        try:
            if dir_path.exists():
                shutil.rmtree(dir_path)
                self.logger.debug(f"Cleaned up directory: {dir_path}")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup directory {dir_path}: {e}")
