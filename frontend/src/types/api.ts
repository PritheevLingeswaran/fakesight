export interface AnalysisOptions {
  frames_per_second: number;
  aggregation_method: 'majority' | 'average' | 'weighted_average' | 'max_confidence' | 'threshold';
  enable_gradcam: boolean;
  gradcam_alpha: number;
  batch_size: number;
  include_frame_results: boolean;
}

export interface FrameResult {
  prediction: 'FAKE' | 'REAL';
  confidence: number;
  probabilities: {
    FAKE: number;
    REAL: number;
  };
}

export interface AggregationMetadata {
  method: string;
  frame_count: number;
  fake_ratio?: number;
  real_ratio?: number;
  average_fake_confidence?: number;
  average_real_confidence?: number;
}

export interface AnalysisResponse {
  success: boolean;
  prediction: 'FAKE' | 'REAL';
  confidence: number;
  authenticity_score: number;
  num_frames_analyzed: number;
  aggregation: AggregationMetadata;
  frame_results?: FrameResult[];
  gradcam_video_url?: string;
  processing_time_seconds: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  device: string;
  version: string;
}

export interface ErrorResponse {
  success: false;
  error: string;
  detail?: string;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FaceAnalysis {
  label: 'real' | 'fake';
  confidence: number;
  probabilities: Record<string, number>;
  face_swap_label: 'real' | 'fake';
  /** null when the AI-generated face model is not installed on the server */
  ai_generated_probability: number | null;
  ai_generated: boolean | null;
  bbox: BoundingBox;
  heatmap_png_base64: string;
}

export interface ImageAnalysisResponse {
  success: boolean;
  num_faces: number;
  total_faces_detected: number;
  faces: FaceAnalysis[];
  overlay_png_base64: string;
  image_width: number;
  image_height: number;
  processing_time_seconds: number;
}
