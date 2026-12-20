import { useEffect, useRef } from 'react';
import { motion } from 'framer-motion';
import { CheckCircle, XCircle, Clock, Users, RotateCcw } from 'lucide-react';
import type { ImageAnalysisResponse } from '../types/api';

interface ImageResultsProps {
  file: File;
  result: ImageAnalysisResponse;
  onReset: () => void;
}

const pngSrc = (base64: string) => `data:image/png;base64,${base64}`;

export const ImageResults = ({ file, result, onReset }: ImageResultsProps) => {
  const originalRef = useRef<HTMLImageElement>(null);

  // Show the uploaded file; the object URL is freed when the file changes or the view closes
  useEffect(() => {
    const url = URL.createObjectURL(file);
    if (originalRef.current) originalRef.current.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const anyFake = result.faces.some((face) => face.label === 'fake');

  return (
    <motion.div
      className="results-container"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
    >
      {/* Overall verdict: manipulated if any face is fake */}
      <div className="score-section">
        <motion.div
          className={`verdict ${anyFake ? 'fake' : 'real'}`}
          initial={{ scale: 0.8, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ delay: 0.2 }}
        >
          {anyFake ? (
            <XCircle size={32} className="verdict-icon" />
          ) : (
            <CheckCircle size={32} className="verdict-icon" />
          )}
          <span className="verdict-text">
            {anyFake ? 'Likely Manipulated' : 'Likely Authentic'}
          </span>
          <span className="confidence">
            {result.num_faces} {result.num_faces === 1 ? 'face' : 'faces'} analyzed
          </span>
        </motion.div>
      </div>

      {/* Original and heatmap side by side */}
      <div className="gradcam-section">
        <h4>GradCAM Visualization</h4>
        <p className="gradcam-hint">
          Red areas indicate regions the model found suspicious
        </p>
        <div className="image-compare">
          <figure>
            <img ref={originalRef} alt={`Original photo: ${file.name}`} />
            <figcaption>Original</figcaption>
          </figure>
          <figure>
            <img
              src={pngSrc(result.overlay_png_base64)}
              alt="Photo with the GradCAM heatmap over each detected face"
            />
            <figcaption>Heatmap</figcaption>
          </figure>
        </div>
      </div>

      {/* One card per face */}
      <div className="face-results">
        {result.faces.map((face, index) => {
          const percent = face.confidence * 100;
          return (
            <div key={index} className="face-card">
              <img
                className="face-crop"
                src={pngSrc(face.heatmap_png_base64)}
                alt={`Face ${index + 1} with GradCAM heatmap`}
              />
              <div className="face-details">
                <span className={`face-verdict ${face.label}`}>
                  {face.label === 'real' ? <CheckCircle size={18} /> : <XCircle size={18} />}
                  Face {index + 1}: {face.label === 'real' ? 'Real' : 'Fake'}
                </span>
                <div
                  className="prob-bar"
                  role="progressbar"
                  aria-label={`Face ${index + 1} confidence`}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(percent)}
                >
                  <motion.div
                    className={`prob-fill ${face.label}`}
                    initial={{ width: 0 }}
                    animate={{ width: `${percent.toFixed(1)}%` }}
                    transition={{ duration: 0.8, delay: 0.3 }}
                  />
                </div>
                <span className="face-confidence">{percent.toFixed(1)}% confidence</span>
                <span className="face-confidence">
                  Face swap: {face.face_swap_label === 'fake' ? 'detected' : 'not detected'}
                  {face.ai_generated_probability !== null &&
                    ` · AI-generated: ${face.ai_generated ? 'likely' : 'unlikely'} (${(face.ai_generated_probability * 100).toFixed(1)}%)`}
                </span>
              </div>
            </div>
          );
        })}
        {result.total_faces_detected > result.num_faces && (
          <p className="gradcam-hint">
            Showing the first {result.num_faces} of {result.total_faces_detected} faces found.
          </p>
        )}
      </div>

      <div className="stats-grid">
        <div className="stat-card">
          <Users size={24} />
          <div className="stat-content">
            <span className="stat-value">{result.num_faces}</span>
            <span className="stat-label">Faces Analyzed</span>
          </div>
        </div>

        <div className="stat-card">
          <Clock size={24} />
          <div className="stat-content">
            <span className="stat-value">{result.processing_time_seconds.toFixed(1)}s</span>
            <span className="stat-label">Processing Time</span>
          </div>
        </div>
      </div>

      <div className="actions">
        <button className="btn-secondary" onClick={onReset}>
          <RotateCcw size={18} />
          Analyze Another File
        </button>
      </div>
    </motion.div>
  );
};
