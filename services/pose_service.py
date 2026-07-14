import cv2
import json
import logging
import urllib.request
from pathlib import Path
from typing import Dict, Any, List
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logger = logging.getLogger("ai_exercise_form_analyzer")

# Static names of the 33 MediaPipe pose landmarks (independent of solutions API)
LANDMARK_NAMES = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"
]

# Static list of connections between landmarks to draw the skeleton
POSE_CONNECTIONS = [
    # Nose to eyes
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    # Eyes to ears
    (3, 7), (6, 8),
    # Mouth
    (9, 10),
    # Shoulders
    (11, 12),
    # Arms
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Torso
    (11, 23), (12, 24), (23, 24),
    # Legs
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)
]

class PoseEstimationService:
    """Service to execute body pose tracking using MediaPipe Tasks on extracted video frames."""

    def __init__(self, poses_dir: Path):
        """Initialize the pose estimation service.

        Args:
            poses_dir: Path to save the extracted structured coordinate JSON files.
        """
        self.poses_dir = Path(poses_dir)
        self.poses_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_model_downloaded(self, model_file: str, url: str) -> Path:
        """Download model task file if not already present in the models directory."""
        model_path = self.models_dir / model_file
        if not model_path.exists():
            logger.info(f"Downloading MediaPipe Tasks model from {url}...")
            try:
                urllib.request.urlretrieve(url, str(model_path))
                logger.info(f"Downloaded model successfully to: {model_path}")
            except Exception as e:
                logger.error(f"Failed to download MediaPipe Pose Landmarker model: {e}", exc_info=True)
                raise e
        return model_path

    def process_frames(
        self,
        frames_dir: Path,
        video_name: str,
        annotate: bool = True,
        model_complexity: int = 1,
        poses_dir: Path = None
    ) -> Path:
        """Run MediaPipe Pose Landmarker task on all frames in frames_dir.

        Saves coordinates in a JSON file in self.poses_dir, and if annotate is True,
        overwrites original frames in frames_dir with custom skeleton drawings.

        Args:
            frames_dir: Path to directory containing frame images (e.g. frame_000001.jpg).
            video_name: Original name of the video file.
            annotate: Whether to draw skeleton overlays on the frame images.
            model_complexity: MediaPipe Pose model complexity (0: Lite, 1: Full, 2: Heavy).

        Returns:
            Path: Path to the generated structured pose JSON file.
        
        Raises:
            FileNotFoundError: If frames_dir does not exist.
            ValueError: If no frames are found in frames_dir.
        """
        frames_dir = Path(frames_dir)
        if not frames_dir.exists():
            raise FileNotFoundError(f"Frames directory not found at: {frames_dir}")

        frame_paths = sorted(list(frames_dir.glob("frame_*.jpg")))
        if not frame_paths:
            raise ValueError(f"No frames found in frames directory: {frames_dir}")

        # Map complexity index to model filename and official google storage URL
        complexity_map = {
            0: ("pose_landmarker_lite.task", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
            1: ("pose_landmarker_full.task", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"),
            2: ("pose_landmarker_heavy.task", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task")
        }

        model_file, url = complexity_map.get(model_complexity, complexity_map[1])
        model_path = self._ensure_model_downloaded(model_file, url)

        # Configure MediaPipe Pose Landmarker Tasks Options
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_segmentation_masks=False,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        logger.info(f"Starting Task-based pose estimation for '{video_name}' across {len(frame_paths)} frames using {model_file}.")

        pose_records = []
        annotated_count = 0

        # Run pose tracking frame-by-frame inside the Task context manager
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            for idx, frame_path in enumerate(frame_paths):
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    logger.warning(f"Could not read frame at {frame_path}. Skipping.")
                    continue

                # MediaPipe requires RGB images
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                
                # Perform detection
                detection_result = landmarker.detect(mp_image)

                frame_landmarks = []
                detected = False

                if detection_result.pose_landmarks:
                    detected = True
                    pose_lms = detection_result.pose_landmarks[0]

                    # Extract coordinates and visibility score for each of the 33 landmarks
                    for lm_idx, landmark in enumerate(pose_lms):
                        landmark_name = LANDMARK_NAMES[lm_idx] if lm_idx < len(LANDMARK_NAMES) else f"LANDMARK_{lm_idx}"
                        frame_landmarks.append({
                            "index": lm_idx,
                            "name": landmark_name,
                            "x": float(landmark.x),
                            "y": float(landmark.y),
                            "z": float(landmark.z),
                            "visibility": float(landmark.visibility)
                        })

                    # Render skeleton overlay if enabled
                    if annotate:
                        height, width, _ = frame.shape

                        # 1. Draw connections in Neon Cyan (BGR: 255, 255, 0)
                        for start_idx, end_idx in POSE_CONNECTIONS:
                            if start_idx < len(pose_lms) and end_idx < len(pose_lms):
                                lm_start = pose_lms[start_idx]
                                lm_end = pose_lms[end_idx]

                                if lm_start.visibility > 0.5 and lm_end.visibility > 0.5:
                                    start_pt = (int(lm_start.x * width), int(lm_start.y * height))
                                    end_pt = (int(lm_end.x * width), int(lm_end.y * height))
                                    cv2.line(frame, start_pt, end_pt, (255, 255, 0), 3)

                        # 2. Draw landmarks in Neon Magenta (BGR: 180, 0, 255)
                        for lm in pose_lms:
                            if lm.visibility > 0.5:
                                pt = (int(lm.x * width), int(lm.y * height))
                                cv2.circle(frame, pt, 4, (180, 0, 255), -1)

                        # Overwrite original frame with annotated image
                        cv2.imwrite(str(frame_path), frame)
                        annotated_count += 1

                # Append frame record
                pose_records.append({
                    "frame_index": idx + 1,
                    "frame_file": frame_path.name,
                    "detected": detected,
                    "landmarks": frame_landmarks
                })

        # Save structured output to JSON
        target_poses_dir = Path(poses_dir) if poses_dir is not None else self.poses_dir
        target_poses_dir.mkdir(parents=True, exist_ok=True)
        
        output_json_name = f"{Path(video_name).stem}_pose.json"
        output_json_path = target_poses_dir / output_json_name

        payload = {
            "video_name": video_name,
            "total_frames": len(frame_paths),
            "pose_detected_frames": sum(1 for r in pose_records if r["detected"]),
            "frames": pose_records
        }

        with open(output_json_path, 'w') as f:
            json.dump(payload, f, indent=4)

        logger.info(
            f"Completed pose estimation. Structured coordinates saved to {output_json_path}. "
            f"Annotated {annotated_count}/{len(frame_paths)} frames."
        )
        return output_json_path
