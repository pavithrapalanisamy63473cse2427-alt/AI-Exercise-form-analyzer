import cv2
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class VideoMetadata:
    """Data class to represent video metadata details."""
    name: str
    resolution: str  # Format: "Width x Height"
    fps: float
    duration_seconds: float
    frame_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata details into a structured dictionary."""
        return {
            "name": self.name,
            "resolution": self.resolution,
            "fps": round(self.fps, 2),
            "duration": f"{self.duration_seconds:.2f}s",
            "frame_count": self.frame_count
        }


class VideoHandler:
    """Handler responsible for extracting metadata from video files using OpenCV."""

    @staticmethod
    def get_metadata(video_path: Path) -> VideoMetadata:
        """Extract metadata from the specified video path.
        
        Args:
            video_path: Absolute Path to the video file.
            
        Returns:
            VideoMetadata: Object containing extracted video metadata.
            
        Raises:
            FileNotFoundError: If the video file doesn't exist.
            ValueError: If video details cannot be read.
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found at: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError("Failed to open the video file stream.")

            # Retrieve video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Handle edge cases (e.g. division by zero or empty values)
            if fps <= 0:
                fps = 30.0  # Fallback FPS

            if frame_count < 0:
                frame_count = 0

            resolution = f"{width}x{height}"
            duration = frame_count / fps

            return VideoMetadata(
                name=video_path.name,
                resolution=resolution,
                fps=fps,
                duration_seconds=duration,
                frame_count=frame_count
            )
        finally:
            cap.release()
