import cv2
from pathlib import Path
import logging

logger = logging.getLogger("ai_exercise_form_analyzer")

class FrameExtractionError(Exception):
    """Exception raised when frame extraction fails."""
    pass

class FrameExtractor:
    """Class responsible for extracting and saving frames from video files."""

    @staticmethod
    def clear_directory(directory: Path) -> None:
        """Clear all files in the target directory except placeholder files.
        
        Args:
            directory: Path to the directory to clear.
        """
        if not directory.exists():
            return
            
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.name != '.gitkeep':
                try:
                    file_path.unlink()
                except OSError as e:
                    logger.warning(f"Could not delete file {file_path}: {e}")

    @staticmethod
    def extract_frames(video_path: Path, output_dir: Path) -> int:
        """Extract every frame from the video and save them sequentially.
        
        Saves frames in output_dir as frame_000001.jpg, frame_000002.jpg, etc.
        Clears preexisting frames before starting extraction to avoid mixed runs.
        
        Args:
            video_path: Absolute Path to the video file.
            output_dir: Absolute Path to the folder where frames will be saved.
            
        Returns:
            int: Number of frames successfully extracted and saved.
            
        Raises:
            FileNotFoundError: If the video path does not exist.
            FrameExtractionError: If extraction fails or zero frames are retrieved.
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found at: {video_path}")

        # Ensure directory exists and clean it
        output_dir.mkdir(parents=True, exist_ok=True)
        FrameExtractor.clear_directory(output_dir)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FrameExtractionError("Could not open the video file stream for extraction.")

        frame_index = 0
        saved_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame is None or frame.size == 0:
                    continue
                
                frame_index += 1
                # Format: frame_000001.jpg, frame_000002.jpg, ...
                frame_filename = f"frame_{frame_index:06d}.jpg"
                frame_path = output_dir / frame_filename

                # Save frame image using OpenCV imwrite
                # Using standard jpg format (Member 2 compatible)
                success = cv2.imwrite(str(frame_path), frame)
                if success:
                    saved_count += 1
                else:
                    logger.warning(f"Failed to write frame to: {frame_path}")

            if saved_count == 0:
                raise FrameExtractionError("Zero frames were extracted from the video stream.")

            logger.info(f"Successfully extracted {saved_count} frames to {output_dir}")
            return saved_count

        except Exception as e:
            logger.error(f"Error during frame extraction: {e}", exc_info=True)
            raise FrameExtractionError(f"Frame extraction failed: {str(e)}")
        finally:
            cap.release()
