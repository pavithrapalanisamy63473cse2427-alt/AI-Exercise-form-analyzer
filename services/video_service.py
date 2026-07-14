import logging
from pathlib import Path
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename
from utils import (
    ensure_directories_exist,
    VideoValidator,
    VideoValidationError,
    VideoHandler,
    FrameExtractor,
    VideoMetadata
)
from services.pose_service import PoseEstimationService

logger = logging.getLogger("ai_exercise_form_analyzer")

class VideoService:
    """Orchestration service coordinating validation, persistence, and extraction."""

    def __init__(self, upload_dir: Path, frames_dir: Path, log_dir: Path, poses_dir: Path, allowed_extensions: set, max_size_bytes: int):
        self.upload_dir = Path(upload_dir)
        self.frames_dir = Path(frames_dir)
        self.log_dir = Path(log_dir)
        self.poses_dir = Path(poses_dir)
        
        # Ensure directories exist upon service initialization
        ensure_directories_exist(self.upload_dir, self.frames_dir, self.log_dir, self.poses_dir)
        
        # Instantiate validator
        self.validator = VideoValidator(
            allowed_extensions=allowed_extensions,
            max_size_bytes=max_size_bytes,
            upload_dir=self.upload_dir
        )

        # Instantiate pose estimation service
        self.pose_service = PoseEstimationService(poses_dir=self.poses_dir)

    def process_video_upload(self, file_storage: FileStorage, video_id: str = None) -> dict:
        """Process the uploaded file end-to-end.
        
        This workflow runs filename metadata checks, writes the file safely to the upload directory,
        performs corruption/size checks, parses metadata, and extracts video frames.
        
        Args:
            file_storage: The Flask request file object (Werkzeug FileStorage).
            video_id: An optional unique identifier to isolate files.
            
        Returns:
            dict: Structured success result map with video metadata and frame extraction stats.
            
        Raises:
            VideoValidationError: On validation failures (size, duplicate, format, corruption).
            Exception: On internal processing issues.
        """
        # 1. Check if a file was actually submitted
        if not file_storage or file_storage.filename == '':
            raise VideoValidationError("No file was uploaded. Please select a valid video file.")

        filename = secure_filename(file_storage.filename)
        
        # 2. Run initial filename pre-validation (extension & duplicate filename checks)
        self.validator.validate_metadata(filename)
        
        # Isolate paths if video_id is provided
        if video_id:
            video_upload_dir = self.upload_dir / video_id
            video_frames_dir = self.frames_dir / video_id
            video_poses_dir = self.poses_dir / video_id
            ensure_directories_exist(video_upload_dir, video_frames_dir, video_poses_dir)
            target_path = video_upload_dir / filename
        else:
            video_upload_dir = self.upload_dir
            video_frames_dir = self.frames_dir
            video_poses_dir = self.poses_dir
            target_path = self.upload_dir / filename
        
        try:
            # 3. Save the file to the uploads directory
            file_storage.save(str(target_path))
            logger.info(f"Video file saved successfully to: {target_path}")

            # 4. Perform post-save content checks (file size & OpenCV corruption/stream readable check)
            self.validator.validate_file_content(target_path)
            
            # 5. Retrieve video metadata properties via OpenCV properties
            metadata: VideoMetadata = VideoHandler.get_metadata(target_path)
            logger.info(f"Extracted metadata: {metadata.to_dict()}")

            # 6. Extract all frames sequentially to the frames folder
            extracted_count = FrameExtractor.extract_frames(target_path, video_frames_dir)
            logger.info(f"Extracted {extracted_count} frames from {filename} into {video_frames_dir}")

            # 6b. Run pose estimation on extracted frames, overwriting them with custom overlays
            pose_json_path = self.pose_service.process_frames(
                frames_dir=video_frames_dir,
                video_name=filename,
                annotate=True,
                poses_dir=video_poses_dir
            )

            # 7. Formulate success response payload
            return {
                "success": True,
                "message": "Video uploaded, frame extraction and pose estimation completed successfully.",
                "video_name": metadata.name,
                "video_path": str(target_path),
                "resolution": metadata.resolution,
                "fps": round(metadata.fps, 2),
                "duration": f"{metadata.duration_seconds:.2f} seconds",
                "total_frames": metadata.frame_count,
                "extracted_frames_count": extracted_count,
                "frames_directory": str(video_frames_dir),
                "pose_json_path": str(pose_json_path),
                "pose_json_name": pose_json_path.name
            }

        except VideoValidationError as ve:
            # Delete file if validation failed post-save
            if target_path.exists():
                try:
                    target_path.unlink()
                    logger.info(f"Cleaned up invalid file at: {target_path}")
                except OSError as err:
                    logger.error(f"Failed to delete invalid file {target_path}: {err}")
            logger.warning(f"Validation failed during processing of '{filename}': {ve}")
            raise ve
            
        except Exception as e:
            # Clean up the file on unexpected exceptions
            if target_path.exists():
                try:
                    target_path.unlink()
                    logger.info(f"Cleaned up file after system error: {target_path}")
                except OSError as err:
                    logger.error(f"Failed to delete file {target_path}: {err}")
            logger.error(f"Unexpected error processing video '{filename}': {e}", exc_info=True)
            raise e
