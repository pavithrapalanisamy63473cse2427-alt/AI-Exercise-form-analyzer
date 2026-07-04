import os
from pathlib import Path
from typing import Set
import cv2

class VideoValidationError(Exception):
    """Base exception for all video validation errors."""
    pass

class EmptyUploadError(VideoValidationError):
    """Raised when the uploaded file is empty or missing."""
    pass

class UnsupportedFormatError(VideoValidationError):
    """Raised when the file format is not supported."""
    pass

class DuplicateFilenameError(VideoValidationError):
    """Raised when a file with the same name already exists."""
    pass

class FileTooLargeError(VideoValidationError):
    """Raised when the uploaded file size exceeds the limit."""
    pass

class CorruptedVideoError(VideoValidationError):
    """Raised when the video file is corrupted or unreadable by OpenCV."""
    pass


class VideoValidator:
    """Validator class to enforce video constraints prior to further processing."""

    def __init__(self, allowed_extensions: Set[str], max_size_bytes: int, upload_dir: Path):
        self.allowed_extensions = {ext.lower().lstrip('.') for ext in allowed_extensions}
        self.max_size_bytes = max_size_bytes
        self.upload_dir = upload_dir

    def validate_metadata(self, filename: str) -> None:
        """Validate filename-level constraints (extension, presence, duplicates) before writing to disk.
        
        Args:
            filename: The name of the file to check.
            
        Raises:
            EmptyUploadError: If filename is empty.
            UnsupportedFormatError: If file extension is not allowed.
            DuplicateFilenameError: If filename already exists in upload directory.
        """
        if not filename or filename.strip() == '':
            raise EmptyUploadError("No file selected or empty filename provided.")
            
        path = Path(filename)
        ext = path.suffix.lower().lstrip('.')
        
        if ext not in self.allowed_extensions:
            allowed_str = ", ".join(sorted(list(self.allowed_extensions))).upper()
            raise UnsupportedFormatError(
                f"Unsupported file format '.{ext}'. Supported formats: {allowed_str}"
            )
            
        target_path = self.upload_dir / filename
        if target_path.exists():
            raise DuplicateFilenameError(
                f"A video with the filename '{filename}' already exists in the uploads directory."
            )

    def validate_file_content(self, file_path: Path) -> None:
        """Validate saved file's content constraints (size, corruption).
        
        If validation fails, the file at file_path is expected to be cleaned up by the caller.
        
        Args:
            file_path: Absolute Path to the saved video file.
            
        Raises:
            EmptyUploadError: If file size is 0 bytes.
            FileTooLargeError: If file exceeds maximum size limit.
            CorruptedVideoError: If OpenCV cannot open or read the video.
        """
        if not file_path.exists():
            raise EmptyUploadError("File was not saved successfully.")

        # Check file size
        file_size = file_path.stat().st_size
        if file_size == 0:
            raise EmptyUploadError("The uploaded file is empty (0 bytes).")
            
        if file_size > self.max_size_bytes:
            max_mb = self.max_size_bytes / (1024 * 1024)
            raise FileTooLargeError(
                f"File size ({file_size / (1024*1024):.2f} MB) exceeds "
                f"the maximum limit of {max_mb:.1f} MB."
            )

        # Check corruption with OpenCV
        cap = cv2.VideoCapture(str(file_path))
        try:
            if not cap.isOpened():
                raise CorruptedVideoError(
                    "The video file is corrupted or could not be opened by the video decoder."
                )
                
            # Attempt to read the very first frame to ensure it contains decodable video stream
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                raise CorruptedVideoError(
                    "The video file does not contain any readable video frames or is corrupted."
                )
        finally:
            cap.release()
