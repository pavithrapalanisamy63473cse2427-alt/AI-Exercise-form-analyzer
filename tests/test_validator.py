import pytest
from pathlib import Path
from utils.validator import (
    VideoValidator,
    UnsupportedFormatError,
    EmptyUploadError,
    DuplicateFilenameError,
    FileTooLargeError,
    CorruptedVideoError
)

@pytest.fixture
def temp_dirs(tmp_path):
    """Fixture to provide temp directories for testing validator."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    return upload_dir


def test_validate_metadata_success(temp_dirs):
    """Verify that a valid filename does not raise any exception."""
    validator = VideoValidator(
        allowed_extensions={'mp4', 'avi'},
        max_size_bytes=1000,
        upload_dir=temp_dirs
    )
    # Should not raise exception
    validator.validate_metadata("exercise.mp4")
    validator.validate_metadata("workout.AVI")  # Case insensitive check


def test_validate_metadata_empty(temp_dirs):
    """Verify empty filename selection raises EmptyUploadError."""
    validator = VideoValidator(
        allowed_extensions={'mp4'},
        max_size_bytes=1000,
        upload_dir=temp_dirs
    )
    with pytest.raises(EmptyUploadError):
        validator.validate_metadata("")
    
    with pytest.raises(EmptyUploadError):
        validator.validate_metadata("   ")


def test_validate_metadata_unsupported(temp_dirs):
    """Verify that unsupported extensions raise UnsupportedFormatError."""
    validator = VideoValidator(
        allowed_extensions={'mp4'},
        max_size_bytes=1000,
        upload_dir=temp_dirs
    )
    with pytest.raises(UnsupportedFormatError):
        validator.validate_metadata("document.pdf")
        
    with pytest.raises(UnsupportedFormatError):
        validator.validate_metadata("exercise.png")


def test_validate_metadata_duplicate(temp_dirs):
    """Verify that a duplicate filename raises DuplicateFilenameError."""
    validator = VideoValidator(
        allowed_extensions={'mp4'},
        max_size_bytes=1000,
        upload_dir=temp_dirs
    )
    filename = "exercise.mp4"
    
    # Create duplicate file physically in the upload directory
    existing_file = temp_dirs / filename
    existing_file.touch()
    
    with pytest.raises(DuplicateFilenameError):
        validator.validate_metadata(filename)


def test_validate_file_content_empty_file(temp_dirs):
    """Verify 0-byte files raise EmptyUploadError."""
    validator = VideoValidator(
        allowed_extensions={'mp4'},
        max_size_bytes=1000,
        upload_dir=temp_dirs
    )
    empty_file = temp_dirs / "empty.mp4"
    empty_file.touch()  # Creates a 0-byte file
    
    with pytest.raises(EmptyUploadError):
        validator.validate_file_content(empty_file)


def test_validate_file_content_too_large(temp_dirs):
    """Verify files larger than max_size_bytes raise FileTooLargeError."""
    validator = VideoValidator(
        allowed_extensions={'mp4'},
        max_size_bytes=10,  # Max 10 bytes
        upload_dir=temp_dirs
    )
    large_file = temp_dirs / "large.mp4"
    large_file.write_bytes(b"a" * 15)  # 15 bytes > 10 bytes
    
    with pytest.raises(FileTooLargeError):
        validator.validate_file_content(large_file)


def test_validate_file_content_corrupted(temp_dirs):
    """Verify invalid/corrupted files (e.g. text containing mock data) raise CorruptedVideoError."""
    validator = VideoValidator(
        allowed_extensions={'mp4'},
        max_size_bytes=1000,
        upload_dir=temp_dirs
    )
    corrupt_file = temp_dirs / "corrupt.mp4"
    corrupt_file.write_bytes(b"This is not a real video stream file.")
    
    with pytest.raises(CorruptedVideoError):
        validator.validate_file_content(corrupt_file)
