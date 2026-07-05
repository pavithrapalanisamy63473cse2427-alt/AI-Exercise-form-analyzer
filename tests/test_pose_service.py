import pytest
import json
import cv2
import numpy as np
from pathlib import Path
from services.pose_service import PoseEstimationService

@pytest.fixture
def temp_environment(tmp_path):
    """Fixture to set up temporary directories and synthetic frames for testing."""
    frames_dir = tmp_path / "frames"
    poses_dir = tmp_path / "poses"
    frames_dir.mkdir()
    poses_dir.mkdir()

    # Generate 3 synthetic frame images (320x240 black images)
    for idx in range(1, 4):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        # Optionally draw a white line/circle to make it a valid image frame
        cv2.circle(frame, (160, 120), 40, (255, 255, 255), -1)
        frame_path = frames_dir / f"frame_{idx:06d}.jpg"
        cv2.imwrite(str(frame_path), frame)

    return frames_dir, poses_dir


def test_pose_estimation_service_success(temp_environment):
    """Verify that PoseEstimationService runs successfully on frames and outputs JSON."""
    frames_dir, poses_dir = temp_environment
    service = PoseEstimationService(poses_dir=poses_dir)

    # Execute pose estimation (model_complexity=0 is faster for unit testing)
    output_json = service.process_frames(
        frames_dir=frames_dir,
        video_name="test_workout.mp4",
        annotate=True,
        model_complexity=0
    )

    # Assertions
    assert output_json.exists()
    assert output_json.name == "test_workout_pose.json"

    # Verify JSON structure
    with open(output_json, 'r') as f:
        data = json.load(f)

    assert data["video_name"] == "test_workout.mp4"
    assert data["total_frames"] == 3
    assert "pose_detected_frames" in data
    assert len(data["frames"]) == 3

    # Check frame details
    for frame_idx, record in enumerate(data["frames"]):
        assert record["frame_index"] == frame_idx + 1
        assert record["frame_file"] == f"frame_{frame_idx+1:06d}.jpg"
        assert "detected" in record
        assert "landmarks" in record

    # Since it's a plain frame with just a circle, MediaPipe might not detect a full human body.
    # But it should complete without errors even if no human is detected (detected=False).
    # Check that the frame images are written/overwritten
    for idx in range(1, 4):
        frame_path = frames_dir / f"frame_{idx:06d}.jpg"
        assert frame_path.exists()


def test_pose_estimation_missing_directory(tmp_path):
    """Verify that passing a non-existent frames directory raises FileNotFoundError."""
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir()
    service = PoseEstimationService(poses_dir=poses_dir)

    with pytest.raises(FileNotFoundError):
        service.process_frames(
            frames_dir=tmp_path / "nonexistent",
            video_name="test.mp4"
        )


def test_pose_estimation_empty_directory(tmp_path):
    """Verify that passing an empty frames directory raises ValueError."""
    frames_dir = tmp_path / "frames"
    poses_dir = tmp_path / "poses"
    frames_dir.mkdir()
    poses_dir.mkdir()
    service = PoseEstimationService(poses_dir=poses_dir)

    with pytest.raises(ValueError):
        service.process_frames(
            frames_dir=frames_dir,
            video_name="test.mp4"
        )
