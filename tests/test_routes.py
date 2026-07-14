import pytest
import cv2
import numpy as np
from pathlib import Path
from app import app
from services import VideoService
import app as app_module

@pytest.fixture
def client():
    """Fixture to provide a test client for testing Flask routes."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    app.config['SECRET_KEY'] = 'test-key'
    with app.test_client() as client:
        yield client


@pytest.fixture
def sample_video(tmp_path):
    """Fixture to generate a real 1-second synthetic MP4 video file for testing."""
    video_path = tmp_path / "test_exercise.mp4"
    width, height = 320, 240
    fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    for _ in range(30):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Draw a shape in the frame
        cv2.circle(frame, (160, 120), 50, (0, 255, 0), -1)
        out.write(frame)
    out.release()
    return video_path


def test_index_route(client):
    """Verify that the home page loads successfully with the upload form."""
    response = client.get('/')
    assert response.status_code == 200
    assert b"AI Pose Estimation Pipeline" in response.data
    assert b"Drag & drop video here" in response.data


def test_result_route_without_session(client):
    """Verify accessing the results page directly without session redirects to index."""
    response = client.get('/result')
    assert response.status_code == 302
    assert response.headers['Location'] == '/'


def test_upload_route_empty(client):
    """Verify sending an empty post request returns validation warnings or redirects."""
    response = client.post('/upload', data={})
    assert response.status_code == 302
    assert response.headers['Location'] == '/'


def test_upload_real_video(client, sample_video, tmp_path):
    """Verify uploading a real MP4 video triggers successful processing and redirects to result."""
    # Override configuration folders to use isolated temporary directories
    app.config['UPLOAD_FOLDER'] = tmp_path / "uploads"
    app.config['FRAMES_FOLDER'] = tmp_path / "frames"
    app.config['LOG_FOLDER'] = tmp_path / "logs"
    app.config['POSES_FOLDER'] = tmp_path / "poses"
    
    # Re-instantiate the orchestration service with these isolated directories
    app_module.video_service = VideoService(
        upload_dir=app.config['UPLOAD_FOLDER'],
        frames_dir=app.config['FRAMES_FOLDER'],
        log_dir=app.config['LOG_FOLDER'],
        poses_dir=app.config['POSES_FOLDER'],
        allowed_extensions=app.config['ALLOWED_EXTENSIONS'],
        max_size_bytes=app.config['MAX_CONTENT_LENGTH']
    )
    
    with open(sample_video, 'rb') as f:
        data = {
            'video': (f, 'test_exercise.mp4')
        }
        response = client.post('/upload', data=data, content_type='multipart/form-data')
        
    assert response.status_code == 302
    assert response.headers['Location'] == '/result'
    
    # Verify result dashboard contains video metadata details
    result_response = client.get('/result')
    assert result_response.status_code == 200
    assert b"Pose Estimation Successful" in result_response.data
    assert b"test_exercise.mp4" in result_response.data
    assert b"320x240" in result_response.data
    assert b"30.0" in result_response.data
    assert b"30" in result_response.data  # total frame count

    # Verify frames directory has the extracted files
    frames_dir = app.config['FRAMES_FOLDER']
    extracted_frames = sorted(list(frames_dir.glob("**/frame_*.jpg")))
    assert len(extracted_frames) == 30
    assert extracted_frames[0].name == "frame_000001.jpg"
    assert extracted_frames[-1].name == "frame_000030.jpg"

