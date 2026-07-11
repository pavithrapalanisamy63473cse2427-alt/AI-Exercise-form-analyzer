import os
import logging
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

import json
from config import Config
from utils import setup_logger, VideoValidationError
from services import VideoService
from utils.form_analysis import calculate_angle, calculate_score, get_correction

# Initialize Flask application
app = Flask(__name__)
app.config.from_object(Config)

# Configure logger
logger = setup_logger(app.config['LOG_FOLDER'])

# Initialize the video processing orchestrator service
video_service = VideoService(
    upload_dir=app.config['UPLOAD_FOLDER'],
    frames_dir=app.config['FRAMES_FOLDER'],
    log_dir=app.config['LOG_FOLDER'],
    poses_dir=app.config['POSES_FOLDER'],
    allowed_extensions=app.config['ALLOWED_EXTENSIONS'],
    max_size_bytes=app.config['MAX_CONTENT_LENGTH']
)


@app.route('/', methods=['GET'])
def index():
    """Render the homepage upload form."""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    """Handle video uploads, validate content, and trigger frame extraction."""
    logger.info("Received video upload request.")
    
    # 1. Retrieve the file from request
    if 'video' not in request.files:
        flash("Missing file upload. Please choose a file.", "error")
        return redirect(url_for('index'))
        
    uploaded_file = request.files['video']
    
    try:
        # 2. Run video processing service workflow
        result = video_service.process_video_upload(uploaded_file)
        pose_path = result.get("pose_json_path")
        if pose_path:
            with open(pose_path, "r") as f:
                pose_data = json.load(f)
            knee_angles = []
            hip_angles = []
            elbow_angles = []

            for frame in pose_data["frames"]:
                if frame.get("detected"):
                   landmarks = frame["landmarks"]

                   points = {}

                   for landmark in landmarks:
                       points[landmark["name"]] = (
                           landmark["x"],
                           landmark["y"]
                    )
                   if all(k in points for k in ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"]):
                       knee_angle = calculate_angle(
                           points["LEFT_HIP"],
                           points["LEFT_KNEE"],
                           points["LEFT_ANKLE"]
                       )
                       knee_angles.append(knee_angle)
                   if all(k in points for k in ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"]):
                       hip_angle = calculate_angle(
                           points["LEFT_SHOULDER"],
                           points["LEFT_HIP"],
                           points["LEFT_KNEE"]
                       )
                       hip_angles.append(hip_angle)
                   if all(k in points for k in ["LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"]):
                       elbow_angle = calculate_angle(
                           points["LEFT_SHOULDER"],
                           points["LEFT_ELBOW"],
                           points["LEFT_WRIST"]
                       )
                       elbow_angles.append(elbow_angle)
                   if knee_angles:
                       result["knee_angle"] = round(sum(knee_angles) / len(knee_angles), 2)
                   else:
                       result["knee_angle"] = 0
                   if hip_angles:
                       result["hip_angle"] = round(sum(hip_angles) / len(hip_angles), 2)
                   else:
                       result["hip_angle"] = 0
                   if elbow_angles:
                       result["elbow_angle"] = round(sum(elbow_angles) / len(elbow_angles), 2)
                   else:
                       result["elbow_angle"] = 0
                   mistakes = []
                   score = calculate_score(len(mistakes))
                   suggestion = get_correction(
                       result.get("knee_angle", 0)
                   )
                   result["score"] = score
                   result["suggestion"] = suggestion
                   session['processing_result'] = result
        # 3. Cache the processing result in session
        session['processing_result'] = result
        return redirect(url_for('result_dashboard'))
        
    except VideoValidationError as ve:
        # User validation errors (e.g. duplicate filename, file size, bad type, corruption)
        flash(str(ve), "error")
        return redirect(url_for('index'))
        
    except Exception as e:
        # System errors (e.g. OpenCV internal failures)
        logger.error(f"Internal server error while processing upload: {e}", exc_info=True)
        flash("An unexpected server error occurred during video processing.", "error")
        return redirect(url_for('index'))


@app.route('/result', methods=['GET'])
def result_dashboard():
    """Display the processed video metadata and extracted frames preview."""
    result = session.get('processing_result')
    if not result:
        flash("No active processing result found. Please upload a video.", "error")
        return redirect(url_for('index'))

    # Retrieve frames from frames folder to generate previews
    frames_dir = Path(result['frames_directory'])
    preview_frames = []
    
    if frames_dir.exists():
        # Get sorted list of frame files (e.g., frame_000001.jpg)
        all_frames = sorted([f.name for f in frames_dir.glob('frame_*.jpg')])
        
        if all_frames:
            # Slice down to maximum of 12 preview frames evenly distributed across the duration
            total_extracted = len(all_frames)
            num_previews = min(12, total_extracted)
            
            if num_previews > 0:
                indices = [int(i * (total_extracted - 1) / (num_previews - 1)) if num_previews > 1 else 0 for i in range(num_previews)]
                # Unique list of filenames
                preview_frames = [all_frames[idx] for idx in sorted(list(set(indices)))]

    return render_template('result.html', result=result, preview_frames=preview_frames)


@app.route('/frames/<filename>', methods=['GET'])
def serve_frame(filename):
    """Serve specific extracted frame images directly to the client browser."""
    return send_from_directory(app.config['FRAMES_FOLDER'], filename)


# Error Handlers to guarantee the application never crashes
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    """Handle files exceeding MAX_CONTENT_LENGTH configuration setting."""
    max_mb = app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024)
    msg = f"The uploaded file exceeds the size limit of {max_mb:.0f} MB."
    logger.warning(f"File upload rejected: {msg}")
    flash(msg, "error")
    return redirect(url_for('index'))


@app.errorhandler(Exception)
def handle_unexpected_exception(e):
    """Catch-all handler for unexpected system exceptions."""
    logger.error(f"Global handler caught an unhandled exception: {e}", exc_info=True)
    flash("An unexpected internal system error occurred. Please try again.", "error")
    return redirect(url_for('index'))


if __name__ == '__main__':
    # Run development server on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
