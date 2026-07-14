import os
import logging
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename
import uuid
import datetime
import json
from config import Config
from utils import setup_logger, VideoValidationError, ensure_directories_exist
from services import VideoService
from utils.form_analysis import calculate_angle, calculate_score, get_correction, detect_mistakes, calculate_reps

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


# Create a sessions folder if it doesn't exist
SESSIONS_FOLDER = Path(app.config['BASE_DIR']) / 'sessions'
SESSIONS_FOLDER.mkdir(parents=True, exist_ok=True)

def get_session_id():
    """Get or create a unique session ID from the Flask cookie session."""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return session['session_id']

def load_session_data():
    """Load user's session data from the server-side JSON file."""
    sid = get_session_id()
    session_file = SESSIONS_FOLDER / f"{sid}.json"
    if session_file.exists():
        try:
            with open(session_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error reading session file {session_file}: {e}")
    return {"videos": {}}

def save_session_data(data):
    """Save user's session data to the server-side JSON file."""
    sid = get_session_id()
    session_file = SESSIONS_FOLDER / f"{sid}.json"
    try:
        with open(session_file, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        logger.error(f"Error writing session file {session_file}: {e}")

def run_form_analysis(pose_json_path, exercise_type="Auto-Detect"):
    """Run form analysis on pose tracking JSON data and return detailed metrics."""
    with open(pose_json_path, "r") as f:
        pose_data = json.load(f)
        
    knee_angles = []
    hip_angles = []
    elbow_angles = []

    for frame in pose_data.get("frames", []):
        if frame.get("detected"):
            landmarks = frame["landmarks"]
            points = {lm["name"]: (lm["x"], lm["y"]) for lm in landmarks}
            
            # Check left side
            if all(k in points for k in ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"]):
                knee_angles.append(calculate_angle(points["LEFT_HIP"], points["LEFT_KNEE"], points["LEFT_ANKLE"]))
            if all(k in points for k in ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"]):
                hip_angles.append(calculate_angle(points["LEFT_SHOULDER"], points["LEFT_HIP"], points["LEFT_KNEE"]))
            if all(k in points for k in ["LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"]):
                elbow_angles.append(calculate_angle(points["LEFT_SHOULDER"], points["LEFT_ELBOW"], points["LEFT_WRIST"]))
                
    # Calculate averages
    avg_knee_angle = round(sum(knee_angles) / len(knee_angles), 2) if knee_angles else 0
    avg_hip_angle = round(sum(hip_angles) / len(hip_angles), 2) if hip_angles else 0
    avg_elbow_angle = round(sum(elbow_angles) / len(elbow_angles), 2) if elbow_angles else 0

    # Auto-detect exercise type if set to Auto-Detect
    if exercise_type == "Auto-Detect":
        knee_var = max(knee_angles) - min(knee_angles) if knee_angles else 0
        elbow_var = max(elbow_angles) - min(elbow_angles) if elbow_angles else 0
        if knee_var > elbow_var:
            exercise_type = "Squat"
        else:
            exercise_type = "Bicep Curl"
            
    # Calculate reps
    if exercise_type == "Squat":
        reps = calculate_reps(knee_angles)
    else:
        reps = calculate_reps(elbow_angles)

    # Detect mistakes
    mistakes = detect_mistakes(avg_knee_angle, avg_hip_angle, avg_elbow_angle)
    
    # Filter mistakes based on exercise type to keep it professional
    if exercise_type == "Squat":
        mistakes = [m for m in mistakes if "knee" in m.lower() or "hip" in m.lower()]
    elif exercise_type == "Bicep Curl":
        mistakes = [m for m in mistakes if "elbow" in m.lower()]
        
    score = calculate_score(len(mistakes))
    
    if exercise_type == "Squat":
        suggestion = get_correction(avg_knee_angle)
    else:
        suggestion = get_correction(avg_elbow_angle)

    # Generate suggestions
    recommendations = []
    if exercise_type == "Squat":
        if "Keep knees aligned" in mistakes:
            recommendations.append("Focus on driving your knees outwards during the descent to prevent knee valgus.")
        if "Maintain proper hip position" in mistakes:
            recommendations.append("Ensure your hips hinge back before bending your knees, keeping your chest upright.")
        if not mistakes:
            recommendations.append("Excellent squat depth and back alignment! Keep maintaining this form.")
    elif exercise_type == "Bicep Curl":
        if "Bend elbows properly" in mistakes:
            recommendations.append("Keep your elbows tucked close to your torso. Avoid swinging your body to lift the weight.")
        if not mistakes:
            recommendations.append("Great control and range of motion. Keep your wrists straight throughout the curl.")

    return {
        "knee_angle": avg_knee_angle,
        "hip_angle": avg_hip_angle,
        "elbow_angle": avg_elbow_angle,
        "exercise_type": exercise_type,
        "reps": reps,
        "score": score,
        "suggestion": suggestion,
        "mistakes": mistakes,
        "recommendations": recommendations
    }


@app.route('/', methods=['GET'])
def index():
    """Render the homepage/dashboard upload form and video gallery."""
    # Ensure session id is initialized
    get_session_id()
    session_data = load_session_data()
    videos = session_data.get("videos", {})
    
    # Sort videos by upload timestamp descending
    sorted_videos = sorted(videos.values(), key=lambda x: x.get("upload_timestamp", ""), reverse=True)
    return render_template('index.html', videos=sorted_videos)


@app.route('/upload', methods=['POST'])
def upload_video():
    """Handle video uploads, validate content, and trigger frame extraction."""
    logger.info("Received video upload request.")
    
    # 1. Retrieve the file from request
    if 'video' not in request.files:
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": False, "error": "Missing file upload. Please choose a file."}), 400
        flash("Missing file upload. Please choose a file.", "error")
        return redirect(url_for('index'))
        
    uploaded_file = request.files['video']
    exercise_type = request.form.get('exercise_type', 'Auto-Detect')
    
    # Generate unique ID for this video
    video_id = "vid_" + str(uuid.uuid4().hex[:12])
    secure_name = secure_filename(uploaded_file.filename)
    
    # Pre-register in session database
    session_data = load_session_data()
    session_data["videos"][video_id] = {
        "video_id": video_id,
        "video_name": secure_name,
        "upload_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "Processing",
        "exercise_type": exercise_type,
        "resolution": "Pending",
        "fps": 0,
        "duration": "Pending",
        "total_frames": 0,
        "extracted_frames_count": 0,
        "score": 0,
        "suggestion": "Processing..."
    }
    save_session_data(session_data)
    
    try:
        # Run video processing service workflow with isolated folder support
        result = video_service.process_video_upload(uploaded_file, video_id)
        pose_path = result.get("pose_json_path")
        
        if pose_path:
            analysis = run_form_analysis(pose_path, exercise_type)
            
            # Retrieve frames from frames folder to generate previews
            video_frames_dir = Path(result['frames_directory'])
            preview_frames = []
            if video_frames_dir.exists():
                all_frames = sorted([f.name for f in video_frames_dir.glob('frame_*.jpg')])
                if all_frames:
                    total_extracted = len(all_frames)
                    num_previews = min(12, total_extracted)
                    if num_previews > 0:
                        indices = [int(i * (total_extracted - 1) / (num_previews - 1)) if num_previews > 1 else 0 for i in range(num_previews)]
                        preview_frames = [all_frames[idx] for idx in sorted(list(set(indices)))]
                        
            # Update session database with completed results
            session_data = load_session_data()
            video_record = session_data["videos"].get(video_id, {})
            video_record.update({
                "status": "Completed",
                "exercise_type": analysis["exercise_type"],
                "video_path": result.get("video_path"),
                "resolution": result.get("resolution"),
                "fps": result.get("fps"),
                "duration": result.get("duration"),
                "total_frames": result.get("total_frames"),
                "extracted_frames_count": result.get("extracted_frames_count"),
                "frames_directory": result.get("frames_directory"),
                "pose_json_path": result.get("pose_json_path"),
                "pose_json_name": result.get("pose_json_name"),
                "preview_frames": preview_frames,
                "knee_angle": analysis["knee_angle"],
                "hip_angle": analysis["hip_angle"],
                "elbow_angle": analysis["elbow_angle"],
                "reps": analysis["reps"],
                "score": analysis["score"],
                "suggestion": analysis["suggestion"],
                "mistakes": analysis["mistakes"],
                "recommendations": analysis["recommendations"]
            })
            save_session_data(session_data)
            
            # Cache the processing result in session for legacy routes
            session['processing_result'] = video_record
            
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
                return jsonify({"success": True, "video_id": video_id})
            return redirect(url_for('result_dashboard'))
            
        else:
            raise Exception("Pose tracking coordinates file was not created successfully.")
            
    except VideoValidationError as ve:
        # Mark as failed in session database
        session_data = load_session_data()
        if video_id in session_data["videos"]:
            session_data["videos"][video_id]["status"] = "Failed"
            session_data["videos"][video_id]["suggestion"] = "Validation Error"
            session_data["videos"][video_id]["error_message"] = str(ve)
            save_session_data(session_data)
            
        logger.warning(f"Video validation error: {ve}")
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": False, "error": str(ve)}), 400
        flash(str(ve), "error")
        return redirect(url_for('index'))
        
    except Exception as e:
        # Mark as failed in session database
        session_data = load_session_data()
        if video_id in session_data["videos"]:
            session_data["videos"][video_id]["status"] = "Failed"
            session_data["videos"][video_id]["suggestion"] = "Processing Error"
            session_data["videos"][video_id]["error_message"] = str(e)
            save_session_data(session_data)
            
        logger.error(f"Internal server error while processing upload: {e}", exc_info=True)
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": False, "error": "An unexpected server error occurred during video processing."}), 500
        flash("An unexpected server error occurred during video processing.", "error")
        return redirect(url_for('index'))


@app.route('/result', methods=['GET'])
def result_dashboard():
    """Display the processed video metadata and extracted frames preview."""
    # Fallback to the latest video in session database
    session_data = load_session_data()
    videos = session_data.get("videos", {})
    
    if not videos:
        # Check legacy session
        result = session.get('processing_result')
        if not result:
            flash("No active processing result found. Please upload a video.", "error")
            return redirect(url_for('index'))
    else:
        # Sort and pick the latest
        sorted_videos = sorted(videos.values(), key=lambda x: x.get("upload_timestamp", ""), reverse=True)
        result = sorted_videos[0]
        
    preview_frames = result.get("preview_frames", [])
    return render_template('result.html', result=result, preview_frames=preview_frames)


@app.route('/report/<video_id>', methods=['GET'])
def view_report(video_id):
    """Serve a detailed form analysis report for a specific video."""
    session_data = load_session_data()
    videos = session_data.get("videos", {})
    result = videos.get(video_id)
    
    if not result:
        flash("Report not found or has been deleted.", "error")
        return redirect(url_for('index'))
        
    preview_frames = result.get("preview_frames", [])
    return render_template('result.html', result=result, preview_frames=preview_frames)


@app.route('/reanalyze/<video_id>', methods=['POST'])
def reanalyze_video(video_id):
    """Re-runs frame extraction, pose tracking, and form analysis for an existing file."""
    session_data = load_session_data()
    videos = session_data.get("videos", {})
    
    if video_id not in videos:
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": False, "error": "Video record not found."}), 404
        flash("Video record not found.", "error")
        return redirect(url_for('index'))
        
    video_data = videos[video_id]
    video_path = video_data.get("video_path")
    exercise_type = request.form.get("exercise_type", video_data.get("exercise_type", "Auto-Detect"))
    
    if not video_path or not Path(video_path).exists():
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": False, "error": "Source video file has been removed from server."}), 400
        flash("Source video file not found on server.", "error")
        return redirect(url_for('index'))
        
    try:
        filename = Path(video_path).name
        video_frames_dir = Path(app.config['FRAMES_FOLDER']) / video_id
        video_poses_dir = Path(app.config['POSES_FOLDER']) / video_id
        
        ensure_directories_exist(video_frames_dir, video_poses_dir)
        
        # 1. Update status
        video_data["status"] = "Processing"
        video_data["exercise_type"] = exercise_type
        save_session_data(session_data)
        
        # 2. Re-extract frames
        from utils import FrameExtractor
        extracted_count = FrameExtractor.extract_frames(Path(video_path), video_frames_dir)
        
        # 3. Re-run pose estimation
        pose_json_path = video_service.pose_service.process_frames(
            frames_dir=video_frames_dir,
            video_name=filename,
            annotate=True,
            poses_dir=video_poses_dir
        )
        
        # 4. Formulate form analysis
        analysis = run_form_analysis(pose_json_path, exercise_type)
        
        # 5. Extract previews
        all_frames = sorted([f.name for f in video_frames_dir.glob('frame_*.jpg')])
        preview_frames = []
        if all_frames:
            total_extracted = len(all_frames)
            num_previews = min(12, total_extracted)
            if num_previews > 0:
                indices = [int(i * (total_extracted - 1) / (num_previews - 1)) if num_previews > 1 else 0 for i in range(num_previews)]
                preview_frames = [all_frames[idx] for idx in sorted(list(set(indices)))]
                
        # 6. Save update
        video_data.update({
            "status": "Completed",
            "exercise_type": analysis["exercise_type"],
            "extracted_frames_count": extracted_count,
            "preview_frames": preview_frames,
            "knee_angle": analysis["knee_angle"],
            "hip_angle": analysis["hip_angle"],
            "elbow_angle": analysis["elbow_angle"],
            "reps": analysis["reps"],
            "score": analysis["score"],
            "suggestion": analysis["suggestion"],
            "mistakes": analysis["mistakes"],
            "recommendations": analysis["recommendations"],
            "pose_json_path": str(pose_json_path),
            "pose_json_name": pose_json_path.name
        })
        save_session_data(session_data)
        
        session['processing_result'] = video_data
        
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": True, "video_id": video_id})
        return redirect(url_for('view_report', video_id=video_id))
        
    except Exception as e:
        logger.error(f"Error during video reanalysis: {e}", exc_info=True)
        video_data["status"] = "Failed"
        video_data["error_message"] = str(e)
        save_session_data(session_data)
        
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
            return jsonify({"success": False, "error": str(e)}), 500
        flash(f"Reanalysis failed: {e}", "error")
        return redirect(url_for('index'))


@app.route('/download_report/<video_id>', methods=['GET'])
def download_report(video_id):
    """Export the detailed analysis report as a structured JSON download."""
    session_data = load_session_data()
    videos = session_data.get("videos", {})
    
    if video_id not in videos:
        flash("Report not found.", "error")
        return redirect(url_for('index'))
        
    video_data = videos[video_id]
    
    report_content = {
        "report_generated_at": datetime.datetime.now().isoformat(),
        "video_name": video_data.get("video_name"),
        "exercise_type": video_data.get("exercise_type"),
        "upload_timestamp": video_data.get("upload_timestamp"),
        "resolution": video_data.get("resolution"),
        "fps": video_data.get("fps"),
        "duration": video_data.get("duration"),
        "total_frames": video_data.get("total_frames"),
        "analysis_summary": {
            "knee_angle_avg": video_data.get("knee_angle"),
            "hip_angle_avg": video_data.get("hip_angle"),
            "elbow_angle_avg": video_data.get("elbow_angle"),
            "reps_counted": video_data.get("reps"),
            "posture_score": video_data.get("score"),
            "suggestion": video_data.get("suggestion"),
            "detected_mistakes": video_data.get("mistakes", []),
            "personalized_recommendations": video_data.get("recommendations", [])
        }
    }
    
    pose_path = video_data.get("pose_json_path")
    if pose_path and Path(pose_path).exists():
        try:
            with open(pose_path, "r") as f:
                pose_details = json.load(f)
            report_content["pose_coordinates"] = pose_details.get("frames", [])
        except Exception as e:
            logger.error(f"Failed to append pose details to report: {e}")
            
    from flask import Response
    json_str = json.dumps(report_content, indent=4)
    filename = f"AI_Exercise_Report_{Path(video_data.get('video_name')).stem}.json"
    
    return Response(
        json_str,
        mimetype="application/json",
        headers={"Content-disposition": f"attachment; filename={filename}"}
    )


@app.route('/delete/<video_id>', methods=['POST'])
def delete_video(video_id):
    """Clears all stored assets (video, frames, pose JSON) from disk and updates registry."""
    session_data = load_session_data()
    videos = session_data.get("videos", {})
    
    if video_id in videos:
        video_data = videos[video_id]
        
        # 1. Clean up video upload file
        video_path = video_data.get("video_path")
        if video_path:
            p = Path(video_path)
            if p.exists():
                try:
                    p.unlink()
                    logger.info(f"Deleted upload video file: {video_path}")
                except Exception as e:
                    logger.error(f"Error deleting video file {video_path}: {e}")
            if p.parent.exists() and p.parent != Path(app.config['UPLOAD_FOLDER']):
                try:
                    p.parent.rmdir()
                except Exception:
                    pass
                    
        # 2. Clean up frames directory
        frames_dir = video_data.get("frames_directory")
        if frames_dir:
            fd = Path(frames_dir)
            if fd.exists():
                try:
                    for f in fd.iterdir():
                        if f.is_file():
                            f.unlink()
                    fd.rmdir()
                    logger.info(f"Deleted frames folder: {frames_dir}")
                except Exception as e:
                    logger.error(f"Error cleaning frames folder {frames_dir}: {e}")
                    
        # 3. Clean up pose json file
        pose_path = video_data.get("pose_json_path")
        if pose_path:
            pp = Path(pose_path)
            if pp.exists():
                try:
                    pp.unlink()
                    logger.info(f"Deleted pose coordinates file: {pose_path}")
                except Exception as e:
                    logger.error(f"Error deleting pose file {pose_path}: {e}")
            if pp.parent.exists() and pp.parent != Path(app.config['POSES_FOLDER']):
                try:
                    pp.parent.rmdir()
                except Exception:
                    pass

        # 4. Remove registry entry
        del videos[video_id]
        save_session_data(session_data)
        flash("Video and corresponding analysis data deleted successfully.", "success")
    else:
        flash("Video registry item not found.", "error")
        
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
        return jsonify({"success": True, "message": "Video successfully deleted."})
    return redirect(url_for('index'))


@app.route('/frames/<filename>', methods=['GET'])
def serve_legacy_frame(filename):
    """Serve specific extracted frame images directly to the client browser."""
    return send_from_directory(app.config['FRAMES_FOLDER'], filename)


@app.route('/frames/<video_id>/<filename>', methods=['GET'])
def serve_frame(video_id, filename):
    """Serve specific isolated frame images directly to the client browser."""
    video_frames_dir = Path(app.config['FRAMES_FOLDER']) / video_id
    return send_from_directory(str(video_frames_dir), filename)


# Error Handlers to guarantee the application never crashes
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    """Handle files exceeding MAX_CONTENT_LENGTH configuration setting."""
    max_mb = app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024)
    msg = f"The uploaded file exceeds the size limit of {max_mb:.0f} MB."
    logger.warning(f"File upload rejected: {msg}")
    
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
        return jsonify({"success": False, "error": msg}), 413
    flash(msg, "error")
    return redirect(url_for('index'))


@app.errorhandler(Exception)
def handle_unexpected_exception(e):
    """Catch-all handler for unexpected system exceptions."""
    logger.error(f"Global handler caught an unhandled exception: {e}", exc_info=True)
    
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.args.get('format') == 'json':
        return jsonify({"success": False, "error": "An unexpected internal server error occurred."}), 500
    flash("An unexpected internal system error occurred. Please try again.", "error")
    return redirect(url_for('index'))


if __name__ == '__main__':
    # Run development server on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
