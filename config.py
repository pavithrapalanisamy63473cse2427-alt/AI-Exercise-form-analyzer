import os
from pathlib import Path

class Config:
    """Configuration class for the AI Exercise Form Analyzer application."""
    
    # Base directory of the project
    BASE_DIR = Path(__file__).resolve().parent
    
    # Security key for session signing
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-key-for-ai-exercise-analyzer-129837')
    
    # Output storage directories
    UPLOAD_FOLDER = BASE_DIR / 'uploads'
    FRAMES_FOLDER = BASE_DIR / 'frames'
    LOG_FOLDER = BASE_DIR / 'logs'
    POSES_FOLDER = BASE_DIR / 'poses'
    
    # Limit upload file size to 50MB (50 * 1024 * 1024 bytes)
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024
    
    # Supported exercise video formats
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mpeg'}
