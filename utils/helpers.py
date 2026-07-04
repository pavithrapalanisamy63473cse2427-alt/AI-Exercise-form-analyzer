import logging
import os
from pathlib import Path
from logging.handlers import RotatingFileHandler

def ensure_directories_exist(*dirs: Path) -> None:
    """Create directory paths if they do not exist.
    
    Args:
        *dirs: Variable length list of Path objects representing directories.
    """
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
        # Create a placeholder file to make git keep the folder if empty
        gitkeep = directory / '.gitkeep'
        if not gitkeep.exists():
            try:
                gitkeep.touch()
            except PermissionError:
                # Fallback in case of permission issues in locked environments
                pass

def setup_logger(log_folder: Path) -> logging.Logger:
    """Configure logging to both a file and standard output.
    
    Args:
        log_folder: Path to the logs directory where log files will be saved.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    # Ensure logs directory exists
    ensure_directories_exist(log_folder)
    
    logger = logging.getLogger("ai_exercise_form_analyzer")
    logger.setLevel(logging.INFO)
    
    # Avoid adding duplicate handlers if logger is already configured
    if not logger.handlers:
        log_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
        )
        
        # File handler (rotates at 5MB, keeps 3 backups)
        log_file = log_folder / 'video_processing.log'
        file_handler = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(log_format)
        logger.addHandler(file_handler)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(log_format)
        logger.addHandler(console_handler)
        
    return logger
