from typing import Dict, Any, List
import os
from loguru import logger

# UI Configuration
APPLICATION_WIDTH = 85
THEME = "DarkGray12"

# Audio Configuration
OUTPUT_FILE_NAME = "record.wav"
SAMPLE_RATE = 48000
MAX_RECORDING_TIME = 300  # 5 minutes
MAX_FILE_SIZE_MB = 25     # OpenAI Whisper limit

# AI Configuration
MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]
DEFAULT_MODEL = MODELS[0]
DEFAULT_POSITION = "Python Developer"

# Performance Configuration
MAX_MEMORY_MB = 100       # Maximum memory for audio recording
CHUNK_SIZE = 4800         # Audio chunk size (SAMPLE_RATE // 10)
CLEANUP_INTERVAL = 10     # Operations between cleanup cycles
FILE_RETENTION_HOURS = 1  # Hours to keep old audio files

def validate_configuration() -> Dict[str, Any]:
    """
    Validate application configuration and return status.
    
    Returns:
        Dict containing configuration validation results.
    """
    validation = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "config": {
            "audio_sample_rate": SAMPLE_RATE,
            "max_recording_time": MAX_RECORDING_TIME,
            "default_model": DEFAULT_MODEL,
            "theme": THEME
        }
    }
    
    try:
        # Validate audio configuration
        if SAMPLE_RATE <= 0 or SAMPLE_RATE > 192000:
            validation["errors"].append(f"Invalid sample rate: {SAMPLE_RATE}")
            validation["valid"] = False
            
        if MAX_RECORDING_TIME <= 0 or MAX_RECORDING_TIME > 3600:
            validation["warnings"].append(f"Unusual recording time limit: {MAX_RECORDING_TIME}s")
            
        # Validate model configuration
        if DEFAULT_MODEL not in MODELS:
            validation["errors"].append(f"Default model '{DEFAULT_MODEL}' not in available models")
            validation["valid"] = False
            
        # Validate memory limits
        if MAX_MEMORY_MB <= 0 or MAX_MEMORY_MB > 1000:
            validation["warnings"].append(f"Unusual memory limit: {MAX_MEMORY_MB}MB")
            
        # Check file permissions for output directory
        output_dir = os.path.dirname(OUTPUT_FILE_NAME) or "."
        if not os.access(output_dir, os.W_OK):
            validation["errors"].append(f"Cannot write to output directory: {output_dir}")
            validation["valid"] = False
            
        # Validate chunk size
        if CHUNK_SIZE <= 0 or CHUNK_SIZE > SAMPLE_RATE:
            validation["errors"].append(f"Invalid chunk size: {CHUNK_SIZE}")
            validation["valid"] = False
            
    except Exception as e:
        validation["errors"].append(f"Configuration validation error: {e}")
        validation["valid"] = False
        logger.error(f"Configuration validation failed: {e}")
        
    return validation
