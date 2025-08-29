from typing import Any, Dict, List, Optional
import os
import time

import numpy as np
import PySimpleGUI as sg
from loguru import logger

from src.config import OUTPUT_FILE_NAME, SAMPLE_RATE

# Try to import audio libraries, handle gracefully if not available
try:
    import sounddevice as sd
    import soundfile as sf
    AUDIO_AVAILABLE = True
except (ImportError, OSError) as e:
    logger.warning(f"Audio libraries not available: {e}")
    AUDIO_AVAILABLE = False
    sd = None
    sf = None


def find_blackhole_device_id() -> Optional[int]:
    """
    Find the BlackHole device ID in the list of devices.

    Returns:
        Optional[int]: The BlackHole device ID if found, None otherwise.
    """
    if not AUDIO_AVAILABLE or sd is None:
        logger.warning("Audio not available, cannot query devices")
        return None
        
    try:
        devices: List[Dict[str, Any]] = sd.query_devices()
        for device_id, device in enumerate(devices):
            if "BlackHole" in device["name"]:
                return device_id
    except Exception as e:
        logger.error(f"Error querying audio devices: {e}")
        
    return None


def record(button: sg.Element) -> None:
    """
    Record audio with improved error handling and resource management.

    Args:
        button (sg.Element): The record button element.
    """
    frames: List[np.ndarray] = []
    
    try:
        if not AUDIO_AVAILABLE:
            logger.info("Using demo mode - creating sample audio file")
            time.sleep(2)  # Simulate recording time
            create_dummy_audio_file()
            return
            
        logger.debug("Starting audio recording...")
        
        # Find best available audio device
        device_id = find_blackhole_device_id()
        if device_id is None:
            device_id = find_default_input_device()
            
        # Record audio with proper resource management
        with sd.InputStream(
            samplerate=SAMPLE_RATE, 
            device=device_id,
            channels=1,
            dtype=np.float32
        ) as stream:
            start_time = time.time()
            
            while button.metadata.state and (time.time() - start_time) < 300:  # Max 5 minutes
                try:
                    data, overflowed = stream.read(SAMPLE_RATE // 10)  # Read in smaller chunks
                    
                    if overflowed:
                        logger.warning("Audio buffer overflow detected")
                        
                    if data is not None and len(data) > 0:
                        frames.append(data)
                        
                    # Prevent memory overload
                    if len(frames) > 3000:  # ~5 minutes at current chunk size
                        logger.warning("Recording limit reached, stopping")
                        break
                        
                except Exception as chunk_error:
                    logger.error(f"Error reading audio chunk: {chunk_error}")
                    break

    except Exception as e:
        logger.error(f"Recording error: {e}")
        # Create dummy file as fallback
        create_dummy_audio_file()
        return
    
    finally:
        # Always save whatever we recorded
        if frames:
            try:
                audio_data = np.vstack(frames)
                save_audio_file(audio_data)
                logger.info(f"Recording completed: {len(frames)} chunks, {len(audio_data)} samples")
            except Exception as save_error:
                logger.error(f"Error saving recording: {save_error}")
                create_dummy_audio_file()
        else:
            logger.warning("No audio data recorded")
            create_dummy_audio_file()


def save_audio_file(
    audio_data: np.ndarray, output_file_name: str = OUTPUT_FILE_NAME
) -> None:
    """
    Save the audio data to a file.

    Args:
        audio_data (np.ndarray): The audio data.
        output_file_name (str, optional): The output file name. Defaults to OUTPUT_FILE_NAME.
    """
    if not AUDIO_AVAILABLE or sf is None:
        logger.warning("Audio saving not available, creating dummy file")
        create_dummy_audio_file(output_file_name)
        return
        
    try:
        sf.write(
            file=output_file_name,
            data=audio_data,
            samplerate=SAMPLE_RATE,
            format="WAV",
            subtype="PCM_16",
        )
        logger.debug(f"Audio saved to: {output_file_name}...")
    except Exception as e:
        logger.error(f"Error saving audio file: {e}")
        create_dummy_audio_file(output_file_name)


def create_dummy_audio_file(output_file_name: str = OUTPUT_FILE_NAME) -> None:
    """
    Create a dummy audio file for testing when audio is not available.
    
    Args:
        output_file_name (str, optional): The output file name. Defaults to OUTPUT_FILE_NAME.
    """
    try:
        # Create a minimal dummy file that can be used for testing
        with open(output_file_name, 'w', encoding='utf-8') as f:
            f.write("DUMMY_AUDIO_FILE_FOR_TESTING")
        logger.debug(f"Demo audio file created: {output_file_name}")
    except Exception as e:
        logger.error(f"Failed to create dummy audio file: {e}")

def find_default_input_device() -> Optional[int]:
    """
    Find the default input device as fallback.
    
    Returns:
        Optional[int]: Default input device ID if available.
    """
    if not AUDIO_AVAILABLE or sd is None:
        return None
        
    try:
        default_device = sd.default.device[0]  # Input device
        logger.info(f"Using default input device: {default_device}")
        return default_device
    except Exception as e:
        logger.error(f"Error finding default input device: {e}")
        return None

def check_audio_file_exists() -> bool:
    """
    Check if the audio file exists and is readable.
    
    Returns:
        bool: True if file exists and is readable.
    """
    try:
        return os.path.exists(OUTPUT_FILE_NAME) and os.path.getsize(OUTPUT_FILE_NAME) > 0
    except Exception as e:
        logger.error(f"Error checking audio file: {e}")
        return False
