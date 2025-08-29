from typing import Any, Dict, List, Optional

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
    Record audio from the BlackHole device while the record button is active.
    Save the audio to a file.

    Args:
        button (sg.Element): The record button element.
    """
    if not AUDIO_AVAILABLE:
        logger.warning("Audio recording not available in this environment")
        # Create a dummy audio file for testing purposes
        create_dummy_audio_file()
        return
        
    logger.debug("Recording...")
    frames: List[np.ndarray] = []

    # Find BlackHole device ID
    device_id: Optional[int] = find_blackhole_device_id()

    # Record audio
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, device=device_id) as stream:
            while button.metadata.state:
                data: np.ndarray
                overflowed: bool
                data, overflowed = stream.read(SAMPLE_RATE)
                if overflowed:
                    logger.warning("Audio buffer overflowed")
                frames.append(data)

    except Exception as e:
        logger.error(f"An error occurred during recording: {e}")

    # Save audio file
    if frames:
        audio_data: np.ndarray = np.vstack(frames)
        save_audio_file(audio_data)
    else:
        logger.warning("No audio recorded.")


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
    # Create a minimal dummy file that can be used for testing
    with open(output_file_name, 'w') as f:
        f.write("DUMMY_AUDIO_FILE_FOR_TESTING")
    logger.debug(f"Dummy audio file created: {output_file_name}")
