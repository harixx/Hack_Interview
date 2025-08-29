from typing import Any, Dict, List, Optional
import os
import time
from typing import Dict, Any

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
    Record audio with improved error handling, memory management, and timeout safety.

    Args:
        button (sg.Element): The record button element.
    """
    frames: List[np.ndarray] = []
    start_time = time.time()
    max_recording_time = 300  # 5 minutes maximum
    
    try:
        if not AUDIO_AVAILABLE:
            logger.info("Using demo mode - creating sample audio file")
            # Simulate recording with periodic checks
            demo_duration = 2
            check_interval = 0.1
            elapsed = 0
            
            while button.metadata.state and elapsed < demo_duration:
                time.sleep(check_interval)
                elapsed += check_interval
                
            create_dummy_audio_file()
            return
            
        logger.debug("Starting audio recording...")
        
        # Find best available audio device
        device_id = find_blackhole_device_id()
        if device_id is None:
            device_id = find_default_input_device()
            
        # Record audio with proper resource management and memory control
        with sd.InputStream(
            samplerate=SAMPLE_RATE, 
            device=device_id,
            channels=1,
            dtype=np.float32,
            blocksize=SAMPLE_RATE // 10  # Smaller buffer for responsiveness
        ) as stream:
            chunk_count = 0
            last_memory_check = start_time
            
            while button.metadata.state and (time.time() - start_time) < max_recording_time:
                try:
                    current_time = time.time()
                    data, overflowed = stream.read(SAMPLE_RATE // 10)  # Read in smaller chunks
                    
                    if overflowed:
                        logger.warning("Audio buffer overflow detected")
                        
                    if data is not None and len(data) > 0:
                        frames.append(data)
                        chunk_count += 1
                        
                    # Memory management: periodic cleanup and monitoring
                    if current_time - last_memory_check > 10:  # Check every 10 seconds
                        memory_mb = len(frames) * data.nbytes / (1024 * 1024)
                        logger.debug(f"Recording memory usage: {memory_mb:.1f}MB, chunks: {chunk_count}")
                        last_memory_check = current_time
                        
                        # Prevent excessive memory usage
                        if memory_mb > 100:  # 100MB limit
                            logger.warning("Memory limit reached, stopping recording")
                            break
                        
                    # Prevent infinite recording
                    if chunk_count > 3000:  # ~5 minutes at current chunk size
                        logger.warning("Recording chunk limit reached, stopping")
                        break
                        
                except Exception as chunk_error:
                    logger.error(f"Error reading audio chunk: {chunk_error}")
                    break
                    
                # Brief sleep to prevent CPU overuse
                time.sleep(0.001)

    except Exception as e:
        logger.error(f"Recording error: {e}")
        # Create dummy file as fallback
        create_dummy_audio_file()
        return
    
    finally:
        # Always save whatever we recorded with proper cleanup
        recording_duration = time.time() - start_time
        
        if frames:
            try:
                audio_data = np.vstack(frames)
                save_audio_file(audio_data)
                logger.info(f"Recording completed: {len(frames)} chunks, {len(audio_data)} samples, {recording_duration:.1f}s")
                
                # Clear frames from memory immediately
                frames.clear()
                del audio_data
                
            except Exception as save_error:
                logger.error(f"Error saving recording: {save_error}")
                create_dummy_audio_file()
            finally:
                # Ensure memory cleanup
                frames.clear()
        else:
            logger.warning(f"No audio data recorded in {recording_duration:.1f}s")
            create_dummy_audio_file()


def save_audio_file(
    audio_data: np.ndarray, output_file_name: str = OUTPUT_FILE_NAME
) -> None:
    """
    Save the audio data to a file with validation and error recovery.

    Args:
        audio_data (np.ndarray): The audio data.
        output_file_name (str, optional): The output file name. Defaults to OUTPUT_FILE_NAME.
    """
    if not AUDIO_AVAILABLE or sf is None:
        logger.warning("Audio saving not available, creating dummy file")
        create_dummy_audio_file(output_file_name)
        return
        
    try:
        # Validate audio data
        if audio_data is None or len(audio_data) == 0:
            logger.warning("Empty audio data provided")
            create_dummy_audio_file(output_file_name)
            return
            
        # Check data shape and type
        if audio_data.ndim > 2:
            logger.warning(f"Unexpected audio data shape: {audio_data.shape}")
            audio_data = audio_data.flatten()
            
        logger.debug(f"Saving audio: shape={audio_data.shape}, dtype={audio_data.dtype}, size={audio_data.nbytes/1024/1024:.1f}MB")
        
        sf.write(
            file=output_file_name,
            data=audio_data,
            samplerate=SAMPLE_RATE,
            format="WAV",
            subtype="PCM_16",
        )
        
        # Verify file was saved successfully
        if os.path.exists(output_file_name) and os.path.getsize(output_file_name) > 0:
            logger.debug(f"Audio saved successfully to: {output_file_name} ({os.path.getsize(output_file_name)} bytes)")
        else:
            raise FileNotFoundError("File save verification failed")
            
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
        
        # Verify the file was created successfully
        if not os.path.exists(output_file_name):
            raise FileNotFoundError("Dummy file creation failed")
            
    except Exception as e:
        logger.error(f"Failed to create dummy audio file: {e}")
        # Try alternative location if main location fails
        try:
            alt_name = f"backup_{output_file_name}"
            with open(alt_name, 'w', encoding='utf-8') as f:
                f.write("DUMMY_AUDIO_FILE_FOR_TESTING")
            logger.info(f"Created backup demo file: {alt_name}")
        except Exception as alt_error:
            logger.critical(f"All dummy file creation attempts failed: {alt_error}")

def find_default_input_device() -> Optional[int]:
    """
    Find the default input device as fallback with enhanced validation.
    
    Returns:
        Optional[int]: Default input device ID if available.
    """
    if not AUDIO_AVAILABLE or sd is None:
        return None
        
    try:
        # Get default input device
        default_device = sd.default.device[0]  # Input device
        
        # Validate the device exists and is accessible
        devices = sd.query_devices()
        if 0 <= default_device < len(devices):
            device_info = devices[default_device]
            if device_info.get("max_input_channels", 0) > 0:
                logger.info(f"Using default input device: {default_device} ({device_info.get('name', 'Unknown')})")
                return default_device
            else:
                logger.warning(f"Default device {default_device} has no input channels")
        else:
            logger.error(f"Default device ID {default_device} is out of range")
            
    except Exception as e:
        logger.error(f"Error finding default input device: {e}")
        
    return None

def check_audio_file_exists() -> bool:
    """
    Check if the audio file exists and is readable with comprehensive validation.
    
    Returns:
        bool: True if file exists and is readable.
    """
    try:
        if not os.path.exists(OUTPUT_FILE_NAME):
            return False
            
        file_size = os.path.getsize(OUTPUT_FILE_NAME)
        if file_size == 0:
            logger.warning("Audio file exists but is empty")
            return False
            
        # Additional validation for very small files
        if file_size < 10:
            logger.warning(f"Audio file very small ({file_size} bytes), may be invalid")
            
        # Check file permissions
        if not os.access(OUTPUT_FILE_NAME, os.R_OK):
            logger.error("Audio file exists but is not readable")
            return False
            
        return True
        
    except Exception as e:
        logger.error(f"Error checking audio file: {e}")
        return False

def validate_audio_setup() -> Dict[str, Any]:
    """
    Validate audio setup and return system information.
    
    Returns:
        Dict containing audio system status and capabilities.
    """
    status = {
        "audio_available": AUDIO_AVAILABLE,
        "devices_found": 0,
        "blackhole_available": False,
        "default_device_available": False,
        "errors": []
    }
    
    try:
        if AUDIO_AVAILABLE and sd is not None:
            devices = sd.query_devices()
            status["devices_found"] = len(devices)
            
            # Check for BlackHole
            blackhole_id = find_blackhole_device_id()
            status["blackhole_available"] = blackhole_id is not None
            
            # Check default device
            default_id = find_default_input_device()
            status["default_device_available"] = default_id is not None
            
        else:
            status["errors"].append("Audio libraries not available")
            
    except Exception as e:
        status["errors"].append(f"Audio validation error: {e}")
        logger.error(f"Audio validation failed: {e}")
        
    return status
