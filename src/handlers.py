from typing import Any, Dict, Optional
import threading
import time
import os

import PySimpleGUI as sg
from loguru import logger

from src import audio, gpt_query
from src.button import OFF_IMAGE, ON_IMAGE
from src.config import OUTPUT_FILE_NAME

# Application state management with thread safety
class AppState:
    def __init__(self):
        self.is_recording = False
        self.is_processing = False
        self.recording_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._operation_count = 0
        
    def can_start_recording(self) -> bool:
        """Check if recording can be started (thread-safe)"""
        with self._lock:
            return not self.is_recording and not self.is_processing
            
    def can_start_processing(self) -> bool:
        """Check if processing can be started (thread-safe)"""
        with self._lock:
            return not self.is_processing and not self.is_recording
            
    def set_recording(self, state: bool) -> bool:
        """Set recording state (thread-safe)"""
        with self._lock:
            if state and (self.is_recording or self.is_processing):
                return False
            self.is_recording = state
            return True
            
    def set_processing(self, state: bool) -> bool:
        """Set processing state (thread-safe)"""
        with self._lock:
            if state and (self.is_processing or self.is_recording):
                return False
            self.is_processing = state
            return True
            
    def increment_operation(self) -> int:
        """Increment operation counter for cleanup tracking"""
        with self._lock:
            self._operation_count += 1
            return self._operation_count
        
app_state = AppState()


def handle_events(window: sg.Window, event: str, values: Dict[str, Any]) -> None:
    """
    Handle events with comprehensive error handling, state management, and user feedback.

    Args:
        window (sg.Window): The window element.
        event (str): The event.
        values (Dict[str, Any]): The values of the window.
    """
    try:
        # Handle keyboard shortcuts only when not focused on input
        focused_element = window.find_element_with_focus()
        input_focused = focused_element and focused_element.Key == "-POSITION_INPUT-"
        
        if not input_focused:
            if event in ("r", "R", "-RECORD_BUTTON-"):
                if not recording_event(window):
                    show_user_message(window, "Please wait - another operation is in progress", "info")
            elif event in ("a", "A", "-ANALYZE_BUTTON-"):
                if not transcribe_event(window):
                    show_user_message(window, "Please wait - recording or analysis in progress", "info")

        # Handle input field events with improved focus management
        if event.startswith("Return:") or event.startswith("Escape:"):
            try:
                window["-ANALYZE_BUTTON-"].set_focus()
            except Exception:
                pass  # Ignore focus errors

        # Handle long operation completions with error recovery
        elif event == "-RECORDED-":
            handle_recording_complete(window)
        elif event == "-WHISPER-":
            handle_transcription_complete(window, values)
        elif event == "-QUICK_ANSWER-":
            handle_quick_answer_complete(window, values)
        elif event == "-FULL_ANSWER-":
            handle_full_answer_complete(window, values)
        elif event == "-CLEANUP-":
            handle_cleanup_complete(window)
            
        # Periodic cleanup to manage resources
        if app_state.increment_operation() % 10 == 0:
            threading.Thread(target=cleanup_old_files, daemon=True).start()
            
    except Exception as e:
        logger.error(f"Critical error handling event {event}: {e}")
        show_user_message(window, "An unexpected error occurred. Please try again.", "error")
        # Reset states on critical error
        app_state.set_recording(False)
        app_state.set_processing(False)
        reset_ui_state(window)


def recording_event(window: sg.Window) -> bool:
    """
    Handle recording event with thread-safe state management and improved user feedback.

    Args:
        window (sg.Window): The window element.
        
    Returns:
        bool: True if operation was started successfully, False if blocked.
    """
    try:
        button = window["-RECORD_BUTTON-"]
        
        if not app_state.is_recording:
            # Check if we can start recording
            if not app_state.set_recording(True):
                return False
                
            # Update UI immediately for better responsiveness
            button.metadata.state = True
            button.update(image_data=ON_IMAGE)
            window.refresh()  # Force immediate UI update
            
            # Show user feedback
            show_user_message(window, "🎤 Recording started - press R again to stop", "info")
            
            # Update UI to show recording state
            window["-TRANSCRIBED_TEXT-"].update("🎤 Recording... Press 'R' again to stop")
            window["-QUICK_ANSWER-"].update("")
            window["-FULL_ANSWER-"].update("")
            
            # Start recording in background
            window.perform_long_operation(lambda: audio.record(button), "-RECORDED-")
            
        else:
            # Stop recording
            app_state.is_recording = False
            button.metadata.state = False
            button.update(image_data=OFF_IMAGE)
            window["-TRANSCRIBED_TEXT-"].update("🛑 Recording stopped. Press 'A' to analyze.")
            
    except Exception as e:
        logger.error(f"Error in recording event: {e}")
        show_error_message(window, "Failed to start/stop recording")


def transcribe_event(window: sg.Window) -> None:
    """
    Handle the transcribe event with validation and error handling.

    Args:
        window (sg.Window): The window element.
    """
    try:
        if app_state.is_processing:
            show_error_message(window, "Please wait for current operation to complete")
            return
            
        if app_state.is_recording:
            show_error_message(window, "Please stop recording first")
            return
            
        # Validate audio file exists
        if not audio.check_audio_file_exists():
            show_error_message(window, "No audio file found. Please record first.")
            return
            
        app_state.is_processing = True
        window["-TRANSCRIBED_TEXT-"].update("🔄 Transcribing audio...")
        window["-QUICK_ANSWER-"].update("⏳ Waiting for transcription...")
        window["-FULL_ANSWER-"].update("⏳ Waiting for transcription...")
        
        # Disable buttons during processing
        window["-ANALYZE_BUTTON-"].update(disabled=True)
        window["-RECORD_BUTTON-"].update(disabled=True)
        
        window.perform_long_operation(gpt_query.transcribe_audio, "-WHISPER-")
        
    except Exception as e:
        logger.error(f"Error in transcribe event: {e}")
        app_state.is_processing = False
        show_error_message(window, "Failed to start transcription")
        enable_buttons(window)


def handle_recording_complete(window: sg.Window) -> None:
    """Handle completion of recording operation."""
    try:
        window["-TRANSCRIBED_TEXT-"].update("✅ Recording complete. Press 'A' to analyze.")
        logger.debug("Recording completed successfully")
    except Exception as e:
        logger.error(f"Error handling recording completion: {e}")

def handle_transcription_complete(window: sg.Window, values: Dict[str, Any]) -> None:
    """Handle completion of transcription with answer generation."""
    try:
        # Get and validate transcript
        audio_transcript = values.get("-WHISPER-", "")
        if not audio_transcript.strip():
            show_error_message(window, "Transcription failed or empty")
            app_state.is_processing = False
            enable_buttons(window)
            return
            
        # Update transcript display
        window["-TRANSCRIBED_TEXT-"].update(f"📝 {audio_transcript}")
        
        # Get and validate model and position
        model = values.get("-MODEL_COMBO-", "gpt-4o-mini")
        position = values.get("-POSITION_INPUT-", "Python Developer").strip()
        
        if not position:
            position = "Software Developer"
            
        # Generate answers in sequence
        logger.debug("Generating quick answer...")
        window["-QUICK_ANSWER-"].update("🔄 Generating concise answer...")
        
        window.perform_long_operation(
            lambda: gpt_query.generate_answer(
                audio_transcript, True, 0.3, model, position
            ),
            "-QUICK_ANSWER-"
        )
        
    except Exception as e:
        logger.error(f"Error handling transcription completion: {e}")
        show_error_message(window, "Failed to process transcription")
        app_state.is_processing = False
        enable_buttons(window)

def handle_quick_answer_complete(window: sg.Window, values: Dict[str, Any]) -> None:
    """Handle completion of quick answer generation."""
    try:
        quick_answer = values.get("-QUICK_ANSWER-", "")
        window["-QUICK_ANSWER-"].update(f"💡 {quick_answer}")
        
        # Now generate full answer
        window["-FULL_ANSWER-"].update("🔄 Generating detailed answer...")
        
        # Get original transcript and settings
        transcript = window["-TRANSCRIBED_TEXT-"].get().replace("📝 ", "")
        model = window["-MODEL_COMBO-"].get()
        position = window["-POSITION_INPUT-"].get().strip() or "Software Developer"
        
        window.perform_long_operation(
            lambda: gpt_query.generate_answer(
                transcript, False, 0.7, model, position
            ),
            "-FULL_ANSWER-"
        )
        
    except Exception as e:
        logger.error(f"Error handling quick answer completion: {e}")
        show_error_message(window, "Failed to generate quick answer")

def handle_full_answer_complete(window: sg.Window, values: Dict[str, Any]) -> None:
    """Handle completion of full answer generation."""
    try:
        full_answer = values.get("-FULL_ANSWER-", "")
        window["-FULL_ANSWER-"].update(f"📄 {full_answer}")
        
        # Re-enable controls
        app_state.is_processing = False
        enable_buttons(window)
        
        logger.debug("All answer generation completed successfully")
        
    except Exception as e:
        logger.error(f"Error handling full answer completion: {e}")
        app_state.is_processing = False
        enable_buttons(window)

def show_error_message(window: sg.Window, message: str) -> None:
    """Show user-friendly error message."""
    window["-TRANSCRIBED_TEXT-"].update(f"❌ Error: {message}")
    logger.error(message)

def enable_buttons(window: sg.Window) -> None:
    """Re-enable all buttons after operations complete."""
    try:
        window["-ANALYZE_BUTTON-"].update(disabled=False)
        window["-RECORD_BUTTON-"].update(disabled=False)
    except Exception as e:
        logger.error(f"Error enabling buttons: {e}")

def show_user_message(window: sg.Window, message: str, msg_type: str = "info") -> None:
    """
    Show user-friendly message with appropriate icon and formatting.
    
    Args:
        window (sg.Window): The window element.
        message (str): The message to display.
        msg_type (str): Type of message - 'info', 'warning', 'error', 'success'.
    """
    try:
        icons = {
            "info": "ℹ️",
            "warning": "⚠️", 
            "error": "❌",
            "success": "✅"
        }
        icon = icons.get(msg_type, "ℹ️")
        window["-TRANSCRIBED_TEXT-"].update(f"{icon} {message}")
        
        if msg_type == "error":
            logger.error(message)
        elif msg_type == "warning":
            logger.warning(message)
        else:
            logger.info(message)
            
    except Exception as e:
        logger.error(f"Error showing user message: {e}")

def reset_ui_state(window: sg.Window) -> None:
    """
    Reset UI to initial state after errors.
    
    Args:
        window (sg.Window): The window element.
    """
    try:
        # Reset button states
        button = window["-RECORD_BUTTON-"]
        button.metadata.state = False
        button.update(image_data=OFF_IMAGE)
        
        # Clear all text areas
        window["-TRANSCRIBED_TEXT-"].update("Ready to record interview questions...")
        window["-QUICK_ANSWER-"].update("")
        window["-FULL_ANSWER-"].update("")
        
        # Re-enable buttons
        enable_buttons(window)
        
    except Exception as e:
        logger.error(f"Error resetting UI state: {e}")

def handle_cleanup_complete(window: sg.Window) -> None:
    """
    Handle completion of cleanup operations.
    
    Args:
        window (sg.Window): The window element.
    """
    logger.debug("Cleanup operation completed")

def cleanup_old_files() -> None:
    """
    Clean up old audio files to manage disk space.
    """
    try:
        import glob
        import time
        
        # Find old recording files (older than 1 hour)
        pattern = "record*.wav"
        current_time = time.time()
        
        for file_path in glob.glob(pattern):
            try:
                if os.path.exists(file_path):
                    file_age = current_time - os.path.getmtime(file_path)
                    # Delete files older than 1 hour
                    if file_age > 3600:  
                        os.remove(file_path)
                        logger.debug(f"Cleaned up old file: {file_path}")
            except Exception as file_error:
                logger.warning(f"Could not clean up file {file_path}: {file_error}")
                
    except Exception as e:
        logger.error(f"Error during file cleanup: {e}")

def stop_recording_safety(window: sg.Window, reason: str = "Safety timeout") -> None:
    """
    Safety function to stop recording after timeout.
    
    Args:
        window (sg.Window): The window element.
        reason (str): Reason for stopping.
    """
    try:
        if app_state.is_recording:
            logger.warning(f"Auto-stopping recording: {reason}")
            app_state.set_recording(False)
            
            button = window["-RECORD_BUTTON-"]
            button.metadata.state = False
            button.update(image_data=OFF_IMAGE)
            
            show_user_message(window, f"Recording stopped: {reason}", "warning")
            
    except Exception as e:
        logger.error(f"Error in safety stop: {e}")
