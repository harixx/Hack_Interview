from typing import Any, Dict, Optional
import threading
import time

import PySimpleGUI as sg
from loguru import logger

from src import audio, gpt_query
from src.button import OFF_IMAGE, ON_IMAGE

# Application state management
class AppState:
    def __init__(self):
        self.is_recording = False
        self.is_processing = False
        self.recording_thread: Optional[threading.Thread] = None
        
app_state = AppState()


def handle_events(window: sg.Window, event: str, values: Dict[str, Any]) -> None:
    """
    Handle the events with improved error handling and state management.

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
                recording_event(window)
            elif event in ("a", "A", "-ANALYZE_BUTTON-") and not app_state.is_processing:
                transcribe_event(window)

        # Handle input field events
        if event.startswith("Return:") or event.startswith("Escape:"):
            window["-ANALYZE_BUTTON-"].set_focus()

        # Handle long operation completions
        elif event == "-RECORDED-":
            handle_recording_complete(window)
        elif event == "-WHISPER-":
            handle_transcription_complete(window, values)
        elif event == "-QUICK_ANSWER-":
            handle_quick_answer_complete(window, values)
        elif event == "-FULL_ANSWER-":
            handle_full_answer_complete(window, values)
            
    except Exception as e:
        logger.error(f"Error handling event {event}: {e}")
        show_error_message(window, f"An error occurred: {str(e)}")


def recording_event(window: sg.Window) -> None:
    """
    Handle the recording event with proper state management.

    Args:
        window (sg.Window): The window element.
    """
    try:
        button = window["-RECORD_BUTTON-"]
        
        if not app_state.is_recording:
            # Start recording
            app_state.is_recording = True
            button.metadata.state = True
            button.update(image_data=ON_IMAGE)
            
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
