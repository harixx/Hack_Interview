
import streamlit as st
import os
import time
from typing import Optional
from loguru import logger

from src.gpt_query import transcribe_audio, generate_answer
from src.audio import create_dummy_audio_file, check_audio_file_exists
from src.config import DEFAULT_MODEL, DEFAULT_POSITION, MODELS, OUTPUT_FILE_NAME

# Configure Streamlit page
st.set_page_config(
    page_title="Interview Assistant",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'recording_state' not in st.session_state:
    st.session_state.recording_state = False
if 'audio_file_ready' not in st.session_state:
    st.session_state.audio_file_ready = False
if 'transcript' not in st.session_state:
    st.session_state.transcript = ""
if 'short_answer' not in st.session_state:
    st.session_state.short_answer = ""
if 'full_answer' not in st.session_state:
    st.session_state.full_answer = ""

def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🎤 Interview Assistant")
    st.markdown("*Practice your interview skills with AI-powered assistance*")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        selected_model = st.selectbox(
            "AI Model",
            options=MODELS,
            index=MODELS.index(DEFAULT_MODEL),
            help="Select the OpenAI model for generating responses"
        )
        
        # Position input
        position = st.text_input(
            "Position",
            value=DEFAULT_POSITION,
            help="Enter the position you're interviewing for"
        )
        
        st.markdown("---")
        st.markdown("""
        ### 📋 Instructions
        1. **Record/Upload**: Simulate recording or upload audio
        2. **Analyze**: Generate transcription and answers
        3. **Review**: See both quick and detailed responses
        """)

    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🎙️ Audio Input")
        
        # Recording simulation (since we can't actually record in browser)
        if st.button("🎤 Simulate Recording", type="primary", use_container_width=True):
            with st.spinner("Simulating audio recording..."):
                time.sleep(2)  # Simulate recording time
                create_dummy_audio_file()
                st.session_state.audio_file_ready = True
                st.success("✅ Audio recorded successfully!")
        
        # File upload option
        uploaded_file = st.file_uploader(
            "Or upload an audio file",
            type=['wav', 'mp3', 'm4a', 'ogg'],
            help="Upload an audio file with your interview question"
        )
        
        if uploaded_file is not None:
            # Save uploaded file
            with open(OUTPUT_FILE_NAME, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state.audio_file_ready = True
            st.success("✅ Audio file uploaded!")
        
        # Analysis button
        if st.session_state.audio_file_ready:
            if st.button("🔍 Analyze Audio", type="secondary", use_container_width=True):
                analyze_audio(selected_model, position)
    
    with col2:
        st.subheader("📝 Results")
        
        # Display results in tabs
        tab1, tab2, tab3 = st.tabs(["🎯 Question", "⚡ Quick Answer", "📄 Full Answer"])
        
        with tab1:
            if st.session_state.transcript:
                st.info(st.session_state.transcript)
            else:
                st.write("*No question transcribed yet. Record or upload audio first.*")
        
        with tab2:
            if st.session_state.short_answer:
                st.success(st.session_state.short_answer)
            else:
                st.write("*No quick answer generated yet.*")
        
        with tab3:
            if st.session_state.full_answer:
                st.success(st.session_state.full_answer)
            else:
                st.write("*No detailed answer generated yet.*")

def analyze_audio(model: str, position: str):
    """Analyze the audio file and generate responses."""
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Transcription
        status_text.text("🎧 Transcribing audio...")
        progress_bar.progress(25)
        
        transcript = transcribe_audio(OUTPUT_FILE_NAME)
        st.session_state.transcript = transcript
        
        # Step 2: Generate short answer
        status_text.text("⚡ Generating quick answer...")
        progress_bar.progress(50)
        
        short_answer = generate_answer(
            transcript=transcript,
            short_answer=True,
            model=model,
            position=position
        )
        st.session_state.short_answer = short_answer
        
        # Step 3: Generate full answer
        status_text.text("📄 Generating detailed answer...")
        progress_bar.progress(75)
        
        full_answer = generate_answer(
            transcript=transcript,
            short_answer=False,
            model=model,
            position=position
        )
        st.session_state.full_answer = full_answer
        
        # Complete
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        
        # Clear progress after a moment
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()
        
        st.rerun()
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        st.error(f"Analysis failed: {str(e)}")
        progress_bar.empty()
        status_text.empty()

if __name__ == "__main__":
    main()
