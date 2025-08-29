# Overview

Hack Interview is a proof-of-concept desktop application that assists users during job interviews by providing real-time audio transcription and AI-generated responses. The application captures audio from interview questions, transcribes them using OpenAI's Whisper API, and generates contextual answers using GPT models. Built as a cross-platform Python GUI application, it demonstrates the integration of voice recognition and generative AI technologies for interview preparation and assistance.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **GUI Framework**: PySimpleGUI for cross-platform desktop interface
- **Event-Driven Design**: Main event loop handles user interactions (recording, transcription, analysis)
- **Real-Time Updates**: Threaded operations for non-blocking audio processing and API calls
- **Custom Components**: Toggle buttons with visual state indicators for recording controls

## Audio Processing System
- **Multi-Device Support**: Automatic detection of BlackHole virtual audio device on macOS for system audio capture
- **Fallback Mechanism**: Microphone input when BlackHole is unavailable
- **Real-Time Recording**: Continuous audio stream capture with buffer overflow handling
- **Format Standardization**: 48kHz sample rate with WAV file output for consistency

## AI Integration Layer
- **Speech-to-Text**: OpenAI Whisper API for audio transcription
- **Response Generation**: OpenAI GPT models (4o-mini, 4o, 4-turbo, 3.5-turbo) for answer generation
- **Context-Aware Prompting**: Dynamic system prompts based on job position and answer length preferences
- **Temperature Control**: Configurable creativity levels for response generation

## Configuration Management
- **Environment Variables**: API keys stored in .env files for security
- **Runtime Configuration**: User-selectable AI models and job positions
- **Default Settings**: Predefined optimal configurations for immediate use

## Error Handling and Logging
- **Structured Logging**: Loguru integration for comprehensive debugging and monitoring
- **Graceful Degradation**: Fallback mechanisms for device detection failures
- **Exception Management**: Comprehensive error handling for API failures and audio issues

# External Dependencies

## Core AI Services
- **OpenAI API**: Whisper for speech transcription and GPT models for text generation
- **API Authentication**: Requires valid OpenAI API key for all AI operations

## Audio Processing
- **BlackHole (macOS)**: Virtual audio driver for capturing system audio output
- **SoundDevice**: Python library for cross-platform audio I/O operations
- **SoundFile**: Audio file reading/writing capabilities
- **NumPy**: Numerical processing for audio data manipulation

## Development Framework
- **PySimpleGUI**: Cross-platform GUI framework for desktop application interface
- **Python-dotenv**: Environment variable management for secure API key storage
- **Loguru**: Advanced logging system for application monitoring and debugging

## System Requirements
- **Python 3.10+**: Core runtime environment
- **Cross-Platform Support**: Windows, macOS, and Linux compatibility
- **Audio Hardware**: Microphone input or virtual audio routing capabilities