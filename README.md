# Voice Isolation System

A Python-based voice separation and isolation tool using `SpeechBrain` and the `SepFormer` model. This application records mixed audio from a microphone, separates the overlapping voices into distinct tracks, analyzes their Fast Fourier Transform (FFT) spectrum, and identifies the loudest speaker based on RMS amplitude.

## Features

- **Live Audio Recording**: Record overlapping voices directly from your microphone.
- **Voice Separation**: Utilizes the powerful `SepFormer` model (`speechbrain/sepformer-wsj02mix`) to separate mixed audio into individual speaker tracks.
- **FFT Visualization**: Plots the Fast Fourier Transform (FFT) spectrum of both the original mixed audio and the separated tracks.
- **Loudest Speaker Detection**: Automatically identifies the loudest speaker by calculating the Root Mean Square (RMS) amplitude of each separated track.
- **Auto-Resampling**: Automatically handles sample rate conversions required by the SepFormer model.

## Prerequisites

- Python 3.8 or higher
- System microphone for live recording

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd "voice isolation system"
   ```

2. **(Optional but recommended) Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   *Note: If you encounter issues with PyTorch on your specific OS/hardware, you might need to install it manually following the instructions on the [PyTorch website](https://pytorch.org/).*

## Usage

Run the main script:

```bash
python Sample.py
```

### Workflow

1. The script will prompt you to press ENTER to start recording.
2. Speak into the microphone (multiple people speaking simultaneously works best).
3. Press ENTER again to stop recording.
4. The script will save the mixed audio as `recorded_audio.wav` and display its FFT spectrum.
5. It will then download/load the SepFormer model and process the audio to separate the voices.
6. The separated voices will be saved as `speaker_0.wav`, `speaker_1.wav`, etc., and their individual FFT spectrums will be displayed.
7. Finally, it will calculate and print the RMS amplitude for each track and identify the loudest speaker.

## Structure

- `Sample.py`: The main script containing recording, FFT analysis, and separation logic.
- `requirements.txt`: Python dependencies required for the project.
- `sepformer_model/`: Directory where the SpeechBrain model will be downloaded and cached (ignored by git).
- `.gitignore`: Ensures compiled files, audio outputs, and cached models are not committed.

## Acknowledgements

- Built using [SpeechBrain](https://speechbrain.github.io/)
- Model used: [sepformer-wsj02mix](https://huggingface.co/speechbrain/sepformer-wsj02mix)
