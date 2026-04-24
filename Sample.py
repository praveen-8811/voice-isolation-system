import os
import sys
import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt
import threading
import warnings
import torchaudio

from speechbrain.inference.separation import SepformerSeparation as separator

# Suppress Windows symlink warning
warnings.filterwarnings("ignore", message=".*symlinks on Windows.*")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# --- Configuration ---
SAMPLE_RATE = 16000
MODEL_SAMPLE_RATE = 8000
CHANNELS = 1
OUTPUT_FILE = "recorded_audio.wav"
MAX_FFT_SAMPLES = 500000

def record_audio(filename):
    print("\n🎤 Press ENTER to start recording...")
    input()
    print("✅ Recording started. Speak now...\n🔴 Press ENTER again to stop recording.")
    
    recording = []
    is_recording = True

    def stop_listener():
        nonlocal is_recording
        input()
        is_recording = False

    threading.Thread(target=stop_listener, daemon=True).start()

    def callback(indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        recording.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback):
        while is_recording:
            sd.sleep(100)

    if not recording:
        print("⚠️ No audio recorded.")
        sys.exit(1)

    audio_data = np.concatenate(recording, axis=0).astype(np.float32)
    sf.write(filename, audio_data, SAMPLE_RATE, subtype='PCM_16')
    print(f"\n🛑 Saved recording to: {filename}")
    return audio_data

def plot_fft(signal, rate, title="FFT Spectrum"):
    signal = signal.flatten()
    if len(signal) > MAX_FFT_SAMPLES:
        signal = signal[:MAX_FFT_SAMPLES]

    if len(signal) == 0:
        print(f"⚠️ Cannot plot FFT for empty signal: {title}")
        return

    freq = np.fft.rfftfreq(len(signal), d=1/rate)
    fft_mag = np.abs(np.fft.rfft(signal))

    plt.figure(figsize=(10, 4))
    plt.plot(freq, fft_mag)
    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.xlim(0, 4000)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def resample_audio(input_path, output_path, orig_sr=16000, target_sr=8000):
    waveform, sr = torchaudio.load(input_path)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    torchaudio.save(output_path, waveform, target_sr)
    return output_path

def separate_voices(audio_path):
    print("\n🔍 Separating voices using SepFormer (SpeechBrain)...")
    model = separator.from_hparams(
        source="speechbrain/sepformer-wsj02mix",
        savedir="sepformer_model",
        run_opts={"device": "cpu"}
    )

    resampled_path = "resampled_for_model.wav"
    resample_audio(audio_path, resampled_path, orig_sr=SAMPLE_RATE, target_sr=MODEL_SAMPLE_RATE)

    original_signal, _ = sf.read(audio_path)
    target_length = original_signal.shape[0]

    est_sources = model.separate_file(path=resampled_path)
    num_sources = est_sources.shape[2]
    print(f"🧠 Detected {num_sources} speaker(s) in the audio.")

    separated = []

    for i in range(num_sources):
        source_np = est_sources[0, :, i].numpy().astype(np.float32)

        scale = SAMPLE_RATE / MODEL_SAMPLE_RATE
        resampled_len = int(len(source_np) * scale)

        source_np = np.interp(
            np.linspace(0, len(source_np), resampled_len),
            np.arange(len(source_np)),
            source_np
        )

        if len(source_np) < target_length:
            source_np = np.pad(source_np, (0, target_length - len(source_np)))
        else:
            source_np = source_np[:target_length]

        source_np_2d = source_np.reshape(-1, 1)
        fname = f"speaker_{i}.wav"
        sf.write(fname, source_np_2d, SAMPLE_RATE, format='WAV', subtype='PCM_16')
        print(f"🎧 Saved: {fname}")
        separated.append((fname, source_np_2d))

    return separated

def find_loudest(separated):
    print("\n📈 RMS Amplitudes:")
    rms_values = []
    for path, signal in separated:
        rms = np.sqrt(np.mean(signal**2)) if signal.size > 0 else 0
        print(f"{path} → RMS Amplitude: {rms:.5f}")
        rms_values.append((path, rms))

    loudest = max(rms_values, key=lambda x: x[1])
    print(f"\n🏆 Loudest speaker: {loudest[0]} (RMS: {loudest[1]:.5f})")
    return loudest[0]

# 🚀 Main
if __name__ == "__main__":
    print("🎙️ Voice Separation with SepFormer (SpeechBrain)")
    audio_signal = record_audio(OUTPUT_FILE)
    plot_fft(audio_signal, SAMPLE_RATE, title="FFT of Mixed Audio")
    
    speakers = separate_voices(OUTPUT_FILE)

    for path, signal in speakers:
        plot_fft(signal, SAMPLE_RATE, title=f"FFT of {path}")

    loudest_file = find_loudest(speakers)
    print(f"\n✅ Process complete. Loudest voice saved as: {loudest_file}")
