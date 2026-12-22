# dsp-fft-analyzer
Real-time DSP audio oscilloscope and FFT spectrum analyzer featuring live peak frequency detection and switchable 4th-order Butterworth digital filters.
# Real-Time DSP Oscilloscope & FFT Spectrum Analyzer

A Python-based **Digital Signal Processing (DSP)** tool that captures live microphone audio and visualizes both the **time-domain waveform** and **Hanning-windowed FFT frequency spectrum**, complete with peak frequency detection and real-time Butterworth filtering.

## Features
- Real-time oscilloscope waveform and FFT spectrum visualization (`Matplotlib` + `sounddevice`)
- **Hanning Windowing** to minimize spectral leakage in FFT analysis
- Live **Peak Frequency (Hz)** detector
- Switchable **4th-order Butterworth digital filters** (`Low-Pass <3kHz`, `High-Pass >300Hz`, `Band-Pass 300Hz–3kHz`) implemented using Second-Order Sections (`sosfilt`) for numerical stability

## Tech Stack
- Python 3
- NumPy (FFT & windowing)
- SciPy (`scipy.signal` Butterworth filters)
- Matplotlib (real-time GUI & interactive controls)
- SoundDevice (low-latency audio capture)

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
