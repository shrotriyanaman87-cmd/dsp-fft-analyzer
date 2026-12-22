import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import RadioButtons

# --- Audio & DSP Configuration ---
SAMPLE_RATE = 44100        # 44.1 kHz sampling frequency
CHUNK_SIZE = 2048          # Samples per frame (~46 ms)
LOW_CUT = 300.0            # High-pass / Band-pass lower cutoff (Hz)
HIGH_CUT = 3000.0          # Low-pass / Band-pass upper cutoff (Hz)

# Shared state
latest_samples = np.zeros(CHUNK_SIZE, dtype=np.float32)
filter_mode = 'None'

# Pre-design 4th-order Butterworth SOS filters (stable for real-time DSP)
sos_lp = butter(4, HIGH_CUT, btype='lowpass', fs=SAMPLE_RATE, output='sos')
sos_hp = butter(4, LOW_CUT, btype='highpass', fs=SAMPLE_RATE, output='sos')
sos_bp = butter(4, [LOW_CUT, HIGH_CUT], btype='bandpass', fs=SAMPLE_RATE, output='sos')

def audio_callback(indata, frames, time_info, status):
    global latest_samples
    if status:
        print(status)
    latest_samples = indata[:, 0].copy()

def apply_filter(samples, mode):
    if mode == 'Low-Pass (<3kHz)':
        return sosfilt(sos_lp, samples)
    elif mode == 'High-Pass (>300Hz)':
        return sosfilt(sos_hp, samples)
    elif mode == 'Band-Pass (300-3k)':
        return sosfilt(sos_bp, samples)
    return samples

# --- Setup Dark-Mode Oscilloscope UI ---
plt.style.use('dark_background')
fig = plt.figure(figsize=(11, 6.5))
fig.canvas.manager.set_window_title('Real-Time DSP Oscilloscope & FFT Analyzer')

gs = fig.add_gridspec(2, 2, width_ratios=[4.2, 1], height_ratios=[1, 1], hspace=0.38, wspace=0.18)
ax_wave = fig.add_subplot(gs[0, 0])
ax_fft = fig.add_subplot(gs[1, 0])
ax_ctrl = fig.add_subplot(gs[:, 1])

# Time-Domain Waveform Plot
x_time = np.linspace(0, (CHUNK_SIZE / SAMPLE_RATE) * 1000, CHUNK_SIZE)  # ms
line_wave, = ax_wave.plot(x_time, np.zeros(CHUNK_SIZE), color='#38bdf8', lw=1.2)
ax_wave.set_title('Time-Domain Waveform (Oscilloscope)', color='#f8fafc', fontsize=12)
ax_wave.set_xlabel('Time (ms)')
ax_wave.set_ylabel('Amplitude')
ax_wave.set_xlim(0, x_time[-1])
ax_wave.set_ylim(-0.6, 0.6)
ax_wave.grid(True, alpha=0.2)

# Frequency-Domain FFT Plot
freqs = np.fft.rfftfreq(CHUNK_SIZE, d=1.0 / SAMPLE_RATE)
line_fft, = ax_fft.plot(freqs, np.zeros(len(freqs)), color='#4ade80', lw=1.3)
peak_text = ax_fft.text(
    0.98, 0.88, 'Peak: -- Hz',
    transform=ax_fft.transAxes, ha='right',
    color='#fbbf24', fontsize=10, fontweight='bold',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#0f172a', edgecolor='#fbbf24', alpha=0.8)
)
ax_fft.set_title('Frequency-Domain FFT Spectrum (Hanning Window)', color='#f8fafc', fontsize=12)
ax_fft.set_xlabel('Frequency (Hz)')
ax_fft.set_ylabel('Magnitude (dB-like)')
ax_fft.set_xlim(20, 5000)
ax_fft.set_ylim(0, 120)
ax_fft.grid(True, alpha=0.2)

# Filter Radio Buttons Panel
ax_ctrl.set_facecolor('#1e293b')
ax_ctrl.set_title('Digital Filter\n(4th-Order Butterworth)', color='#f8fafc', fontsize=10, pad=10)
radio = RadioButtons(
    ax_ctrl,
    ('None', 'Low-Pass (<3kHz)', 'High-Pass (>300Hz)', 'Band-Pass (300-3k)'),
    activecolor='#38bdf8'
)
for label in radio.labels:
    label.set_color('#f8fafc')
    label.set_fontsize(9)

def on_filter_change(label):
    global filter_mode
    filter_mode = label

radio.on_clicked(on_filter_change)

# Precompute Hanning Window
hanning = np.hanning(CHUNK_SIZE)

def update(frame):
    filtered = apply_filter(latest_samples, filter_mode)
    line_wave.set_ydata(filtered)

    # Apply Hanning window & compute FFT
    windowed = filtered * hanning
    fft_mag = np.abs(np.fft.rfft(windowed))

    # Peak frequency detection (ignore DC component < 20 Hz)
    valid_mask = freqs >= 20
    valid_freqs = freqs[valid_mask]
    valid_mag = fft_mag[valid_mask]
    peak_idx = np.argmax(valid_mag)
    peak_freq = valid_freqs[peak_idx]
    peak_val = valid_mag[peak_idx]

    line_fft.set_ydata(fft_mag)
    if peak_val > 1.5:
        peak_text.set_text(f'Peak: {peak_freq:.1f} Hz')
    else:
        peak_text.set_text('Peak: -- Hz (Quiet)')

    return line_wave, line_fft, peak_text

# --- Start Live Audio Stream ---
try:
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=CHUNK_SIZE, callback=audio_callback):
        ani = FuncAnimation(fig, update, interval=25, blit=False, cache_frame_data=False)
        plt.show()
except Exception as e:
    print(f"Audio stream error: {e}")
    print("Check that your microphone is connected and allowed in Windows Privacy Settings.")