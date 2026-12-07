"""
FOURIER ANALYSIS OF VOICE SIGNAL
=================================
This program records your voice, then analyzes it using:
  1. Fourier Series (for periodic signals)
  2. Fourier Transform / DFT (for non-periodic signals)

All Fourier computations are done FROM SCRATCH using loops and basic math.
No built-in FFT functions are used.

Author: [Your Name]
Date: [Today's Date]
"""

# ============================================================
# IMPORTS
# ============================================================
import numpy as np              # For arrays and math operations
import matplotlib.pyplot as plt # For plotting
from scipy.io import wavfile    # Only used to READ the wav file
import sounddevice as sd        # For recording voice from microphone
import os                       # For file operations

# ============================================================
# STEP 1: RECORD YOUR VOICE
# ============================================================
def record_voice(filename="voice.wav", duration=4, sample_rate=44100):
    """
    Records your voice from the microphone and saves it as a .wav file.
    
    Parameters:
        filename: name of the output file
        duration: how many seconds to record (3 to 5 seconds)
        sample_rate: audio quality (44100 Hz is CD quality)
    """
    print("=" * 50)
    print("VOICE RECORDING")
    print("=" * 50)
    print(f"Get ready! Recording for {duration} seconds...")
    print("Speak clearly into your microphone.")
    print("Recording starts in 2 seconds...")
    
    # Wait a moment so the user can prepare
    import time
    time.sleep(2)
    
    print(">>> RECORDING NOW <<<")
    
    # Record audio: mono (1 channel), float32 format
    # sd.rec returns a numpy array of the recorded sound
    recording = sd.rec(
        int(duration * sample_rate),  # total number of samples
        samplerate=sample_rate,       # samples per second
        channels=1,                   # mono = 1 channel
        dtype='float32'               # floating point values
    )
    
    # Wait until recording is finished
    sd.wait()
    
    print(">>> RECORDING COMPLETE <<<")
    
    # Save the recording as a .wav file
    # Convert float32 to int16 for standard wav format
    audio_int16 = np.int16(recording * 32767)
    wavfile.write(filename, sample_rate, audio_int16)
    
    print(f"Saved recording as '{filename}'")
    print(f"Duration: {duration} seconds")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Total samples: {len(recording)}")
    print("=" * 50)
    
    return recording.flatten()  # Return as 1D array


# ============================================================
# STEP 2: LOAD AND PREPARE THE AUDIO
# ============================================================
def load_audio(filename="voice.wav"):
    """
    Reads the wav file and prepares it for analysis:
      - Converts to mono (if stereo)
      - Normalizes values to range [-1, 1]
      - Takes a 1-second segment
      - Reduces to ~4000 samples (so loops run fast)
    
    Returns:
        signal: the processed 1D numpy array (~4000 samples)
        fs: the effective sample rate (about 4000 Hz)
    """
    print(f"\nLoading '{filename}'...")
    
    # Read the wav file using scipy
    # fs = sample rate (samples per second)
    # data = the audio data as numpy array
    fs_original, data = wavfile.read(filename)
    
    print(f"Original sample rate: {fs_original} Hz")
    print(f"Original number of samples: {len(data)}")
    
    # Convert to mono if the file is stereo (has 2 columns)
    if len(data.shape) > 1:
        # Average the channels to get mono
        data = np.mean(data, axis=1)
        print("Converted to mono.")
    
    # Convert to float and normalize to [-1, 1]
    # This makes the math simpler and consistent
    signal = data.astype(np.float64)
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val  # Divide by max to normalize
    
    # Take only the first 1 second of audio
    # (We use 1 second so the period T = 1 second for Fourier Series)
    num_samples_1sec = fs_original  # 1 second worth of samples
    signal = signal[:num_samples_1sec]
    
    # Reduce the number of samples to about 4000
    # This makes the loops run fast enough for a student project
    # We do this by picking every Nth sample (downsampling)
    target_samples = 4000
    step = len(signal) // target_samples  # How many samples to skip
    signal = signal[::step]               # Pick every 'step'-th sample
    signal = signal[:target_samples]      # Trim to exactly 4000
    
    # The new effective sample rate
    fs = target_samples  # ~4000 samples in 1 second = 4000 Hz
    
    print(f"Processed signal: {len(signal)} samples")
    print(f"Effective sample rate: {fs} Hz")
    print(f"Signal range: [{signal.min():.3f}, {signal.max():.3f}]")
    
    return signal, fs


# ============================================================
# STEP 3: FOURIER SERIES (Periodic Case)
# ============================================================
def fourier_series(signal, fs, num_harmonics=500):
    """
    Computes the Fourier Series coefficients for the signal.
    We treat the 1-second recording as ONE PERIOD (T = 1 second).
    
    EQUATIONS:
      a0 = (1/T) * integral of x(t) dt       [DC component / average]
      an = (2/T) * integral of x(t)*cos(2*pi*n*t/T) dt  [cosine coefficients]
      bn = (2/T) * integral of x(t)*sin(2*pi*n*t/T) dt  [sine coefficients]
    
    Since T = 1 second and we have N samples:
      - dt = T/N = 1/N (time between samples)
      - The integral becomes a SUM: integral ≈ sum * dt
    
    Parameters:
        signal: the audio signal (1D array)
        fs: sample rate (samples per second)
        num_harmonics: how many harmonics to compute (n = 1, 2, ..., num_harmonics)
    
    Returns:
        a0: the DC component (average value)
        an_array: array of cosine coefficients (length = num_harmonics)
        bn_array: array of sine coefficients (length = num_harmonics)
    """
    N = len(signal)        # Number of samples
    T = 1.0                # Period = 1 second (by design)
    dt = T / N             # Time step between samples
    
    # Time values for each sample: t = 0, dt, 2*dt, ..., (N-1)*dt
    t = np.arange(N) * dt  # Array of time values
    
    print(f"\nComputing Fourier Series ({num_harmonics} harmonics)...")
    print("This may take a few seconds (loops are slow but educational!)")
    
    # --------------------------------------------------------
    # Compute a0: the average value of the signal
    # a0 = (1/T) * sum(x(t) * dt)
    # --------------------------------------------------------
    a0 = 0.0
    for i in range(N):
        a0 = a0 + signal[i] * dt
    a0 = a0 / T  # Divide by T (which is 1, so a0 is just the average)
    
    # --------------------------------------------------------
    # Compute an and bn for each harmonic n = 1, 2, ..., num_harmonics
    # an = (2/T) * sum(x(t) * cos(2*pi*n*t/T) * dt)
    # bn = (2/T) * sum(x(t) * sin(2*pi*n*t/T) * dt)
    # --------------------------------------------------------
    an_array = np.zeros(num_harmonics)  # Store cosine coefficients
    bn_array = np.zeros(num_harmonics)  # Store sine coefficients
    
    for n in range(1, num_harmonics + 1):
        an = 0.0
        bn = 0.0
        
        for i in range(N):
            # The argument of cos/sin: 2*pi*n*t/T
            # Since T = 1, this simplifies to: 2*pi*n*t[i]
            angle = 2 * np.pi * n * t[i] / T
            
            # Add to the sum: x(t) * cos(angle) * dt
            an = an + signal[i] * np.cos(angle) * dt
            # Add to the sum: x(t) * sin(angle) * dt
            bn = bn + signal[i] * np.sin(angle) * dt
        
        # Multiply by 2/T to get the final coefficient
        an_array[n - 1] = (2.0 / T) * an
        bn_array[n - 1] = (2.0 / T) * bn
        
        # Print progress every 100 harmonics
        if n % 100 == 0:
            print(f"  Harmonic {n}/{num_harmonics} done")
    
    print("Fourier Series computation complete!")
    
    return a0, an_array, bn_array


def reconstruct_signal_fs(t, a0, an_array, bn_array, T=1.0):
    """
    Rebuilds the signal from Fourier Series coefficients.
    
    EQUATION:
      x(t) = a0 + sum_{n=1}^{N} [an*cos(2*pi*n*t/T) + bn*sin(2*pi*n*t/T)]
    
    Parameters:
        t: array of time values where we want to evaluate the signal
        a0: DC component
        an_array: cosine coefficients
        bn_array: sine coefficients
        T: the period
    
    Returns:
        reconstructed: the rebuilt signal at times t
    """
    num_harmonics = len(an_array)
    reconstructed = np.zeros(len(t))
    
    # Start with the DC component
    reconstructed = reconstructed + a0
    
    # Add each harmonic one by one
    for n in range(1, num_harmonics + 1):
        angle = 2 * np.pi * n * t / T
        # x(t) += an * cos(angle) + bn * sin(angle)
        reconstructed = reconstructed + an_array[n-1] * np.cos(angle)
        reconstructed = reconstructed + bn_array[n-1] * np.sin(angle)
    
    return reconstructed


# ============================================================
# STEP 4: FOURIER TRANSFORM / DFT (Non-Periodic Case)
# ============================================================
def dft_from_scratch(signal):
    """
    Computes the Discrete Fourier Transform (DFT) using loops.
    This is the Fourier Transform for discrete (non-periodic) signals.
    
    EQUATION:
      X[k] = sum_{n=0}^{N-1} x[n] * e^(-j*2*pi*k*n/N)
    
    Using Euler's formula: e^(-j*theta) = cos(theta) - j*sin(theta)
    So:
      Real part of X[k] = sum x[n] * cos(2*pi*k*n/N)
      Imaginary part of X[k] = sum x[n] * (-sin(2*pi*k*n/N))
    
    Parameters:
        signal: the input signal (1D array of length N)
    
    Returns:
        X_real: real parts of X[k]
        X_imag: imaginary parts of X[k]
        magnitude: |X[k]| = sqrt(real^2 + imag^2)
    """
    N = len(signal)
    
    print(f"\nComputing DFT for {N} samples...")
    print("This uses O(N^2) operations with loops (slow but educational)")
    
    # Arrays to store the result
    X_real = np.zeros(N)
    X_imag = np.zeros(N)
    
    # For each frequency bin k = 0, 1, 2, ..., N-1
    for k in range(N):
        real_sum = 0.0
        imag_sum = 0.0
        
        # Sum over all time samples n = 0, 1, 2, ..., N-1
        for n in range(N):
            # The angle: 2*pi*k*n/N
            angle = 2 * np.pi * k * n / N
            
            # Real part: x[n] * cos(angle)
            real_sum = real_sum + signal[n] * np.cos(angle)
            
            # Imaginary part: x[n] * (-sin(angle))
            # Note the MINUS sign from e^(-j*theta)
            imag_sum = imag_sum + signal[n] * (-np.sin(angle))
        
        X_real[k] = real_sum
        X_imag[k] = imag_sum
        
        # Print progress
        if k % 500 == 0:
            print(f"  Frequency bin {k}/{N} done")
    
    # Compute magnitude: |X[k]| = sqrt(real^2 + imag^2)
    magnitude = np.sqrt(X_real**2 + X_imag**2)
    
    print("DFT computation complete!")
    
    return X_real, X_imag, magnitude


# ============================================================
# STEP 5: FIND DOMINANT FREQUENCY
# ============================================================
def find_dominant_frequency(magnitude, fs):
    """
    Finds the frequency with the highest magnitude in the DFT.
    Ignores the DC component (k=0) because it's just the average value.
    
    Parameters:
        magnitude: array of |X[k]| values
        fs: sample rate
    
    Returns:
        dominant_freq: the frequency (in Hz) with the highest magnitude
        dominant_mag: the magnitude at that frequency
    """
    N = len(magnitude)
    
    # Ignore k=0 (DC component) - start from k=1
    # Also only look at the first half (positive frequencies)
    half_N = N // 2
    
    # Find the index of the maximum magnitude (excluding DC)
    max_idx = 1  # Start from k=1
    max_mag = magnitude[1]
    
    for k in range(2, half_N):
        if magnitude[k] > max_mag:
            max_mag = magnitude[k]
            max_idx = k
    
    # Convert index k to frequency: f = k * fs / N
    dominant_freq = max_idx * fs / N
    
    return dominant_freq, max_mag


# ============================================================
# STEP 6: PLOTTING FUNCTIONS
# ============================================================
def plot_figure1(signal, fs):
    """
    Figure 1: Original voice signal in the time domain
    """
    N = len(signal)
    T = N / fs  # Total duration in seconds
    t = np.arange(N) / fs  # Time axis
    
    plt.figure(figsize=(10, 4))
    plt.plot(t, signal, color='blue', linewidth=0.5)
    plt.title("Figure 1: Original Voice Signal (Time Domain)", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Amplitude", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(["Original voice signal"], loc="upper right")
    plt.tight_layout()
    plt.savefig("figure1_time_domain.png", dpi=150)
    plt.show()
    print("Figure 1 saved as 'figure1_time_domain.png'")


def plot_figure2(an_array, bn_array, num_harmonics, fs):
    """
    Figure 2: Fourier Series components (magnitude vs frequency)
    Limited to 0-1000 Hz range.
    
    The magnitude of each harmonic n is: cn = sqrt(an^2 + bn^2)
    The frequency of harmonic n is: f = n/T = n Hz (since T=1)
    """
    # Compute magnitude for each harmonic: cn = sqrt(an^2 + bn^2)
    magnitudes = np.sqrt(an_array**2 + bn_array**2)
    
    # Frequency axis: harmonic n has frequency n/T = n Hz (T=1)
    frequencies = np.arange(1, num_harmonics + 1)
    
    # Limit to 0-1000 Hz
    mask = frequencies <= 1000
    
    plt.figure(figsize=(10, 4))
    plt.stem(frequencies[mask], magnitudes[mask], linefmt='r-', 
             markerfmt='ro', basefmt='k-')
    plt.title("Figure 2: Fourier Series - Magnitude Spectrum (0 to 1000 Hz)", 
              fontsize=14)
    plt.xlabel("Frequency (Hz)", fontsize=12)
    plt.ylabel("Magnitude |cn|", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(["Harmonic magnitudes"], loc="upper right")
    plt.xlim(0, 1000)
    plt.tight_layout()
    plt.savefig("figure2_fourier_series_spectrum.png", dpi=150)
    plt.show()
    print("Figure 2 saved as 'figure2_fourier_series_spectrum.png'")


def plot_figure3(signal, a0, an_array, bn_array, fs):
    """
    Figure 3: Original vs reconstructed signal, zoomed to first 0.05 seconds
    """
    N = len(signal)
    T = N / fs
    t = np.arange(N) / fs
    
    # Reconstruct the signal using Fourier Series
    reconstructed = reconstruct_signal_fs(t, a0, an_array, bn_array, T)
    
    # Zoom to first 0.05 seconds
    zoom_samples = int(0.05 * fs)
    
    plt.figure(figsize=(12, 5))
    plt.plot(t[:zoom_samples], signal[:zoom_samples], 
             color='blue', linewidth=1.0, label='Original signal')
    plt.plot(t[:zoom_samples], reconstructed[:zoom_samples], 
             color='red', linewidth=1.0, linestyle='--', 
             label='Reconstructed (Fourier Series)')
    plt.title("Figure 3: Original vs Reconstructed Signal (Zoomed: 0 to 0.05 s)", 
              fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Amplitude", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("figure3_reconstruction_zoom.png", dpi=150)
    plt.show()
    print("Figure 3 saved as 'figure3_reconstruction_zoom.png'")


def plot_figure4(an_array, bn_array, num_harmonics, magnitude_dft, fs):
    """
    Figure 4: Fourier Series (periodic) vs Fourier Transform (non-periodic)
    Side by side comparison.
    """
    # --- Fourier Series magnitudes ---
    fs_magnitudes = np.sqrt(an_array**2 + bn_array**2)
    fs_frequencies = np.arange(1, num_harmonics + 1)  # n Hz for T=1
    
    # --- DFT magnitudes ---
    N = len(magnitude_dft)
    # Normalized magnitude: 2*|X[k]|/N
    dft_magnitudes = 2 * magnitude_dft / N
    # Frequency axis: f = k * fs / N
    dft_frequencies = np.arange(N) * fs / N
    
    # Only positive frequencies (first half)
    half_N = N // 2
    dft_frequencies = dft_frequencies[:half_N]
    dft_magnitudes = dft_magnitudes[:half_N]
    
    # Limit both to 0-1000 Hz for fair comparison
    mask_fs = fs_frequencies <= 1000
    mask_dft = dft_frequencies <= 1000
    
    # Create side-by-side subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Fourier Series
    ax1.stem(fs_frequencies[mask_fs], fs_magnitudes[mask_fs], 
             linefmt='b-', markerfmt='bo', basefmt='k-')
    ax1.set_title("Fourier Series (Periodic)", fontsize=13)
    ax1.set_xlabel("Frequency (Hz)", fontsize=11)
    ax1.set_ylabel("Magnitude", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(["FS harmonics"], loc="upper right")
    ax1.set_xlim(0, 1000)
    
    # Right: Fourier Transform (DFT)
    ax2.plot(dft_frequencies[mask_dft], dft_magnitudes[mask_dft], 
             color='green', linewidth=0.8)
    ax2.set_title("Fourier Transform / DFT (Non-Periodic)", fontsize=13)
    ax2.set_xlabel("Frequency (Hz)", fontsize=11)
    ax2.set_ylabel("Magnitude 2|X[k]|/N", fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(["DFT magnitude"], loc="upper right")
    ax2.set_xlim(0, 1000)
    
    plt.suptitle("Figure 4: Fourier Series vs Fourier Transform Comparison", 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("figure4_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Figure 4 saved as 'figure4_comparison.png'")


# ============================================================
# MAIN PROGRAM
# ============================================================
def main():
    """
    Main function: runs the entire analysis pipeline.
    """
    print("\n" + "=" * 60)
    print("  FOURIER ANALYSIS OF VOICE SIGNAL")
    print("  (All computations done from scratch - no FFT libraries)")
    print("=" * 60)
    
    # --------------------------------------------------------
    # Step 1: Record voice (or load existing file)
    # --------------------------------------------------------
    filename = "voice.wav"
    
    # Check if voice.wav already exists
    if os.path.exists(filename):
        print(f"\n'{filename}' already exists.")
        response = input("Use existing file? (y/n): ").strip().lower()
        if response != 'y':
            print("Recording new voice sample...")
            record_voice(filename, duration=4)
    else:
        print("\nNo existing recording found.")
        print("Recording new voice sample...")
        record_voice(filename, duration=4)
    
    # --------------------------------------------------------
    # Step 2: Load and prepare audio
    # --------------------------------------------------------
    signal, fs = load_audio(filename)
    
    # --------------------------------------------------------
    # Step 3: Plot original signal (Figure 1)
    # --------------------------------------------------------
    plot_figure1(signal, fs)
    
    # --------------------------------------------------------
    # Step 4: Compute Fourier Series
    # --------------------------------------------------------
    num_harmonics = 500
    a0, an_array, bn_array = fourier_series(signal, fs, num_harmonics)
    
    print(f"\nFourier Series Results:")
    print(f"  a0 (DC/average) = {a0:.6f}")
    print(f"  a1 = {an_array[0]:.6f}, b1 = {bn_array[0]:.6f}")
    print(f"  a2 = {an_array[1]:.6f}, b2 = {bn_array[1]:.6f}")
    
    # --------------------------------------------------------
    # Step 5: Plot Fourier Series spectrum (Figure 2)
    # --------------------------------------------------------
    plot_figure2(an_array, bn_array, num_harmonics, fs)
    
    # --------------------------------------------------------
    # Step 6: Plot reconstruction (Figure 3)
    # --------------------------------------------------------
    plot_figure3(signal, a0, an_array, bn_array, fs)
    
    # --------------------------------------------------------
    # Step 7: Compute DFT (Fourier Transform)
    # --------------------------------------------------------
    X_real, X_imag, magnitude = dft_from_scratch(signal)
    
    # --------------------------------------------------------
    # Step 8: Find dominant frequency
    # --------------------------------------------------------
    dominant_freq, dominant_mag = find_dominant_frequency(magnitude, fs)
    
    print(f"\n" + "=" * 50)
    print(f"  DOMINANT FREQUENCY ANALYSIS")
    print(f"=" * 50)
    print(f"  Dominant frequency: {dominant_freq:.1f} Hz")
    print(f"  Magnitude at dominant freq: {dominant_mag:.2f}")
    print(f"  (DC component at 0 Hz was ignored)")
    print(f"=" * 50)
    
    # --------------------------------------------------------
    # Step 9: Plot comparison (Figure 4)
    # --------------------------------------------------------
    plot_figure4(an_array, bn_array, num_harmonics, magnitude, fs)
    
    print("\n" + "=" * 60)
    print("  ANALYSIS COMPLETE!")
    print("  All figures saved as PNG files.")
    print("=" * 60)


# Run the program
if __name__ == "__main__":
    main()
