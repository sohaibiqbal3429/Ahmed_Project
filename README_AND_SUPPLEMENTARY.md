# FOURIER ANALYSIS OF VOICE SIGNAL
## Complete Guide: Installation, Explanation, Report, Presentation & Viva Prep

---

# PART A: HOW TO INSTALL AND RUN

## 1. Install Python (if not already installed)
Download Python 3.8+ from https://www.python.org/downloads/
Make sure to check "Add Python to PATH" during installation.

## 2. Install Required Libraries
Open your terminal (Command Prompt on Windows, Terminal on Mac/Linux) and run:

```
pip install numpy scipy matplotlib sounddevice
```

Explanation of each library:
- **numpy**: For creating arrays and doing math (cos, sin, sqrt, pi)
- **scipy**: Only used for `scipy.io.wavfile` to READ the .wav file
- **matplotlib**: For creating the 4 required plots
- **sounddevice**: For recording audio from your microphone

## 3. Run the Program
```
python fourier_analysis.py
```

## 4. What Happens When You Run It
1. The program asks if you want to record your voice (or use an existing file)
2. It records 4 seconds of your voice and saves it as `voice.wav`
3. It loads the file, normalizes it, and reduces to ~4000 samples
4. It computes Fourier Series (500 harmonics) using loops — takes ~30 seconds
5. It computes the DFT using loops — takes ~1-2 minutes
6. It displays 4 figures and saves them as PNG files
7. It prints the dominant frequency of your voice

## 5. Output Files Created
- `voice.wav` — your recorded voice
- `figure1_time_domain.png` — original signal
- `figure2_fourier_series_spectrum.png` — FS magnitude spectrum
- `figure3_reconstruction_zoom.png` — original vs reconstructed
- `figure4_comparison.png` — FS vs DFT side by side

---

# PART B: STEP-BY-STEP ALGORITHM EXPLANATION

## What is Fourier Analysis?
Any signal (like your voice) can be broken down into a sum of simple sine and cosine waves at different frequencies. Fourier analysis finds which frequencies are present and how strong they are.

## Step 1: Record Your Voice
- We use the microphone to capture sound for 4 seconds
- Sound is a pressure wave; the microphone converts it to electrical signals
- These signals are stored as numbers (samples) at 44100 samples per second
- Saved as a .wav file

## Step 2: Prepare the Audio
- Read the .wav file to get the numbers
- Convert to mono (one channel) if it was stereo
- Normalize: divide all values by the maximum so they're between -1 and 1
- Take only 1 second of audio (so the period T = 1 second)
- Reduce to 4000 samples (pick every Nth sample) so loops finish quickly

## Step 3: Fourier Series (Periodic Case)
We assume the 1-second recording repeats forever (is periodic with T = 1 second).

**The idea**: Any periodic signal can be written as:
  x(t) = a0 + a1·cos(2πt/T) + b1·sin(2πt/T) + a2·cos(4πt/T) + b2·sin(4πt/T) + ...

**How to find the coefficients**:
- a0 = average value of the signal = (1/T) × Σ x(t) × dt
- an = how much of cos(2πnt/T) is in the signal = (2/T) × Σ x(t)·cos(2πnt/T) × dt
- bn = how much of sin(2πnt/T) is in the signal = (2/T) × Σ x(t)·sin(2πnt/T) × dt

**In code**: We use loops to compute each sum. For each harmonic n (from 1 to 500):
  - Loop through every sample i
  - Multiply signal[i] by cos(2π·n·t[i]) and add to running sum
  - Multiply signal[i] by sin(2π·n·t[i]) and add to running sum
  - Multiply sums by 2/T to get the final coefficient

**Reconstruction**: Add up all the terms to rebuild the signal:
  x_reconstructed(t) = a0 + Σ [an·cos(2πnt/T) + bn·sin(2πnt/T)]

## Step 4: Fourier Transform / DFT (Non-Periodic Case)
The DFT doesn't assume the signal is periodic. It finds ALL frequency components.

**The equation**:
  X[k] = Σ (n=0 to N-1) x[n] × e^(-j·2π·k·n/N)

**Breaking it down with Euler's formula** (e^(-jθ) = cos θ - j·sin θ):
  Real part:   X_real[k] = Σ x[n] × cos(2π·k·n/N)
  Imaginary part: X_imag[k] = Σ x[n] × (-sin(2π·k·n/N))

**In code**: For each frequency bin k (from 0 to N-1):
  - Loop through every sample n
  - Compute the angle = 2π·k·n/N
  - Add x[n]×cos(angle) to the real sum
  - Add x[n]×(-sin(angle)) to the imaginary sum

**Magnitude**: |X[k]| = √(real² + imag²)
**Normalized**: 2|X[k]|/N (the factor 2 accounts for negative frequencies)
**Frequency**: f = k × fs / N (convert bin index to Hz)

## Step 5: Find Dominant Frequency
- Look at all magnitudes |X[k]| for k = 1, 2, ..., N/2
- Skip k = 0 (DC component = just the average, not a real frequency)
- Find the k with the largest magnitude
- Convert to Hz: frequency = k × fs / N
- This is the "pitch" or strongest frequency in your voice

---

# PART C: REPORT OUTLINE

## TITLE: Fourier Analysis of a Voice Signal Using First-Principles Computation

---

### 1. INTRODUCTION

Fourier analysis is one of the most important mathematical tools in engineering and science. It allows us to decompose any signal into its constituent frequencies. In this assignment, we analyze a recorded voice signal using two fundamental approaches: the Fourier Series (for periodic signals) and the Discrete Fourier Transform (for non-periodic signals).

The Fourier Series, developed by Joseph Fourier in the early 19th century, states that any periodic function can be represented as an infinite sum of sine and cosine waves. The Discrete Fourier Transform (DFT) extends this concept to discrete-time signals and does not require the signal to be periodic.

The objective of this work is to:
1. Record a voice signal using a microphone
2. Implement the Fourier Series algorithm from scratch (without using built-in FFT functions)
3. Implement the DFT algorithm from scratch
4. Compare the results of both methods
5. Identify the dominant frequency present in the voice signal

All computations are performed using basic mathematical operations (loops, multiplication, addition, trigonometric functions) to demonstrate understanding of the underlying equations.

---

### 2. METHODOLOGY

#### 2.1 Data Acquisition
The voice signal was recorded using the computer's microphone via the `sounddevice` Python library. The recording parameters were:
- Duration: 4 seconds
- Sample rate: 44100 Hz
- Channels: 1 (mono)
- Format: 16-bit PCM WAV file

#### 2.2 Signal Preprocessing
The recorded signal was preprocessed as follows:
- Converted to mono (single channel) if necessary
- Normalized to the range [-1, 1] by dividing by the maximum absolute value
- Extracted a 1-second segment (making the period T = 1 second for Fourier Series)
- Downsampled to approximately 4000 samples to reduce computation time

#### 2.3 Fourier Series Implementation
The Fourier Series coefficients were computed using numerical integration (Riemann sum approximation):

    a0 = (1/T) × Σ x(ti) × Δt                          [DC component]
    an = (2/T) × Σ x(ti) × cos(2πn·ti/T) × Δt         [cosine coefficients]
    bn = (2/T) × Σ x(ti) × sin(2πn·ti/T) × Δt         [sine coefficients]

where Δt = T/N is the time step, and N = 4000 is the number of samples.
500 harmonics were computed (n = 1, 2, ..., 500).

The signal was reconstructed using:
    x(t) = a0 + Σ [an·cos(2πnt/T) + bn·sin(2πnt/T)]

#### 2.4 DFT Implementation
The Discrete Fourier Transform was computed directly from the definition:

    X[k] = Σ(n=0 to N-1) x[n] × e^(-j2πkn/N)

Using Euler's formula, this was split into real and imaginary parts:
    Re{X[k]} = Σ x[n] × cos(2πkn/N)
    Im{X[k]} = Σ x[n] × (-sin(2πkn/N))

The magnitude spectrum was computed as:
    |X[k]| = √(Re² + Im²)

And normalized as 2|X[k]|/N for comparison with the Fourier Series.

#### 2.5 Tools Used
- Python 3.x
- NumPy (array operations and math functions only)
- SciPy (only scipy.io.wavfile for reading WAV files)
- Matplotlib (for visualization)
- SoundDevice (for audio recording)
- NO built-in FFT functions were used

---

### 3. RESULTS

#### 3.1 Time Domain Signal
Figure 1 shows the original voice signal in the time domain. The signal exhibits the characteristic amplitude variations of speech, with periods of higher energy (vowels) and lower energy (consonants and pauses).

#### 3.2 Fourier Series Spectrum
Figure 2 shows the magnitude spectrum obtained from the Fourier Series coefficients. The spectrum reveals the harmonic structure of the voice signal, with energy concentrated at specific frequencies corresponding to the fundamental frequency (pitch) and its harmonics.

#### 3.3 Signal Reconstruction
Figure 3 compares the original signal with the signal reconstructed from 500 Fourier Series harmonics. The close match between the two signals demonstrates that the Fourier Series accurately captures the signal's structure. Minor differences are visible at sharp transitions, which is expected since the Fourier Series converges more slowly at discontinuities (Gibbs phenomenon).

#### 3.4 Fourier Series vs DFT Comparison
Figure 4 presents a side-by-side comparison of the Fourier Series and DFT magnitude spectra. Both methods reveal the same frequency content, confirming the theoretical relationship between them. The Fourier Series shows discrete harmonic lines (since it assumes periodicity), while the DFT shows a continuous spectrum (since it treats the signal as non-periodic).

#### 3.5 Dominant Frequency
The dominant frequency of the voice signal was found to be approximately [X] Hz (this value depends on the actual recording). This corresponds to the fundamental frequency (pitch) of the spoken voice, which typically ranges from 85-255 Hz for adult speakers.

---

### 4. CONCLUSION

In this assignment, we successfully implemented Fourier Series and DFT algorithms from scratch to analyze a recorded voice signal. The key findings are:

1. Both methods correctly identify the frequency content of the voice signal
2. The Fourier Series provides a harmonic decomposition assuming periodicity
3. The DFT provides a complete frequency analysis without periodicity assumptions
4. The dominant frequency corresponds to the pitch of the voice
5. Signal reconstruction from Fourier Series coefficients closely matches the original

The implementation from scratch (without FFT libraries) demonstrates the fundamental mathematics behind frequency analysis. While the loop-based approach is computationally expensive (O(N²) for DFT), it provides clear insight into how each frequency component is extracted from the signal.

Future work could include:
- Comparing computation times between the direct DFT and FFT algorithms
- Analyzing different types of sounds (music, noise, speech)
- Applying windowing functions to reduce spectral leakage
- Extending to 2D Fourier analysis for image processing

---

# PART D: 7-SLIDE PRESENTATION TEXT

---

## SLIDE 1: Title Slide
**Title**: Fourier Analysis of Voice Signal
**Subtitle**: Implementing Fourier Series and DFT from First Principles
**Content**:
- Course Name / Number
- Student Name
- Date
- "All computations done without built-in FFT functions"

---

## SLIDE 2: Introduction & Objective
**Title**: What Are We Doing?

**Bullet Points**:
- Fourier analysis breaks any signal into sine/cosine waves at different frequencies
- We record our voice and find which frequencies are present
- Two methods compared:
  - **Fourier Series**: assumes signal is periodic (repeats every T seconds)
  - **Fourier Transform (DFT)**: does not assume periodicity
- **Key constraint**: No FFT libraries — everything computed from equations using loops

**Speaker Notes**: "The goal is to understand the math behind frequency analysis by implementing it ourselves, not just calling a function."

---

## SLIDE 3: Methodology — Recording & Preprocessing
**Title**: Data Acquisition

**Bullet Points**:
- Record voice: 4 seconds, 44100 Hz, mono, saved as voice.wav
- Preprocessing steps:
  1. Convert to mono (average channels if stereo)
  2. Normalize to [-1, 1]
  3. Take 1-second segment → period T = 1 second
  4. Downsample to 4000 samples (for fast computation)
- Result: 4000 numbers representing the voice signal

**Speaker Notes**: "We reduce to 4000 samples because the DFT with loops requires N² operations — that's 16 million operations. This keeps it manageable."

---

## SLIDE 4: Methodology — Fourier Series Algorithm
**Title**: Fourier Series (Periodic Case)

**Equations on slide**:
```
a0 = (1/T) × Σ x(t) dt           → average value
an = (2/T) × Σ x(t) cos(2πnt/T) dt → cosine weights
bn = (2/T) × Σ x(t) sin(2πnt/T) dt → sine weights

Reconstruction: x(t) = a0 + Σ [an cos(2πnt/T) + bn sin(2πnt/T)]
```

**Bullet Points**:
- 500 harmonics computed (n = 1 to 500)
- Each coefficient found by looping through all 4000 samples
- Total operations: 500 × 4000 × 2 = 4 million multiplications

**Speaker Notes**: "For each harmonic n, we check how well cos(2πnt) and sin(2πnt) match the signal. The better the match, the larger the coefficient."

---

## SLIDE 5: Methodology — DFT Algorithm
**Title**: Discrete Fourier Transform (Non-Periodic)

**Equations on slide**:
```
X[k] = Σ x[n] × e^(-j2πkn/N)

Real part:   Re{X[k]} = Σ x[n] × cos(2πkn/N)
Imag part:   Im{X[k]} = Σ x[n] × (-sin(2πkn/N))

Magnitude:   |X[k]| = √(Re² + Im²)
Frequency:   f = k × fs / N
```

**Bullet Points**:
- Computed for all N = 4000 frequency bins
- Uses Euler's formula to split complex exponential into cos and sin
- Total operations: 4000 × 4000 = 16 million multiplications
- Normalized as 2|X[k]|/N for comparison with Fourier Series

**Speaker Notes**: "The DFT is more general — it doesn't assume periodicity. Each bin k represents a different frequency."

---

## SLIDE 6: Results — Reconstruction & Dominant Frequency
**Title**: Key Results

**Bullet Points**:
- **Reconstruction**: The signal rebuilt from 500 Fourier Series harmonics closely matches the original (see Figure 3)
- **Dominant frequency**: [X] Hz — this is the pitch/fundamental frequency of the voice
- **Spectrum**: Energy concentrated at the fundamental and its harmonics (integer multiples)
- **Both methods agree**: Fourier Series and DFT show the same frequency content

**Speaker Notes**: "The dominant frequency tells us the pitch of the voice. For male voices it's typically 85-180 Hz, for female voices 165-255 Hz."

---

## SLIDE 7: Results — Comparison Graphs
**Title**: Fourier Series vs Fourier Transform

**[INSERT FIGURE 4 HERE — the side-by-side comparison plot]**

**Caption**: "Left: Fourier Series magnitude spectrum (discrete harmonics). Right: DFT magnitude spectrum (continuous). Both show the same dominant frequency and harmonic structure."

**Bullet Points**:
- Left plot (Fourier Series): Shows discrete lines at integer multiples of 1 Hz (harmonics)
- Right plot (DFT): Shows a continuous curve across all frequencies
- Both reveal the same information — the frequency content of the voice
- The Fourier Series is a "sampled" version of the DFT when the signal is periodic

**Speaker Notes**: "The key insight: when a signal IS periodic, the Fourier Series and DFT give equivalent results. The FS shows discrete harmonics; the DFT fills in the gaps between them."

---

# PART E: 5 VIVA QUESTIONS WITH ANSWERS

---

### Q1: What is the difference between Fourier Series and Fourier Transform?

**Answer**: 
The Fourier Series applies to **periodic** signals and represents them as a sum of discrete harmonics (sine and cosine at integer multiples of the fundamental frequency 1/T). It gives discrete coefficients a0, an, bn.

The Fourier Transform applies to **non-periodic** signals and gives a continuous spectrum — it tells you the amplitude at every possible frequency, not just at harmonics.

In our code, the Fourier Series assumes the 1-second recording repeats forever, while the DFT treats it as a finite, non-repeating signal.

---

### Q2: Why did you implement the DFT with loops instead of using numpy.fft?

**Answer**: 
The assignment requires us to demonstrate understanding of the underlying mathematics. By implementing the DFT equation X[k] = Σ x[n]·e^(-j2πkn/N) with loops, we can see exactly how each frequency component is extracted from the signal. The FFT (Fast Fourier Transform) is an optimized algorithm that gives the same result but hides the math. Our loop-based approach has O(N²) complexity while FFT is O(N log N), but for 4000 samples the loop approach is still feasible and much more educational.

---

### Q3: What does the dominant frequency tell you about the voice?

**Answer**: 
The dominant frequency (excluding DC) corresponds to the **fundamental frequency** or **pitch** of the voice. It's the rate at which the vocal cords vibrate. For adult males, this is typically 85-180 Hz; for adult females, 165-255 Hz. The harmonics (integer multiples of this frequency) give the voice its timbre or "color." By finding the frequency with the highest magnitude in the spectrum, we identify the pitch.

---

### Q4: Why does the reconstructed signal in Figure 3 not perfectly match the original?

**Answer**: 
There are two main reasons:
1. **Finite number of harmonics**: We used 500 harmonics, but the Fourier Series theoretically requires infinitely many to perfectly reconstruct a signal with sharp edges or discontinuities. More harmonics would give a better match.
2. **Gibbs phenomenon**: Near sharp transitions (like the start of a consonant), the Fourier Series overshoots and creates ripples. This is a mathematical property of truncating the series — it cannot be eliminated, only reduced by using more terms.
3. **Numerical approximation**: We approximate the continuous integral with a discrete sum, which introduces small errors.

---

### Q5: What is the physical meaning of the coefficients a0, an, and bn?

**Answer**: 
- **a0** is the DC component — it's the average value (mean) of the signal over one period. If the signal is centered around zero, a0 ≈ 0.
- **an** tells us how much of the cosine wave at frequency n/T is present in the signal. A large an means the signal contains a strong cosine component at that frequency.
- **bn** tells us how much of the sine wave at frequency n/T is present. Together, an and bn tell us both the amplitude and phase of each harmonic: amplitude = √(an² + bn²), phase = arctan(bn/an).

The magnitude √(an² + bn²) gives the total strength of the nth harmonic regardless of whether it's more sine-like or cosine-like.

---

# PART F: BONUS VIVA QUESTIONS (in case they ask more)

---

### Q6: Why do we normalize the signal to [-1, 1]?

**Answer**: Normalization makes the analysis independent of how loudly you spoke. It ensures all values are in a standard range, making the Fourier coefficients comparable and preventing numerical overflow. The shape of the spectrum doesn't change — only the scale.

### Q7: What would happen if you increased the number of harmonics from 500 to 2000?

**Answer**: The reconstructed signal would more closely match the original, especially at sharp transitions. The spectrum would show more detail at higher frequencies. However, computation time would increase proportionally (4× longer for the Fourier Series part).

### Q8: Why is the DC component (k=0) excluded when finding the dominant frequency?

**Answer**: The DC component (k=0) represents the average value of the signal, not an oscillation. It has frequency 0 Hz. Since we're interested in the oscillatory content (the actual "sound"), we skip it. Including it would always give 0 Hz as the "dominant" frequency, which is not meaningful for audio analysis.
