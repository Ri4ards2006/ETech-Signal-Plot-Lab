English | [简体中文](README.zh-CN.md)

# ETech-Signal-Plot-Lab

An electrical engineering, signal processing, RF communications, and circuit simulation lab combining interactive **Python** visualization scripts, a high-precision **Rust** DSP transfer-function kernel (`etech-dsp-rs`, with PyO3/`maturin` bindings), and exploratory **C++** signal-buffer/DFT prototypes.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`circuits/`](circuits/) | Passive circuit simulations (e.g., [`RC_LowPass.py`](circuits/RC_LowPass.py) Bode & step response). |
| [`src/filters/`](src/filters/) | Active and passive filter design & comparison ([`Active_Lowpassfilter_Sallen-Key.py`](src/filters/Active_Lowpassfilter_Sallen-Key.py), [`tschebyscheff_Filter.py`](src/filters/tschebyscheff_Filter.py)). |
| [`comms/`](comms/) | RF & communications labs: 3D antenna patterns ([`3D-FieldVisualisation.py`](comms/3D-FieldVisualisation.py), [`hf-antenna-pattern.py`](comms/hf-antenna-pattern.py)), Smith chart impedance matching ([`HF_Impedance_Matching.py`](comms/HF_Impedance_Matching.py)), channel effects ([`Canal_Effect_Lab.py`](comms/Canal_Effect_Lab.py)), Doppler effect ([`Doppler_Effect.py`](comms/Doppler_Effect.py)), and spectrum/impedance analysis ([`Spectrum_analyzer.py`](comms/Spectrum_analyzer.py)). |
| [`etech-dsp-rs/`](etech-dsp-rs/) | High-precision `f64` Rust DSP kernel implementing `freqs_bode`, `rc_lowpass_bode`, `sallen_key_bode`, `rc_step_response`, and `logspace`, with optional PyO3/`maturin` Python wheel (`--features python`). |
| [`tests/`](tests/) | Python-vs-Rust numerical parity verifier ([`tests/parity_check.py`](tests/parity_check.py)), golden CSV reference ([`tests/golden/etech_bode_parity.csv`](tests/golden/etech_bode_parity.csv)), and smoke tests ([`tests/test_smoke.py`](tests/test_smoke.py)). |
| [`C++/`](C++/) | Exploratory C++23 DSP prototypes (`SignalBuffer`, `Analyzer`, and `Freq_Analyzer` DFT / `RingBuffer`). |
| [`CLAIMS.md`](CLAIMS.md) | Verified numerical parity and benchmark evidence for the Rust DSP port (`feat/rust-port`). |

---

## Getting Started

### Prerequisites

- **Python 3.10+** (for simulation scripts and parity/smoke tests)
- **Rust 1.80+** / Cargo (for building and testing `etech-dsp-rs`)
- Optional: `maturin>=1.7,<2.0` (only needed to build the PyO3 Python extension wheel)

### 1. Python Simulation Scripts

Install the scientific Python dependencies (recommended inside a virtual environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib scipy ipywidgets
```

Run any standalone lab script, for example:

```bash
python3 circuits/RC_LowPass.py
python3 src/filters/Active_Lowpassfilter_Sallen-Key.py
python3 comms/Doppler_Effect.py
```

> **Note:** Scripts using `ipywidgets` (such as `comms/3D-FieldVisualisation.py`, `comms/hf-antenna-pattern.py`, `comms/HF_Impedance_Matching.py`, and `comms/Spectrum_analyzer.py`) are designed for interactive execution inside Jupyter Notebook / JupyterLab.

### 2. Rust DSP Kernel (`etech-dsp-rs`)

Build, lint, test, and benchmark the Rust transfer-function kernel:

```bash
cd etech-dsp-rs
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

Run the CLI in export (CSV) or benchmark mode:

```bash
./target/release/etech-dsp-rs export | head -n 5
./target/release/etech-dsp-rs bench
./target/release/etech-dsp-rs --help
```

Build the optional PyO3 Python wheel with `maturin`:

```bash
cd etech-dsp-rs
maturin build --release
```

### 3. Verification & Parity Tests

From the repository root (after `cargo build --release` inside `etech-dsp-rs`):

```bash
python3 tests/parity_check.py
python3 -m unittest discover -s tests -p "test_*.py" -v
```

`tests/parity_check.py` compares the 500-point RC and Sallen-Key Bode responses produced by `etech-dsp-rs` against a pure-Python `cmath` reference within `rel_tol=1e-9` (see [`CLAIMS.md`](CLAIMS.md)).
