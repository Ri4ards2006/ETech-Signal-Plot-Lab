[English](README.md) | 简体中文

# ETech-Signal-Plot-Lab

面向电气工程、信号处理、射频通信与电路仿真的实验仓库，融合了交互式 **Python** 可视化脚本、高精度 **Rust** DSP 传递函数计算内核（`etech-dsp-rs`，支持 PyO3/`maturin` 绑定），以及探索性的 **C++** 信号缓冲与 DFT 原型实现。

---

## 目录结构

| 路径 | 说明 |
| :--- | :--- |
| [`circuits/`](circuits/) | 无源电路仿真脚本（如 [`RC_LowPass.py`](circuits/RC_LowPass.py) 的 Bode 图与阶跃响应分析）。 |
| [`src/filters/`](src/filters/) | 有源与无源滤波器设计与对比（[`Active_Lowpassfilter_Sallen-Key.py`](src/filters/Active_Lowpassfilter_Sallen-Key.py)、[`tschebyscheff_Filter.py`](src/filters/tschebyscheff_Filter.py)）。 |
| [`comms/`](comms/) | 射频与通信实验：3D 天线方向图（[`3D-FieldVisualisation.py`](comms/3D-FieldVisualisation.py)、[`hf-antenna-pattern.py`](comms/hf-antenna-pattern.py)）、Smith 圆图阻抗匹配（[`HF_Impedance_Matching.py`](comms/HF_Impedance_Matching.py)）、无线信道效应（[`Canal_Effect_Lab.py`](comms/Canal_Effect_Lab.py)）、多普勒频移（[`Doppler_Effect.py`](comms/Doppler_Effect.py)）以及频谱/阻抗分析（[`Spectrum_analyzer.py`](comms/Spectrum_analyzer.py)）。 |
| [`etech-dsp-rs/`](etech-dsp-rs/) | 基于 `f64` 的高精度 Rust DSP 内核，实现 `freqs_bode`、`rc_lowpass_bode`、`sallen_key_bode`、`rc_step_response` 与 `logspace`，可通过 `--features python` 构建 PyO3/`maturin` 扩展包。 |
| [`tests/`](tests/) | Python 与 Rust 数值一致性校验脚本（[`tests/parity_check.py`](tests/parity_check.py)）、基准 CSV 数据（[`tests/golden/etech_bode_parity.csv`](tests/golden/etech_bode_parity.csv)）及冒烟测试（[`tests/test_smoke.py`](tests/test_smoke.py)）。 |
| [`C++/`](C++/) | C++23 DSP 实验原型（`SignalBuffer`、`Analyzer` 以及 `Freq_Analyzer` 中的 DFT / `RingBuffer`）。 |
| [`CLAIMS.md`](CLAIMS.md) | Rust DSP 移植分支（`feat/rust-port`）的数值精度对标与基准性能实测记录。 |

---

## 依赖环境

- **Python 3.10+**：用于运行仿真脚本、一致性校验及单元测试
- **Rust 1.80+** / Cargo：用于编译和测试 `etech-dsp-rs`
- 可选：`maturin>=1.7,<2.0`（仅在需要打包 PyO3 Python 扩展 wheel 时安装）

---

## 快速开始

### 1. 运行 Python 仿真脚本

建议在虚拟环境中安装科学计算与绘图依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib scipy ipywidgets
```

> **国内环境提示**：如 `pip` 下载缓慢，可临时指定镜像源（例如 `-i https://pypi.tuna.tsinghua.edu.cn/simple`）；Cargo 编译拉取 crates.io 依赖时，也可在 `~/.cargo/config.toml` 中配置 `rsproxy` 或清华镜像源。

运行任意独立脚本：

```bash
python3 circuits/RC_LowPass.py
python3 src/filters/Active_Lowpassfilter_Sallen-Key.py
python3 comms/Doppler_Effect.py
```

> **说明**：依赖 `ipywidgets` 的脚本（`comms/3D-FieldVisualisation.py`、`comms/hf-antenna-pattern.py`、`comms/HF_Impedance_Matching.py`、`comms/Spectrum_analyzer.py`）适合在 Jupyter Notebook / JupyterLab 中交互式运行。

### 2. 编译与测试 Rust DSP 内核（`etech-dsp-rs`）

执行格式检查、Clippy 静态检查、单元测试与 Release 构建：

```bash
cd etech-dsp-rs
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

运行 CLI 导出 Bode CSV 数据或执行基准测试：

```bash
./target/release/etech-dsp-rs export | head -n 5
./target/release/etech-dsp-rs bench
./target/release/etech-dsp-rs --help
```

如需构建 PyO3 Python 扩展包（`abi3-py310`）：

```bash
cd etech-dsp-rs
maturin build --release
```

### 3. 数值一致性与冒烟测试

在 `etech-dsp-rs` 完成 `cargo build --release` 后，于仓库根目录执行：

```bash
python3 tests/parity_check.py
python3 -m unittest discover -s tests -p "test_*.py" -v
```

`tests/parity_check.py` 会将 `etech-dsp-rs` 输出的 500 点 RC 与 Sallen-Key Bode 响应与纯 Python `cmath` 参考实现逐点比对，验证相对误差满足 `rel_tol=1e-9`（详见 [`CLAIMS.md`](CLAIMS.md)）。
