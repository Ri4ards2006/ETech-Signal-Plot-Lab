# CLAIMS — ETech-Signal-Plot-Lab (`feat/rust-port`)

| Claim | Beleg-Pfad | Status |
| :--- | :--- | :--- |
| Rust RC + Sallen-Key Bode transfer function matches Python within `rtol=1e-9` | `tests/parity_check.py`, `tests/golden/etech_bode_parity.csv` (`max_rel_err=2.254e-12`, `sha256=227000baa007f924`) | OK |
| 17.3× speedup vs. pure Python reference (1000× 500-pt Bode, AMD Ryzen AI 7 350) | `etech-dsp-rs` (`35.55 ms` Med. 7) vs. `tests/parity_check.py` (`616.53 ms` Med. 5) | OK |
| PyO3/`maturin` Python wheel built & verified in Python 3.14 (`abi3-py310`) | `etech-dsp-rs/pyproject.toml` (`WHEEL_PARITY_PASS rc_fc=-3.010300dB/-45.00deg sk_fc=-6.020600dB/-90.00deg`) | OK |
