#!/usr/bin/env python3
"""Parity verifier: compares pure Python/math reference RC + Sallen-Key Bode response
against Rust `etech-dsp-rs` output within rtol=1e-9, exports golden CSV & SHA-256 hash.
"""
import cmath, hashlib, math, subprocess, sys, time, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "etech-dsp-rs" / "target" / "release" / "etech-dsp-rs"
GOLDEN = ROOT / "tests" / "golden" / "etech_bode_parity.csv"

def py_bode(num, den, w_list):
    out = []
    for w in w_list:
        s = 1j * w
        nv = 0j
        for c in num:
            nv = nv * s + c
        dv = 0j
        for c in den:
            dv = dv * s + c
        H = nv / dv
        out.append((20.0 * math.log10(abs(H)), math.degrees(cmath.phase(H))))
    return out

def main():
    if not RUST_BIN.is_file():
        sys.exit(
            f"Missing Rust release binary at {RUST_BIN}. "
            "Build it first with: cd etech-dsp-rs && cargo build --release"
        )
    raw = subprocess.check_output([str(RUST_BIN), "export"], text=True)
    rows = [list(map(float, line.split(","))) for line in raw.strip().splitlines()]
    w_list = [r[0] for r in rows]

    tau = 1000.0 * 1e-6
    A = (1000.0 * 1e-6) ** 2
    B = 2.0 * (1000.0 * 1e-6)
    py_rc = py_bode([1.0], [tau, 1.0], w_list)
    py_sk = py_bode([1.0], [A, B, 1.0], w_list)

    max_rel = 0.0
    max_abs = 0.0
    for i, r in enumerate(rows):
        for got, want in [(r[1], py_rc[i][0]), (r[2], py_rc[i][1]), (r[3], py_sk[i][0]), (r[4], py_sk[i][1])]:
            err = abs(got - want)
            if err > max_abs:
                max_abs = err
            if not math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12):
                sys.exit(f"PARITY FAIL at i={i}: got={got} want={want} abs={err}")
            if abs(want) > 1e-3:
                rel = err / abs(want)
                if rel > max_rel:
                    max_rel = rel

    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    if not GOLDEN.is_file() or GOLDEN.read_text(encoding="utf-8") != raw:
        GOLDEN.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode()).hexdigest()[:16]

    # Python baseline benchmark (median of 5 runs, 1000x 500-pt RC + Sallen-Key)
    py_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(1000):
            py_bode([1.0], [tau, 1.0], w_list)
            py_bode([1.0], [A, B, 1.0], w_list)
        py_times.append((time.perf_counter() - t0) * 1000.0)
    print(f"PARITY_PASS points={len(rows)} max_rel_err={max_rel:.3e} sha256={sha}")
    print(f"BENCH python-ref (1000x 500-pt RC+SallenKey, median of 5 runs): {statistics.median(py_times):.2f} ms")

if __name__ == "__main__":
    main()
