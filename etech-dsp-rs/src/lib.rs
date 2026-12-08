use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct BodePoint {
    pub freq_hz: f64,
    pub gain_db: f64,
    pub phase_deg: f64,
}

#[inline]
fn eval_poly_jw(coeffs: &[f64], w: f64) -> (f64, f64) {
    // Horner's method for P(j*w), coeffs in descending powers of s (matching scipy.signal.freqs)
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for &c in coeffs {
        // (re + j*im) * (j*w) + c = (-im*w + c) + j*(re*w)
        let next_re = -im * w + c;
        let next_im = re * w;
        re = next_re;
        im = next_im;
    }
    (re, im)
}

/// Exact f64 equivalent of `scipy.signal.freqs(num, den, w_rad)` returning Bode (f_hz, gain_db, phase_deg).
pub fn freqs_bode(num: &[f64], den: &[f64], w_rad: &[f64]) -> Vec<BodePoint> {
    let mut out = Vec::with_capacity(w_rad.len());
    for &w in w_rad {
        let (nr, ni) = eval_poly_jw(num, w);
        let (dr, di) = eval_poly_jw(den, w);
        let d2 = dr * dr + di * di;
        let hr = (nr * dr + ni * di) / d2;
        let hi = (ni * dr - nr * di) / d2;
        let mag = (hr * hr + hi * hi).sqrt();
        let gain_db = 20.0 * mag.log10();
        let phase_deg = hi.atan2(hr) * 180.0 / PI;
        out.push(BodePoint {
            freq_hz: w / (2.0 * PI),
            gain_db,
            phase_deg,
        });
    }
    out
}

/// Passive 1st-order RC Low-Pass: H(s) = 1 / (tau*s + 1).
pub fn rc_lowpass_bode(r_ohm: f64, c_farad: f64, w_rad: &[f64]) -> Vec<BodePoint> {
    let tau = r_ohm * c_farad;
    freqs_bode(&[1.0], &[tau, 1.0], w_rad)
}

/// Active 2nd-order Sallen-Key Low-Pass: H(s) = 1 / (A*s^2 + B*s + 1).
pub fn sallen_key_bode(r1: f64, r2: f64, c1: f64, c2: f64, w_rad: &[f64]) -> Vec<BodePoint> {
    let a = r1 * r2 * c1 * c2;
    let b = r1 * c1 + r2 * c2;
    freqs_bode(&[1.0], &[a, b, 1.0], w_rad)
}

/// Exact analytical RC step response: y(t) = 1 - exp(-t / tau).
pub fn rc_step_response(r_ohm: f64, c_farad: f64, t_sec: &[f64]) -> Vec<f64> {
    let tau = r_ohm * c_farad;
    t_sec.iter().map(|&t| 1.0 - (-t / tau).exp()).collect()
}

pub fn logspace(start_exp: f64, stop_exp: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![10.0f64.powf(start_exp)];
    }
    let step = (stop_exp - start_exp) / ((n - 1) as f64);
    (0..n)
        .map(|i| 10.0f64.powf(start_exp + (i as f64) * step))
        .collect()
}

#[cfg(feature = "python")]
mod pybindings {
    use super::*;
    use pyo3::prelude::*;

    #[pyfunction]
    fn py_rc_lowpass_bode(
        r_ohm: f64,
        c_farad: f64,
        w_rad: Vec<f64>,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let pts = rc_lowpass_bode(r_ohm, c_farad, &w_rad);
        (
            pts.iter().map(|p| p.freq_hz).collect(),
            pts.iter().map(|p| p.gain_db).collect(),
            pts.iter().map(|p| p.phase_deg).collect(),
        )
    }

    #[pyfunction]
    fn py_sallen_key_bode(
        r1: f64,
        r2: f64,
        c1: f64,
        c2: f64,
        w_rad: Vec<f64>,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let pts = sallen_key_bode(r1, r2, c1, c2, &w_rad);
        (
            pts.iter().map(|p| p.freq_hz).collect(),
            pts.iter().map(|p| p.gain_db).collect(),
            pts.iter().map(|p| p.phase_deg).collect(),
        )
    }

    #[pymodule]
    fn etech_dsp_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(py_rc_lowpass_bode, m)?)?;
        m.add_function(wrap_pyfunction!(py_sallen_key_bode, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rc_cutoff_is_minus_3db_and_minus_45deg() {
        let r = 1000.0;
        let c = 1e-6;
        let wc = 1.0 / (r * c);
        let pts = rc_lowpass_bode(r, c, &[wc]);
        assert!((pts[0].gain_db - (-3.010299956639812)).abs() < 1e-11);
        assert!((pts[0].phase_deg - (-45.0)).abs() < 1e-11);
    }

    #[test]
    fn sallen_key_cutoff_is_minus_6db_and_minus_90deg() {
        let r = 1000.0;
        let c = 1e-6;
        let wc = 1.0 / (r * c);
        let pts = sallen_key_bode(r, r, c, c, &[wc]);
        assert!((pts[0].gain_db - (-6.020599913279624)).abs() < 1e-11);
        assert!((pts[0].phase_deg - (-90.0)).abs() < 1e-11);
    }

    #[test]
    fn logspace_handles_zero_one_and_multi_points() {
        assert!(logspace(0.0, 2.0, 0).is_empty());

        let single = logspace(2.0, 4.0, 1);
        assert_eq!(single.len(), 1);
        assert!((single[0] - 100.0).abs() < 1e-12);

        let multi = logspace(0.0, 2.0, 3);
        assert_eq!(multi.len(), 3);
        assert!((multi[0] - 1.0).abs() < 1e-12);
        assert!((multi[1] - 10.0).abs() < 1e-12);
        assert!((multi[2] - 100.0).abs() < 1e-12);
    }

    #[test]
    fn rc_step_response_matches_analytical_values() {
        let r = 1000.0;
        let c = 1e-6;
        let tau = r * c;
        let resp = rc_step_response(r, c, &[0.0, tau, 5.0 * tau]);
        assert!((resp[0] - 0.0).abs() < 1e-12);
        assert!((resp[1] - (1.0 - (-1.0f64).exp())).abs() < 1e-12);
        assert!((resp[2] - (1.0 - (-5.0f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn freqs_bode_dc_response_is_unity_gain_zero_phase() {
        let pts = rc_lowpass_bode(1000.0, 1e-6, &[0.0]);
        assert!((pts[0].freq_hz - 0.0).abs() < 1e-12);
        assert!((pts[0].gain_db - 0.0).abs() < 1e-12);
        assert!((pts[0].phase_deg - 0.0).abs() < 1e-12);
    }
}
