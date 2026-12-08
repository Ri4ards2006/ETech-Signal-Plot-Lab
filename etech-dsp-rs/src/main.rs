use etech_dsp_rs::{logspace, rc_lowpass_bode, sallen_key_bode};
use std::process;
use std::time::Instant;

fn print_usage() {
    eprintln!("Usage: etech-dsp-rs [export | bench | --help]");
    eprintln!("  export   Emit 500-point RC and Sallen-Key Bode CSV to stdout (default)");
    eprintln!("  bench    Run 1000x 500-point Bode benchmark (median of 7 runs)");
    eprintln!("  --help   Show this help message");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("export");

    match mode {
        "-h" | "--help" => {
            print_usage();
        }
        "bench" => {
            let w = logspace(-1.0, 5.0, 500);
            let runs = 7usize;
            let mut times_ms = Vec::with_capacity(runs);
            let mut sink = 0.0f64;
            for _ in 0..runs {
                let t0 = Instant::now();
                for _ in 0..1000 {
                    let p = rc_lowpass_bode(1000.0, 1e-6, &w);
                    let a = sallen_key_bode(1000.0, 1000.0, 1e-6, 1e-6, &w);
                    sink += p[250].gain_db + a[250].phase_deg;
                }
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times_ms.sort_by(f64::total_cmp);
            println!(
                "BENCH etech-dsp-rs (1000x 500-pt RC+SallenKey Bode, --release, median of {} runs): {:.3} ms (sink={:.2})",
                runs,
                times_ms[runs / 2],
                sink
            );
        }
        "export" => {
            let w = logspace(-1.0, 5.0, 500);
            let rc = rc_lowpass_bode(1000.0, 1e-6, &w);
            let sk = sallen_key_bode(1000.0, 1000.0, 1e-6, 1e-6, &w);
            for i in 0..w.len() {
                println!(
                    "{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}",
                    w[i], rc[i].gain_db, rc[i].phase_deg, sk[i].gain_db, sk[i].phase_deg
                );
            }
        }
        other => {
            eprintln!("error: unknown mode '{other}'");
            print_usage();
            process::exit(2);
        }
    }
}
