//! Row-kernel micro-benchmark: every kernel set the CPU can run (see
//! `q8::variants`), for Q8 and Q4 rows, on working sets that fit in L1, in
//! L2, and that stream from DRAM, single- and multi-threaded, plus
//! activation quantisation.
//!
//! `cargo run --release -p llm-rs --example kbench -- [K] [threads]`

use std::hint::black_box;
use std::time::Instant;

use llm_rs::f16::f32_to_f16;
use llm_rs::q8::{q4_pack, quantize, variants, Kernel, WType};

fn make_rows(rows: usize, k: usize, wt: WType, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut out = Vec::with_capacity(rows * wt.row_bytes(k));
    for _ in 0..rows {
        for _ in 0..k / 32 {
            if wt == WType::Q4F16 {
                let q: [i8; 32] = std::array::from_fn(|_| (next() % 16) as i8 - 8);
                let mut packed = [0u8; 16];
                q4_pack(&q, &mut packed);
                out.extend(packed);
            } else {
                for _ in 0..32 {
                    out.push(((next() % 255) as i32 - 127) as i8 as u8);
                }
            }
        }
        for _ in 0..k / 32 {
            let v = 0.001 + (next() % 1000) as f32 * 1e-5;
            out.extend(f32_to_f16(v).to_le_bytes());
        }
    }
    out
}

/// GMAC/s over `rows` rows split across `threads`, repeated until at least
/// ~0.3 s has passed.
#[allow(clippy::too_many_arguments)]
fn run(kern: Kernel, wt: WType, w: &[u8], rows: usize, k: usize, xq: &[i8], xs: &[f32], threads: usize) -> f64 {
    let stride = wt.row_bytes(k);
    let pass = |r0: usize, r1: usize| {
        let mut s = 0f32;
        for r in r0..r1 {
            s += kern.dot_q8(&w[r * stride..(r + 1) * stride], k, wt, xq, xs);
        }
        black_box(s);
    };
    let per = rows.div_ceil(threads);
    let mut reps = 1usize;
    loop {
        let t = Instant::now();
        std::thread::scope(|sc| {
            for tid in 0..threads {
                let (r0, r1) = ((tid * per).min(rows), ((tid + 1) * per).min(rows));
                sc.spawn(move || {
                    for _ in 0..reps {
                        pass(r0, r1);
                    }
                });
            }
        });
        let dt = t.elapsed().as_secs_f64();
        if dt > 0.3 {
            return (rows * k * reps) as f64 / dt / 1e9;
        }
        reps *= 2;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let k: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);

    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
    let mut xq = vec![0i8; k];
    let mut xs = vec![0f32; k / 32];
    quantize(&x, &mut xq, &mut xs);
    let vars = variants();

    for wt in [WType::Q8F16, WType::Q4F16] {
        // Correctness: every kernel set against the scalar one.
        let check = make_rows(64, k, wt, 1);
        let stride = wt.row_bytes(k);
        for &(name, kern) in &vars {
            let mut worst = 0f32;
            for r in 0..64 {
                let row = &check[r * stride..(r + 1) * stride];
                let a = kern.dot_q8(row, k, wt, &xq, &xs);
                let b = vars[0].1.dot_q8(row, k, wt, &xq, &xs);
                worst = worst.max((a - b).abs() / b.abs().max(1.0));
            }
            println!("check {} {name:8} max rel diff vs scalar {worst:.2e}", wt.name());
        }

        // L1 ~ 16 KiB, L2 ~ 256 KiB, DRAM ~ 32 MiB of weights.
        let data: Vec<(usize, Vec<u8>)> = [16 * 1024, 256 * 1024, 32 << 20]
            .iter()
            .map(|&bytes| {
                let rows = (bytes / stride).max(1);
                (rows, make_rows(rows, k, wt, 7))
            })
            .collect();
        println!("\n{} K={k}, GMAC/s (higher is better)", wt.name());
        println!("{:10} {:>8} {:>8} {:>8} {:>10}", "kernel", "L1 1T", "L2 1T", "DRAM 1T", format!("DRAM {threads}T"));
        for &(name, kern) in &vars {
            let l1 = run(kern, wt, &data[0].1, data[0].0, k, &xq, &xs, 1);
            let l2 = run(kern, wt, &data[1].1, data[1].0, k, &xq, &xs, 1);
            let d1 = run(kern, wt, &data[2].1, data[2].0, k, &xq, &xs, 1);
            let dn = run(kern, wt, &data[2].1, data[2].0, k, &xq, &xs, threads);
            println!("{name:10} {l1:8.3} {l2:8.3} {d1:8.3} {dn:10.3}");
        }
        println!();
    }

    // Activation quantisation, ns per element.
    let big: Vec<f32> = (0..3072).map(|i| ((i as f32) * 0.11).cos() * 5.0).collect();
    let mut q = vec![0i8; 3072];
    let mut s = vec![0f32; 96];
    let t = Instant::now();
    let reps = 2000;
    for _ in 0..reps {
        quantize(black_box(&big), &mut q, &mut s);
    }
    println!("quantize: {:.2} ns/element", t.elapsed().as_secs_f64() * 1e9 / (reps * 3072) as f64);
}
