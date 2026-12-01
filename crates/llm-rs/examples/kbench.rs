//! Row-kernel micro-benchmark: every int8 kernel the CPU can run (see
//! `q8::variants`), on working sets that fit in L1, in L2, and that stream
//! from DRAM, single- and multi-threaded, plus activation quantisation.
//!
//! `cargo run --release -p llm-rs --example kbench -- [K] [threads]`

use std::hint::black_box;
use std::time::Instant;

use llm_rs::f16::f32_to_f16;
use llm_rs::model::row_stride;
use llm_rs::q8::{quantize, variants, DotFn};

fn make_rows(rows: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut out = Vec::with_capacity(rows * row_stride(k, true));
    for _ in 0..rows {
        for _ in 0..k {
            out.push(((next() % 255) as i32 - 127) as i8 as u8);
        }
        for _ in 0..k / 32 {
            let v = 0.001 + (next() % 1000) as f32 * 1e-5;
            out.extend(f32_to_f16(v).to_le_bytes());
        }
    }
    out
}

/// GMAC/s of `dot` over `rows` rows, split across `threads`, repeated until
/// at least ~0.3 s has passed.
fn run(dot: DotFn, w: &[u8], rows: usize, k: usize, xq: &[i8], xs: &[f32], threads: usize) -> f64 {
    let stride = row_stride(k, true);
    let pass = |r0: usize, r1: usize| {
        let mut s = 0f32;
        for r in r0..r1 {
            s += dot(&w[r * stride..(r + 1) * stride], k, true, xq, xs);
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

    // Correctness: every kernel against the scalar one.
    let check = make_rows(64, k, 1);
    let stride = row_stride(k, true);
    let vars = variants();
    for &(name, dot) in &vars {
        let mut worst = 0f32;
        for r in 0..64 {
            let row = &check[r * stride..(r + 1) * stride];
            let a = dot(row, k, true, &xq, &xs);
            let b = vars[0].1(row, k, true, &xq, &xs);
            worst = worst.max((a - b).abs() / b.abs().max(1.0));
        }
        println!("check {name:8} max rel diff vs scalar {worst:.2e}");
    }

    // L1 ~ 16 KiB, L2 ~ 256 KiB, DRAM ~ 32 MiB of weights.
    let sets = [("L1", 16 * 1024), ("L2", 256 * 1024), ("DRAM", 32 << 20)];
    println!("\nK={k}, GMAC/s (higher is better)");
    println!("{:10} {:>8} {:>8} {:>8} {:>10}", "kernel", "L1 1T", "L2 1T", "DRAM 1T", format!("DRAM {threads}T"));
    let data: Vec<(usize, Vec<u8>)> = sets
        .iter()
        .map(|&(_, bytes)| {
            let rows = (bytes / stride).max(1);
            (rows, make_rows(rows, k, 7))
        })
        .collect();
    for &(name, dot) in &vars {
        let l1 = run(dot, &data[0].1, data[0].0, k, &xq, &xs, 1);
        let l2 = run(dot, &data[1].1, data[1].0, k, &xq, &xs, 1);
        let d1 = run(dot, &data[2].1, data[2].0, k, &xq, &xs, 1);
        let dn = run(dot, &data[2].1, data[2].0, k, &xq, &xs, threads);
        println!("{name:10} {l1:8.3} {l2:8.3} {d1:8.3} {dn:10.3}");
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
    println!("\nquantize: {:.2} ns/element", t.elapsed().as_secs_f64() * 1e9 / (reps * 3072) as f64);
}
