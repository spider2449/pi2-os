//! Weight quantisation for export (`llm-rs-quant`).

use crate::f16::{f16_to_f32, f32_to_f16};
use crate::q8::{q4_pack, WType, BLOCK};

/// Rounds to nearest, ties to even (export side; speed does not matter).
fn rint(v: f32) -> f32 {
    v.round_ties_even()
}

fn q4_of(x: &[f32], d: f32, q: &mut [i8; BLOCK]) {
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    for (o, &v) in q.iter_mut().zip(x) {
        *o = rint(v * inv).clamp(-8.0, 7.0) as i8;
    }
}

fn sq_err(x: &[f32], d: f32, q: &[i8; BLOCK]) -> f32 {
    x.iter().zip(q).map(|(&v, &qi)| (v - d * qi as f32).powi(2)).sum()
}

/// Quantises one block of 32 weights to Q4 and returns its fp16 scale.
///
/// Q4 has only 16 levels, so the scale matters: plain `max|x| / 8` wastes
/// part of the range. For each candidate scale (the largest-magnitude
/// weight mapped to -8.5..-6 or 6..7.5), the weights are rounded, the scale
/// is refitted by least squares for those levels and rounded to fp16, the
/// weights are rounded again, and the candidate with the smallest squared
/// error wins.
pub fn q4_block_quantize(x: &[f32], q: &mut [i8; BLOCK]) -> u16 {
    let peak = x.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    if peak == 0.0 || !peak.is_finite() {
        *q = [0; BLOCK];
        return 0;
    }
    let mut best = (f32::INFINITY, 0u16, [0i8; BLOCK]);
    let mut cand = [0i8; BLOCK];
    let targets = (0..=10).map(|i| -8.5 + 0.25 * i as f32).chain((0..=6).map(|i| 6.0 + 0.25 * i as f32));
    for t in targets {
        q4_of(x, peak / t, &mut cand);
        let (sxq, sqq) = x.iter().zip(&cand).fold((0f32, 0f32), |(a, b), (&v, &qi)| {
            let qf = qi as f32;
            (a + v * qf, b + qf * qf)
        });
        if sqq == 0.0 {
            continue;
        }
        let h = f32_to_f16(sxq / sqq);
        let d = f16_to_f32(h);
        q4_of(x, d, &mut cand);
        let e = sq_err(x, d, &cand);
        if e < best.0 {
            best = (e, h, cand);
        }
    }
    *q = best.2;
    best.1
}

/// Quantises one row of `w.len()` weights into `out` (`Q4F16.row_bytes`).
pub fn quantize_row_q4(w: &[f32], out: &mut [u8]) {
    let k = w.len();
    let (packed, scales) = out.split_at_mut(k / 2);
    let mut q = [0i8; BLOCK];
    for (b, blk) in w.chunks_exact(BLOCK).enumerate() {
        let h = q4_block_quantize(blk, &mut q);
        q4_pack(&q, &mut packed[b * 16..(b + 1) * 16]);
        scales[2 * b..2 * b + 2].copy_from_slice(&h.to_le_bytes());
    }
}

/// Quantises one row to Q8_0 with fp16 scales, as `export_weights.py`
/// does: `scale = fp16(max|x| / 127)`, `q = clip(rint(x / scale))`.
pub fn quantize_row_q8(w: &[f32], out: &mut [u8]) {
    let k = w.len();
    let (qs, scales) = out.split_at_mut(k);
    for (b, blk) in w.chunks_exact(BLOCK).enumerate() {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let h = f32_to_f16(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let d = f16_to_f32(h);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (o, &v) in qs[b * BLOCK..(b + 1) * BLOCK].iter_mut().zip(blk) {
            *o = rint(v * inv).clamp(-127.0, 127.0) as i8 as u8;
        }
        scales[2 * b..2 * b + 2].copy_from_slice(&h.to_le_bytes());
    }
}

/// Quantises one row to `wt` (fp16-scale types).
pub fn quantize_row(w: &[f32], wt: WType, out: &mut [u8]) {
    match wt {
        WType::Q4F16 => quantize_row_q4(w, out),
        WType::Q8F16 => quantize_row_q8(w, out),
        WType::Q8F32 => panic!("fp32 scales are not written by llm-rs"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q8::dequant_row;

    fn rel_err(w: &[f32], wt: WType) -> f64 {
        let mut row = vec![0u8; wt.row_bytes(w.len())];
        quantize_row(w, wt, &mut row);
        let mut back = vec![0f32; w.len()];
        dequant_row(&row, w.len(), wt, &mut back);
        let num: f64 = w.iter().zip(&back).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = w.iter().map(|a| (*a as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    #[test]
    fn q4_error_is_small_and_beats_naive() {
        // Gaussian-ish weights (sum of uniforms).
        let mut s = 12345u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let w: Vec<f32> = (0..32 * 256).map(|_| (0..4).map(|_| u()).sum::<f32>() * 0.05).collect();
        let e4 = rel_err(&w, WType::Q4F16);
        let e8 = rel_err(&w, WType::Q8F16);
        assert!(e8 < 0.01, "q8 rel err {e8}");
        assert!(e4 < 0.12, "q4 rel err {e4}");

        // Naive symmetric max/7 Q4 for comparison.
        let mut naive = 0f64;
        let mut den = 0f64;
        for blk in w.chunks(32) {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = f16_to_f32(f32_to_f16(amax / 7.0));
            for &v in blk {
                let q = rint(v / d).clamp(-8.0, 7.0);
                naive += ((v - q * d) as f64).powi(2);
                den += (v as f64).powi(2);
            }
        }
        let naive = (naive / den).sqrt();
        assert!(e4 < naive, "searched {e4} vs naive {naive}");
    }

    #[test]
    fn zero_and_tiny_blocks() {
        let mut q = [0i8; BLOCK];
        assert_eq!(q4_block_quantize(&[0.0; BLOCK], &mut q), 0);
        assert_eq!(q, [0; BLOCK]);
        let mut one = [0f32; BLOCK];
        one[3] = -0.5;
        let h = q4_block_quantize(&one, &mut q);
        assert!((f16_to_f32(h) * q[3] as f32 + 0.5).abs() < 1e-3);
    }
}
