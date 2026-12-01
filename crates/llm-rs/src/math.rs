//! Vector kernels used by the forward pass (asm: `shared/math.asm`).
//!
//! The asm ships its own exp/sin/cos/log polynomials because it has no libm;
//! here the standard library supplies them (at least as accurate).

/// `out = x / rms(x) * w`, `rms = sqrt(mean(x^2) + eps)`. `out` may alias `x`
/// through [`rmsnorm_inplace`].
pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let inv = inv_rms(x, eps);
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * inv * g;
    }
}

pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let inv = inv_rms(x, eps);
    for (v, &g) in x.iter_mut().zip(w) {
        *v = *v * inv * g;
    }
}

fn inv_rms(x: &[f32], eps: f32) -> f32 {
    // 8 independent lanes, like the asm's vector accumulators.
    let mut lanes = [0f32; 8];
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        for i in 0..8 {
            lanes[i] += c[i] * c[i];
        }
    }
    let mut ss: f32 = lanes.iter().sum();
    for &v in chunks.remainder() {
        ss += v * v;
    }
    let ms = ss / x.len() as f32;
    1.0 / (ms + eps).sqrt()
}

/// Numerically stable in-place softmax.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// `gate = silu(gate) * up`, overflow free for any finite input
/// (asm: `silu_mul_avx2`, which uses e = exp(-|x|)).
pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up) {
        let x = *g;
        let e = (-x.abs()).exp();
        let num = if x < 0.0 { e } else { 1.0 };
        *g = x * num / (1.0 + e) * u;
    }
}

pub fn vec_add(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// `inv_freq[i] = theta^(-2i / head_dim)` in f64.
pub fn rope_inv_freq(head_dim: usize, theta: f32) -> Vec<f64> {
    let step = -(theta as f64).ln() / head_dim as f64;
    (0..head_dim / 2).map(|i| (step * (2 * i) as f64).exp()).collect()
}

/// cos/sin of `pos * inv_freq[i]`, computed in f64 and rounded to f32 once
/// per position (shared by every layer).
pub fn rope_cos_sin(cos: &mut [f32], sin: &mut [f32], inv_freq: &[f64], pos: usize) {
    for (i, &f) in inv_freq.iter().enumerate() {
        let (s, c) = (pos as f64 * f).sin_cos();
        sin[i] = s as f32;
        cos[i] = c as f32;
    }
}

/// Split-half (NeoX / Qwen3) RoPE over `n_heads` consecutive heads:
/// `x1' = x1*cos - x2*sin`, `x2' = x2*cos + x1*sin`.
pub fn rope_apply(v: &mut [f32], cos: &[f32], sin: &[f32], head_dim: usize) {
    let half = head_dim / 2;
    for head in v.chunks_exact_mut(head_dim) {
        let (a, b) = head.split_at_mut(half);
        for i in 0..half {
            let (x1, x2) = (a[i], b[i]);
            a[i] = x1 * cos[i] - x2 * sin[i];
            b[i] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = lanes.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

/// `dst += alpha * src`
pub fn saxpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

/// Index of the largest value, first index on ties.
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let mut x = vec![1.0, 2.0, 3.0, -1000.0, 1000.0];
        softmax(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert_eq!(argmax(&x), 4);
    }

    #[test]
    fn silu_matches_definition() {
        for &x in &[-150.0f32, -3.0, -0.5, 0.0, 0.5, 3.0, 150.0] {
            let mut g = [x];
            silu_mul(&mut g, &[2.0]);
            let want = 2.0 * (x as f64) / (1.0 + (-(x as f64)).exp());
            assert!(((g[0] as f64) - want).abs() <= 1e-6 * want.abs().max(1.0), "x={x}");
        }
    }

    #[test]
    fn rope_inv_freq_values() {
        let f = rope_inv_freq(128, 1e6);
        assert_eq!(f.len(), 64);
        assert_eq!(f[0], 1.0);
        let want = 1e6f64.powf(-2.0 * 63.0 / 128.0);
        assert!((f[63] - want).abs() < 1e-15);
    }

    #[test]
    fn argmax_first_on_tie() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn rmsnorm_unit() {
        let x = [3.0f32, 4.0];
        let mut out = [0.0; 2];
        rmsnorm(&mut out, &x, &[1.0, 2.0], 0.0);
        let rms = (12.5f32).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 8.0 / rms).abs() < 1e-6);
    }
}
