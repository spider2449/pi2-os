//! Q8_0 kernels (asm: `shared/matmul.asm`).
//!
//! Weight rows are "per-row split" Q8_0: `[K int8 in -127..=127][K/32
//! scales]`, scales fp16 (v2) or fp32 (v1), block size 32.
//!
//! Two matmul modes, as the asm's compile-time `FAST_Q8` switch:
//! * [`Mode::Int8`] (`FAST_Q8=1`, default): the activation vector is
//!   quantised once to Q8_0 and every block is an exact int32 dot product,
//!   scaled by `w_scale * x_scale`. AVX2 on x86-64 when the CPU has it.
//! * [`Mode::Exact`] (`FAST_Q8=0`): int8 weights times f32 activations.

use crate::f16;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Int8,
    Exact,
}

/// Block scale `b` of a row's scale bytes.
#[inline(always)]
fn scale(sc: &[u8], b: usize, fp16: bool, lut: &[f32]) -> f32 {
    if fp16 {
        lut[u16::from_le_bytes([sc[2 * b], sc[2 * b + 1]]) as usize]
    } else {
        f32::from_le_bytes(sc[4 * b..4 * b + 4].try_into().unwrap())
    }
}

#[inline(always)]
fn as_i8(w: &[u8]) -> &[i8] {
    // SAFETY: u8 and i8 have the same size and alignment.
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const i8, w.len()) }
}

/// `out[i] = w[i] * scale[i / 32]` for one row of K weights.
pub fn dequant_row(row: &[u8], k: usize, fp16: bool, out: &mut [f32]) {
    let lut = f16::table();
    let (w, sc) = row.split_at(k);
    for (b, (o, q)) in out[..k].chunks_exact_mut(BLOCK).zip(as_i8(w).chunks_exact(BLOCK)).enumerate() {
        let s = scale(sc, b, fp16, lut);
        for (o, &q) in o.iter_mut().zip(q) {
            *o = q as f32 * s;
        }
    }
}

/// Quantises `x` to Q8_0: per block `scale = max|x| / 127` and
/// `q = round_half_even(x * 127 / max|x|)` clamped to -127..=127 (asm:
/// `quantize_x_q8_0`, `vcvtps2dq` rounding).
///
/// Rounding uses the 1.5 * 2^23 trick: adding and subtracting it rounds an
/// f32 of magnitude < 2^22 to the nearest integer, ties to even, exactly as
/// `round_ties_even` (which has no instruction on armv7 and becomes a libm
/// call there). Larger values are clamped anyway.
#[allow(clippy::manual_clamp)] // see the comment in the loop
pub fn quantize(x: &[f32], q: &mut [i8], s: &mut [f32]) {
    for (b, (blk, qb)) in x.chunks_exact(BLOCK).zip(q.chunks_exact_mut(BLOCK)).enumerate() {
        // Plain comparisons, not f32::max / clamp: those are libm calls on
        // armv7 (NaN rules) and made this 40x slower there. Same results:
        // a NaN never wins `>` here, and stays NaN below (cast to 0).
        let mut amax = 0f32;
        for v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        s[b] = amax * (1.0 / 127.0);
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (o, &v) in qb.iter_mut().zip(blk) {
            const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
            let r = v * inv;
            let r = if r > 127.0 { 127.0 } else if r < -127.0 { -127.0 } else { r };
            *o = ((r + MAGIC) - MAGIC) as i8;
        }
    }
}

/// Picks the row kernel once; the choice is fixed for the process.
#[derive(Clone, Copy)]
pub struct Kernel {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    #[cfg(target_arch = "arm")]
    neon: bool,
    /// VFPv4 brings `vcvt.f32.f16`, used for fp16 block scales.
    #[cfg(target_arch = "arm")]
    vfpv4: bool,
}

impl Kernel {
    pub fn detect() -> Kernel {
        Kernel {
            #[cfg(target_arch = "x86_64")]
            avx2: std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "arm")]
            neon: neon::hwcap() & neon::HWCAP_NEON != 0,
            #[cfg(target_arch = "arm")]
            vfpv4: neon::hwcap() & neon::HWCAP_VFPV4 != 0,
        }
    }

    /// Portable kernel only (for tests comparing the two).
    pub fn scalar() -> Kernel {
        Kernel {
            #[cfg(target_arch = "x86_64")]
            avx2: false,
            #[cfg(target_arch = "arm")]
            neon: false,
            #[cfg(target_arch = "arm")]
            vfpv4: false,
        }
    }

    pub fn name(&self) -> &'static str {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            return "avx2";
        }
        #[cfg(target_arch = "arm")]
        if self.neon {
            return "neon";
        }
        "scalar"
    }

    /// Dot product of one Q8_0 weight row with a quantised activation.
    #[inline]
    pub fn dot_q8(&self, row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 + FMA presence checked in `detect`.
            return unsafe { avx2::dot_q8(row, k, fp16, xq, xs) };
        }
        #[cfg(target_arch = "arm")]
        if self.neon {
            // SAFETY: NEON (and VFPv4 for fp16 scales) checked in `detect`.
            return unsafe {
                if !fp16 || self.vfpv4 {
                    neon::dot_q8_x4(row, k, fp16, xq, xs)
                } else {
                    neon::dot_q8(row, k, fp16, xq, xs)
                }
            };
        }
        dot_q8_scalar(row, k, fp16, xq, xs)
    }

    /// Dot product of one Q8_0 weight row with f32 activations.
    #[inline]
    pub fn dot_f32(&self, row: &[u8], k: usize, fp16: bool, x: &[f32]) -> f32 {
        dot_f32_scalar(row, k, fp16, x)
    }
}

/// Signature shared by every row kernel (see [`variants`]).
#[doc(hidden)]
pub type DotFn = fn(&[u8], usize, bool, &[i8], &[f32]) -> f32;

/// Every int8 row kernel this CPU can run, by name (tests and `kbench`).
#[doc(hidden)]
pub fn variants() -> Vec<(&'static str, DotFn)> {
    #[allow(unused_mut)]
    let mut v: Vec<(&'static str, DotFn)> = vec![("scalar", dot_q8_scalar)];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA checked just above.
        v.push(("avx2", |r, k, f, q, s| unsafe { avx2::dot_q8(r, k, f, q, s) }));
    }
    #[cfg(target_arch = "arm")]
    {
        let hw = neon::hwcap();
        if hw & neon::HWCAP_NEON != 0 {
            // SAFETY: NEON checked just above.
            v.push(("neon-x1", |r, k, f, q, s| unsafe { neon::dot_q8(r, k, f, q, s) }));
            if hw & neon::HWCAP_VFPV4 != 0 {
                // SAFETY: NEON + VFPv4 checked just above.
                v.push(("neon-x4", |r, k, f, q, s| unsafe { neon::dot_q8_x4(r, k, f, q, s) }));
            }
        }
    }
    v
}

pub fn dot_q8_scalar(row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
    let lut = f16::table();
    let (w, sc) = row.split_at(k);
    let mut acc = 0f32;
    for (b, (wb, xb)) in as_i8(w).chunks_exact(BLOCK).zip(xq[..k].chunks_exact(BLOCK)).enumerate() {
        let mut isum = 0i32;
        for i in 0..BLOCK {
            isum += wb[i] as i32 * xb[i] as i32;
        }
        acc += isum as f32 * (scale(sc, b, fp16, lut) * xs[b]);
    }
    acc
}

pub fn dot_f32_scalar(row: &[u8], k: usize, fp16: bool, x: &[f32]) -> f32 {
    let lut = f16::table();
    let (w, sc) = row.split_at(k);
    let mut acc = 0f32;
    for (b, (wb, xb)) in as_i8(w).chunks_exact(BLOCK).zip(x[..k].chunks_exact(BLOCK)).enumerate() {
        let mut lanes = [0f32; 8];
        for i in 0..BLOCK {
            lanes[i % 8] += wb[i] as f32 * xb[i];
        }
        let s: f32 = lanes.iter().sum();
        acc += s * scale(sc, b, fp16, lut);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{scale, BLOCK};
    use crate::f16;
    use std::arch::x86_64::*;

    /// Same instruction recipe as the asm FAST_Q8 kernel: `vpsignb` moves
    /// the activation's sign onto the weight so `vpmaddubsw` can take
    /// |x| as its unsigned operand, `vpmaddwd` folds pairs into int32,
    /// one FMA per block applies `w_scale * x_scale`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8(row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
        let lut = f16::table();
        let nb = k / BLOCK;
        let (w, sc) = row.split_at(k);
        let wp = w.as_ptr();
        let xp = xq.as_ptr() as *const u8;
        assert!(xq.len() >= k && xs.len() >= nb);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut b = 0;
        while b + 4 <= nb {
            for j in 0..4 {
                let off = (b + j) * BLOCK;
                let wv = _mm256_loadu_si256(wp.add(off) as *const __m256i);
                let xv = _mm256_loadu_si256(xp.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(xv, xv);
                let sw = _mm256_sign_epi8(wv, xv);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones);
                let d = _mm256_set1_ps(scale(sc, b + j, fp16, lut) * xs[b + j]);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), d, acc[j]);
            }
            b += 4;
        }
        while b < nb {
            let off = b * BLOCK;
            let wv = _mm256_loadu_si256(wp.add(off) as *const __m256i);
            let xv = _mm256_loadu_si256(xp.add(off) as *const __m256i);
            let ax = _mm256_sign_epi8(xv, xv);
            let sw = _mm256_sign_epi8(wv, xv);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones);
            let d = _mm256_set1_ps(scale(sc, b, fp16, lut) * xs[b]);
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), d, acc[0]);
            b += 1;
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps(s, 1);
        let q = _mm_add_ps(lo, hi);
        let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
        _mm_cvtss_f32(q)
    }
}

/// 32-bit ARM (Raspberry Pi 2, Cortex-A7). NEON intrinsics are not stable
/// on `arm` targets, so the kernels are inline assembly; `.fpu` directives
/// let them assemble whatever `-C target-cpu` is, and the CPU is checked at
/// run time. Both use only d0-d15, which every VFP/NEON core has.
#[cfg(target_arch = "arm")]
pub(crate) mod neon {
    use super::{scale, BLOCK};
    use crate::f16;
    use std::arch::asm;

    /// K <= 16384 (model check) -> at most 512 blocks per row.
    const MAX_BLOCKS: usize = 512;

    pub const HWCAP_NEON: u32 = 1 << 12;
    pub const HWCAP_VFPV4: u32 = 1 << 16;

    /// `getauxval(AT_HWCAP)` (0 off Linux).
    pub fn hwcap() -> u32 {
        #[cfg(target_os = "linux")]
        {
            const AT_HWCAP: libc::c_ulong = 16;
            // SAFETY: getauxval has no preconditions.
            unsafe { libc::getauxval(AT_HWCAP) as u32 }
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// One iteration covers 4 blocks (128 weights). Per block, `vmull.s8` +
    /// `vmlal.s8` sum two int8 products per int16 lane (|w|,|x| <= 127, so
    /// 2 * 127^2 = 32258 fits), `vpaddl`/`vpadal`/`vpadd` reduce the block
    /// to one int32; the 4 block sums share one `vcvt` and one `vmla` with
    /// `w_scale * x_scale`. Blocks are interleaved so the in-order A7 rarely
    /// waits on a result. The fp16 scales are converted in the loop
    /// (`vcvt.f32.f16`, VFPv4); fp32 scales are loaded directly.
    macro_rules! x4_loop {
        ($fpu:literal, $load_scales:literal) => {
            concat!(
                $fpu, "\n",
                "vmov.i32 q7, #0\n",
                "2:\n",
                "pld [{w}, #320]\n",
                // block 0 -> q4, q5 (int16 pair sums)
                "vld1.8 {{d0-d3}}, [{w}]!\n",
                "vld1.8 {{d4-d7}}, [{x}]!\n",
                "vmull.s8 q4, d0, d4\n",
                "vmull.s8 q5, d2, d6\n",
                "vmlal.s8 q4, d1, d5\n",
                "vmlal.s8 q5, d3, d7\n",
                // block 1 -> q6, q5; finish block 0 -> d8
                "vld1.8 {{d0-d3}}, [{w}]!\n",
                "vld1.8 {{d4-d7}}, [{x}]!\n",
                "vpaddl.s16 q4, q4\n",
                "vmull.s8 q6, d0, d4\n",
                "vpadal.s16 q4, q5\n",
                "vmull.s8 q5, d2, d6\n",
                "vmlal.s8 q6, d1, d5\n",
                "vpadd.i32 d8, d8, d9\n",
                "vmlal.s8 q5, d3, d7\n",
                // block 2 -> q5, q6; finish block 1 -> d8 = (b0, b1)
                "vld1.8 {{d0-d3}}, [{w}]!\n",
                "vld1.8 {{d4-d7}}, [{x}]!\n",
                "vpaddl.s16 q6, q6\n",
                "vpadal.s16 q6, q5\n",
                "vmull.s8 q5, d0, d4\n",
                "vpadd.i32 d12, d12, d13\n",
                "vmlal.s8 q5, d1, d5\n",
                "vpadd.i32 d8, d8, d12\n",
                "vmull.s8 q6, d2, d6\n",
                "vmlal.s8 q6, d3, d7\n",
                // block 3 -> q6, q0; finish block 2 -> d10
                "vld1.8 {{d0-d3}}, [{w}]!\n",
                "vld1.8 {{d4-d7}}, [{x}]!\n",
                "vpaddl.s16 q5, q5\n",
                "vpadal.s16 q5, q6\n",
                "vmull.s8 q6, d0, d4\n",
                "vpadd.i32 d10, d10, d11\n",
                "vmlal.s8 q6, d1, d5\n",
                "vmull.s8 q0, d2, d6\n",
                "vmlal.s8 q0, d3, d7\n",
                // finish block 3 -> d9 = (b2, b3); q4 = 4 block sums
                "vpaddl.s16 q6, q6\n",
                "vpadal.s16 q6, q0\n",
                "vpadd.i32 d12, d12, d13\n",
                "vpadd.i32 d9, d10, d12\n",
                // q1 = 4 weight scales * 4 activation scales
                $load_scales,
                "vld1.32 {{d4-d5}}, [{xs}]!\n",
                "vcvt.f32.s32 q4, q4\n",
                "vmul.f32 q1, q1, q2\n",
                "vmla.f32 q7, q4, q1\n",
                "subs {n}, {n}, #1\n",
                "bne 2b\n",
                "vadd.f32 d14, d14, d15\n",
                "vpadd.f32 d14, d14, d14\n",
                "vmov {bits}, s28\n",
            )
        };
    }

    /// 4-block kernel; a tail of `nb % 4` blocks (never for Qwen3 shapes)
    /// goes through the scalar code.
    ///
    /// # Safety
    /// The CPU must support NEON, and VFPv4 when `fp16`.
    pub unsafe fn dot_q8_x4(row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
        let nb = k / BLOCK;
        let n4 = nb / 4;
        assert!(row.len() >= crate::model::row_stride(k, fp16) && xq.len() >= k && xs.len() >= nb);
        let mut acc = 0f32;
        if n4 > 0 {
            let bits: u32;
            macro_rules! run {
                ($code:expr) => {
                    asm!(
                        $code,
                        w = inout(reg) row.as_ptr() => _,
                        x = inout(reg) xq.as_ptr() => _,
                        s = inout(reg) row.as_ptr().add(k) => _,
                        xs = inout(reg) xs.as_ptr() => _,
                        n = inout(reg) n4 => _,
                        bits = lateout(reg) bits,
                        out("d0") _, out("d1") _, out("d2") _, out("d3") _,
                        out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                        out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                        out("d12") _, out("d13") _, out("d14") _, out("d15") _,
                        options(nostack, readonly),
                    )
                };
            }
            if fp16 {
                run!(x4_loop!(".fpu neon-vfpv4", "vld1.16 {{d0}}, [{s}]!\nvcvt.f32.f16 q1, d0\n"));
            } else {
                run!(x4_loop!(".fpu neon", "vld1.32 {{d2-d3}}, [{s}]!\n"));
            }
            acc = f32::from_bits(bits);
        }
        if nb > n4 * 4 {
            let lut = f16::table();
            let sc = &row[k..];
            for b in n4 * 4..nb {
                let mut isum = 0i32;
                for i in b * BLOCK..(b + 1) * BLOCK {
                    isum += (row[i] as i8) as i32 * xq[i] as i32;
                }
                acc += isum as f32 * (scale(sc, b, fp16, lut) * xs[b]);
            }
        }
        acc
    }

    /// Single-block kernel, used when fp16 scales meet a NEON core without
    /// VFPv4. Per block: four `vmull.s8` (exact int16 products, |w|,|x| <= 127),
    /// `vpaddl`/`vpadal` fold them into four int32 lanes, `vcvt` to f32 and
    /// one `vmla` with the block's `w_scale * x_scale` (precomputed into
    /// `ds`). Only d0-d15 are used, which every VFP/NEON core has.
    ///
    /// # Safety
    /// The CPU must support NEON.
    pub unsafe fn dot_q8(row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
        let nb = k / BLOCK;
        if nb == 0 {
            return 0.0;
        }
        assert!(nb <= MAX_BLOCKS && row.len() >= k && xq.len() >= k && xs.len() >= nb);
        let lut = f16::table();
        let sc = &row[k..];
        let mut ds = [0f32; MAX_BLOCKS];
        for (b, d) in ds[..nb].iter_mut().enumerate() {
            *d = scale(sc, b, fp16, lut) * xs[b];
        }
        let bits: u32;
        asm!(
            ".fpu neon",
            "vmov.i32 q7, #0",
            "2:",
            "pld [{w}, #256]",
            "vld1.8 {{d0-d3}}, [{w}]!",
            "vld1.8 {{d4-d7}}, [{x}]!",
            "vmull.s8 q4, d0, d4",
            "vmull.s8 q5, d1, d5",
            "vmull.s8 q6, d2, d6",
            "vmull.s8 q0, d3, d7",
            "vpaddl.s16 q4, q4",
            "vpadal.s16 q4, q5",
            "vpadal.s16 q4, q6",
            "vpadal.s16 q4, q0",
            "vcvt.f32.s32 q4, q4",
            "vld1.32 {{d10[], d11[]}}, [{ds}]!",
            "vmla.f32 q7, q4, q5",
            "subs {n}, {n}, #1",
            "bne 2b",
            "vadd.f32 d14, d14, d15",
            "vpadd.f32 d14, d14, d14",
            "vmov {bits}, s28",
            w = inout(reg) row.as_ptr() => _,
            x = inout(reg) xq.as_ptr() => _,
            ds = inout(reg) ds.as_ptr() => _,
            n = inout(reg) nb => _,
            bits = lateout(reg) bits,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            options(nostack, readonly),
        );
        f32::from_bits(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(k: usize, fp16: bool, seed: u32) -> Vec<u8> {
        let mut r = Vec::new();
        let mut s = seed;
        for _ in 0..k {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            r.push(((s >> 16) % 255) as u8 ^ 0x80);
        }
        // keep weights in -127..=127
        for b in r.iter_mut() {
            if *b == 0x80 {
                *b = 0x81;
            }
        }
        for b in 0..k / 32 {
            let v = 0.001 + b as f32 * 0.0007;
            if fp16 {
                r.extend(f16::f32_to_f16(v).to_le_bytes());
            } else {
                r.extend(v.to_le_bytes());
            }
        }
        r
    }

    #[test]
    fn kernels_match_exact_reference() {
        for &fp16 in &[true, false] {
            for &k in &[32usize, 128, 160, 224, 1024, 3072] {
                let r = row(k, fp16, k as u32);
                let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
                let mut xq = vec![0i8; k];
                let mut xs = vec![0f32; k / 32];
                quantize(&x, &mut xq, &mut xs);

                // f64 reference of the Q8_0 x Q8_0 product
                let mut w = vec![0f32; k];
                dequant_row(&r, k, fp16, &mut w);
                let want: f64 = (0..k).map(|i| w[i] as f64 * xq[i] as f64 * xs[i / 32] as f64).sum();
                for (name, dot) in variants() {
                    let got = dot(&r, k, fp16, &xq, &xs) as f64;
                    assert!((got - want).abs() < 1e-5 * want.abs().max(1.0), "{name} k={k} fp16={fp16}");
                }
                let got = Kernel::detect().dot_q8(&r, k, fp16, &xq, &xs) as f64;
                assert!((got - want).abs() < 1e-5 * want.abs().max(1.0));
                let want_f: f64 = (0..k).map(|i| w[i] as f64 * x[i] as f64).sum();
                let got_f = Kernel::detect().dot_f32(&r, k, fp16, &x) as f64;
                assert!((got_f - want_f).abs() < 1e-5 * want_f.abs().max(1.0));
            }
        }
    }

    #[test]
    fn quantize_matches_round_ties_even() {
        // Reference: the original formulation with libm-style helpers.
        let x: Vec<f32> = (0..32 * 64)
            .map(|i| match i % 7 {
                0 => (i as f32) * 0.5 - 300.0, // exact .5 ties after scaling
                1 => f32::NAN,
                _ => ((i as f32) * 1.618).sin() * (i % 13) as f32,
            })
            .collect();
        let mut q = vec![0i8; x.len()];
        let mut s = vec![0f32; x.len() / 32];
        quantize(&x, &mut q, &mut s);
        for (b, blk) in x.chunks(32).enumerate() {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert_eq!(s[b], amax * (1.0 / 127.0));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for (i, &v) in blk.iter().enumerate() {
                let want = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                assert_eq!(q[b * 32 + i], want, "block {b} value {v}");
            }
        }
    }

    #[test]
    fn quantize_bounds() {
        let x: Vec<f32> = (0..64).map(|i| i as f32 - 32.0).collect();
        let mut q = vec![0i8; 64];
        let mut s = vec![0f32; 2];
        quantize(&x, &mut q, &mut s);
        assert_eq!(q[0], -127);
        assert!(q.iter().all(|&v| v >= -127));
        let zeros = [0f32; 32];
        quantize(&zeros, &mut q[..32], &mut s[..1]);
        assert_eq!(s[0], 0.0);
        assert!(q[..32].iter().all(|&v| v == 0));
    }
}
