//! Row kernels (asm: `shared/matmul.asm`).
//!
//! Weight rows are "per-row split": all quantised weights of the row first,
//! then one scale per block of 32 (see [`WType`]):
//! * Q8_0 (`.asmbin` v1/v2): `[K int8 in -127..=127][K/32 scales]`, scales
//!   fp32 (v1) or fp16 (v2).
//! * Q4 (`.asmbin` v3, llm-rs only): `[K/2 bytes][K/32 fp16 scales]`. Byte
//!   `j` of a block holds weight `j` in its low nibble and weight `j + 16` in
//!   its high nibble, each a two's complement 4-bit value in -8..=7.
//!
//! Two matmul modes, as the asm's compile-time `FAST_Q8` switch:
//! * [`Mode::Int8`] (`FAST_Q8=1`, default): the activation vector is
//!   quantised once to Q8_0 and every block is an exact int32 dot product,
//!   scaled by `w_scale * x_scale`. AVX2 on x86-64, NEON on armv7.
//! * [`Mode::Exact`] (`FAST_Q8=0`): weights times f32 activations.

use crate::f16;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Int8,
    Exact,
}

/// Storage type of a weight matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WType {
    /// Q8_0 with fp32 block scales (`.asmbin` v1).
    Q8F32,
    /// Q8_0 with fp16 block scales (`.asmbin` v2).
    Q8F16,
    /// 4-bit weights with fp16 block scales (`.asmbin` v3).
    Q4F16,
}

impl WType {
    /// Bytes of the quantised weights of one row of `k`.
    pub fn weight_bytes(self, k: usize) -> usize {
        match self {
            WType::Q4F16 => k / 2,
            _ => k,
        }
    }

    /// Bytes of one row of `k` weights: weights then block scales.
    pub fn row_bytes(self, k: usize) -> usize {
        let scales = (k / BLOCK) * if self == WType::Q8F32 { 4 } else { 2 };
        self.weight_bytes(k) + scales
    }

    pub fn fp16_scales(self) -> bool {
        self != WType::Q8F32
    }

    pub fn name(self) -> &'static str {
        match self {
            WType::Q8F32 => "q8 (fp32 scales)",
            WType::Q8F16 => "q8",
            WType::Q4F16 => "q4",
        }
    }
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

/// The 32 weights of Q4 block `b` (16 packed bytes) as int8.
#[inline(always)]
fn q4_block(w: &[u8], b: usize) -> [i8; BLOCK] {
    let mut out = [0i8; BLOCK];
    for (j, &byte) in w[b * 16..b * 16 + 16].iter().enumerate() {
        out[j] = ((byte << 4) as i8) >> 4;
        out[j + 16] = (byte as i8) >> 4;
    }
    out
}

/// Packs 32 values in -8..=7 into a Q4 block (inverse of [`q4_block`]).
pub fn q4_pack(q: &[i8; BLOCK], out: &mut [u8]) {
    for j in 0..16 {
        out[j] = (q[j] as u8 & 0x0F) | ((q[j + 16] as u8) << 4);
    }
}

/// `out[i] = w[i] * scale[i / 32]` for one row of K weights.
pub fn dequant_row(row: &[u8], k: usize, wt: WType, out: &mut [f32]) {
    let lut = f16::table();
    let (w, sc) = row.split_at(wt.weight_bytes(k));
    for (b, o) in out[..k].chunks_exact_mut(BLOCK).enumerate() {
        let s = scale(sc, b, wt.fp16_scales(), lut);
        let q = block(w, b, wt);
        for (o, &q) in o.iter_mut().zip(&q) {
            *o = q as f32 * s;
        }
    }
}

/// Weights of block `b` as int8, for either storage type.
#[inline(always)]
fn block(w: &[u8], b: usize, wt: WType) -> [i8; BLOCK] {
    match wt {
        WType::Q4F16 => q4_block(w, b),
        _ => as_i8(&w[b * BLOCK..(b + 1) * BLOCK]).try_into().unwrap(),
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
        // armv7 (NaN rules). Same results: a NaN never wins `>` here, and
        // stays NaN below (cast to 0).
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

/// Picks the row kernels once; the choice is fixed for the process.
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

    /// Portable kernels only (for tests comparing them).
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

    /// Dot product of one weight row with a Q8_0-quantised activation.
    #[inline]
    pub fn dot_q8(&self, row: &[u8], k: usize, wt: WType, xq: &[i8], xs: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 + FMA presence checked in `detect`.
            return unsafe {
                match wt {
                    WType::Q4F16 => avx2::dot_q4(row, k, xq, xs),
                    _ => avx2::dot_q8(row, k, wt.fp16_scales(), xq, xs),
                }
            };
        }
        #[cfg(target_arch = "arm")]
        if self.neon {
            // SAFETY: NEON checked in `detect`; the fp16-scale kernels run
            // only with VFPv4.
            unsafe {
                match wt {
                    WType::Q8F32 => return neon::dot_q8_x4(row, k, false, xq, xs),
                    WType::Q8F16 if self.vfpv4 => return neon::dot_q8_x4(row, k, true, xq, xs),
                    WType::Q8F16 => return neon::dot_q8(row, k, true, xq, xs),
                    WType::Q4F16 if self.vfpv4 => return neon::dot_q4_x4(row, k, xq, xs),
                    WType::Q4F16 => {}
                }
            }
        }
        dot_q8_scalar(row, k, wt, xq, xs)
    }

    /// Dot product of one weight row with f32 activations.
    #[inline]
    pub fn dot_f32(&self, row: &[u8], k: usize, wt: WType, x: &[f32]) -> f32 {
        dot_f32_scalar(row, k, wt, x)
    }

    /// `sum(a[i] * b[i])` over f32 vectors (attention scores). LLVM does
    /// not vectorise f32 loops for armv7 NEON (it is not IEEE exact), so
    /// there the scalar loop runs on VFP; lengths that are a multiple of 16
    /// use a NEON kernel instead (denormals flush to zero). Elsewhere this
    /// is [`math::dot`](crate::math::dot).
    #[inline]
    pub fn fdot(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "arm")]
        if self.neon && a.len() % 16 == 0 && a.len() == b.len() && !a.is_empty() {
            // SAFETY: NEON checked in `detect`; lengths checked above.
            return unsafe { neon::fdot(a, b) };
        }
        crate::math::dot(a, b)
    }

    /// `dst += alpha * src` (attention values); NEON for lengths that are a
    /// multiple of 8, as [`Kernel::fdot`].
    #[inline]
    pub fn faxpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        #[cfg(target_arch = "arm")]
        if self.neon && dst.len() % 8 == 0 && dst.len() == src.len() && !dst.is_empty() {
            // SAFETY: NEON checked in `detect`; lengths checked above.
            return unsafe { neon::faxpy(dst, src, alpha) };
        }
        crate::math::saxpy(dst, src, alpha)
    }
}

/// Every kernel set this CPU can run, by name (tests and `kbench`). On ARM,
/// `neon-x1` is what a NEON core without VFPv4 gets.
#[doc(hidden)]
pub fn variants() -> Vec<(&'static str, Kernel)> {
    #[allow(unused_mut)]
    let mut v = vec![("scalar", Kernel::scalar())];
    let det = Kernel::detect();
    #[cfg(target_arch = "x86_64")]
    if det.avx2 {
        v.push(("avx2", det));
    }
    #[cfg(target_arch = "arm")]
    if det.neon {
        v.push(("neon-x1", Kernel { vfpv4: false, ..det }));
        if det.vfpv4 {
            v.push(("neon-x4", det));
        }
    }
    v
}

pub fn dot_q8_scalar(row: &[u8], k: usize, wt: WType, xq: &[i8], xs: &[f32]) -> f32 {
    let lut = f16::table();
    let (w, sc) = row.split_at(wt.weight_bytes(k));
    let mut acc = 0f32;
    for (b, xb) in xq[..k].chunks_exact(BLOCK).enumerate() {
        let wb = block(w, b, wt);
        let mut isum = 0i32;
        for i in 0..BLOCK {
            isum += wb[i] as i32 * xb[i] as i32;
        }
        acc += isum as f32 * (scale(sc, b, wt.fp16_scales(), lut) * xs[b]);
    }
    acc
}

pub fn dot_f32_scalar(row: &[u8], k: usize, wt: WType, x: &[f32]) -> f32 {
    let lut = f16::table();
    let (w, sc) = row.split_at(wt.weight_bytes(k));
    let mut acc = 0f32;
    for (b, xb) in x[..k].chunks_exact(BLOCK).enumerate() {
        let wb = block(w, b, wt);
        let mut lanes = [0f32; 8];
        for i in 0..BLOCK {
            lanes[i % 8] += wb[i] as f32 * xb[i];
        }
        let s: f32 = lanes.iter().sum();
        acc += s * scale(sc, b, wt.fp16_scales(), lut);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{scale, BLOCK};
    use crate::f16;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(acc: [__m256; 4]) -> f32 {
        let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps(s, 1);
        let q = _mm_add_ps(lo, hi);
        let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
        _mm_cvtss_f32(q)
    }

    /// int8 weights `wv` . int8 activations `xv` as 8 int32 lanes:
    /// `vpsignb` moves the activation's sign onto the weight so
    /// `vpmaddubsw` can take |x| as its unsigned operand, `vpmaddwd` folds
    /// pairs into int32 (the asm FAST_Q8 recipe).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn idot(wv: __m256i, xv: __m256i) -> __m256 {
        let ax = _mm256_sign_epi8(xv, xv);
        let sw = _mm256_sign_epi8(wv, xv);
        _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), _mm256_set1_epi16(1)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8(row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
        let lut = f16::table();
        let nb = k / BLOCK;
        let (w, sc) = row.split_at(k);
        assert!(xq.len() >= k && xs.len() >= nb);
        let (wp, xp) = (w.as_ptr(), xq.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nb {
            let wv = _mm256_loadu_si256(wp.add(b * BLOCK) as *const __m256i);
            let xv = _mm256_loadu_si256(xp.add(b * BLOCK) as *const __m256i);
            let d = _mm256_set1_ps(scale(sc, b, fp16, lut) * xs[b]);
            acc[b % 4] = _mm256_fmadd_ps(idot(wv, xv), d, acc[b % 4]);
        }
        hsum(acc)
    }

    /// Q4 rows: 16 packed bytes per block are split into low nibbles
    /// (weights 0..16) and high nibbles (16..32), sign-extended from 4 bits
    /// with `(n ^ 8) - 8`, then the same int8 product as Q8.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4(row: &[u8], k: usize, xq: &[i8], xs: &[f32]) -> f32 {
        let lut = f16::table();
        let nb = k / BLOCK;
        let (w, sc) = row.split_at(k / 2);
        assert!(w.len() >= nb * 16 && xq.len() >= k && xs.len() >= nb);
        let (wp, xp) = (w.as_ptr(), xq.as_ptr());
        let low = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nb {
            let raw = _mm_loadu_si128(wp.add(b * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, low);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), low);
            let n = _mm256_set_m128i(hi, lo);
            let wv = _mm256_sub_epi8(_mm256_xor_si256(n, eight), eight);
            let xv = _mm256_loadu_si256(xp.add(b * BLOCK) as *const __m256i);
            let d = _mm256_set1_ps(scale(sc, b, true, lut) * xs[b]);
            acc[b % 4] = _mm256_fmadd_ps(idot(wv, xv), d, acc[b % 4]);
        }
        hsum(acc)
    }
}

/// 32-bit ARM (Raspberry Pi 2, Cortex-A7). NEON intrinsics are not stable
/// on `arm` targets, so the kernels are inline assembly; `.fpu` directives
/// let them assemble whatever `-C target-cpu` is, and the CPU is checked at
/// run time. All use only d0-d15, which every VFP/NEON core has.
#[cfg(target_arch = "arm")]
pub(crate) mod neon {
    use super::{dot_q8_scalar, scale, WType, BLOCK};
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

    /// Q8 weight load: 32 int8 into d0-d3.
    macro_rules! load_q8 {
        () => {
            "vld1.8 {{d0-d3}}, [{w}]!\n"
        };
    }

    /// Q4 weight load: 16 packed bytes into q0, then weights 16..32 =
    /// high nibbles (arithmetic shift right) into q1 and weights 0..16 =
    /// low nibbles (shift left, arithmetic shift right) into q0, so d0-d3
    /// hold the block as int8 exactly like a Q8 load.
    macro_rules! load_q4 {
        () => {
            "vld1.8 {{d0-d1}}, [{w}]!\nvshr.s8 q1, q0, #4\nvshl.i8 q0, q0, #4\nvshr.s8 q0, q0, #4\n"
        };
    }

    /// One iteration covers 4 blocks (128 weights). Per block, `vmull.s8` +
    /// `vmlal.s8` sum two int8 products per int16 lane (|w|,|x| <= 127, so
    /// 2 * 127^2 = 32258 fits), `vpaddl`/`vpadal`/`vpadd` reduce the block
    /// to one int32; the 4 block sums share one `vcvt` and one `vmla` with
    /// `w_scale * x_scale`. Blocks are interleaved so the in-order A7 rarely
    /// waits on a result. fp16 scales are converted in the loop
    /// (`vcvt.f32.f16`, VFPv4); fp32 scales are loaded directly.
    macro_rules! x4_loop {
        ($fpu:literal, $load_w:expr, $load_scales:expr) => {
            concat!(
                $fpu, "\n",
                "vmov.i32 q7, #0\n",
                "2:\n",
                "pld [{w}, #320]\n",
                // block 0 -> q4, q5 (int16 pair sums)
                $load_w,
                "vld1.8 {{d4-d7}}, [{x}]!\n",
                "vmull.s8 q4, d0, d4\n",
                "vmull.s8 q5, d2, d6\n",
                "vmlal.s8 q4, d1, d5\n",
                "vmlal.s8 q5, d3, d7\n",
                // block 1 -> q6, q5; finish block 0 -> d8
                $load_w,
                "vld1.8 {{d4-d7}}, [{x}]!\n",
                "vpaddl.s16 q4, q4\n",
                "vmull.s8 q6, d0, d4\n",
                "vpadal.s16 q4, q5\n",
                "vmull.s8 q5, d2, d6\n",
                "vmlal.s8 q6, d1, d5\n",
                "vpadd.i32 d8, d8, d9\n",
                "vmlal.s8 q5, d3, d7\n",
                // block 2 -> q5, q6; finish block 1 -> d8 = (b0, b1)
                $load_w,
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
                $load_w,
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

    /// fp16 scale load: 4 halves into d0, converted to f32 in q1 (VFPv4).
    macro_rules! fp16_scales {
        () => {
            "vld1.16 {{d0}}, [{s}]!\nvcvt.f32.f16 q1, d0\n"
        };
    }

    /// Runs an `x4_loop` over `n4` groups of 4 blocks; `s` = first scale.
    macro_rules! run_x4 {
        ($code:expr, $w:expr, $s:expr, $xq:expr, $xs:expr, $n4:expr) => {{
            let bits: u32;
            asm!(
                $code,
                w = inout(reg) $w => _,
                x = inout(reg) $xq => _,
                s = inout(reg) $s => _,
                xs = inout(reg) $xs => _,
                n = inout(reg) $n4 => _,
                bits = lateout(reg) bits,
                out("d0") _, out("d1") _, out("d2") _, out("d3") _,
                out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                out("d12") _, out("d13") _, out("d14") _, out("d15") _,
                options(nostack, readonly),
            );
            f32::from_bits(bits)
        }};
    }

    /// Blocks `from..` of a row through the scalar code (the `nb % 4` tail;
    /// never used for Qwen3 shapes).
    fn tail(row: &[u8], k: usize, wt: WType, xq: &[i8], xs: &[f32], from: usize) -> f32 {
        let nb = k / BLOCK;
        if from == nb {
            return 0.0;
        }
        // Score only the tail blocks: zero the activation scales before them.
        let mut xs_tail = [0f32; MAX_BLOCKS];
        xs_tail[from..nb].copy_from_slice(&xs[from..nb]);
        dot_q8_scalar(row, k, wt, xq, &xs_tail[..nb])
    }

    /// 4-block Q8 kernel.
    ///
    /// # Safety
    /// The CPU must support NEON, and VFPv4 when `fp16`.
    pub unsafe fn dot_q8_x4(row: &[u8], k: usize, fp16: bool, xq: &[i8], xs: &[f32]) -> f32 {
        let wt = if fp16 { WType::Q8F16 } else { WType::Q8F32 };
        let (nb, n4) = (k / BLOCK, k / BLOCK / 4);
        assert!(nb <= MAX_BLOCKS && row.len() >= wt.row_bytes(k) && xq.len() >= k && xs.len() >= nb);
        let mut acc = 0f32;
        if n4 > 0 {
            let (w, s) = (row.as_ptr(), row.as_ptr().add(k));
            acc = if fp16 {
                run_x4!(x4_loop!(".fpu neon-vfpv4", load_q8!(), fp16_scales!()), w, s, xq.as_ptr(), xs.as_ptr(), n4)
            } else {
                run_x4!(
                    x4_loop!(".fpu neon", load_q8!(), "vld1.32 {{d2-d3}}, [{s}]!\n"),
                    w,
                    s,
                    xq.as_ptr(),
                    xs.as_ptr(),
                    n4
                )
            };
        }
        acc + tail(row, k, wt, xq, xs, n4 * 4)
    }

    /// 4-block Q4 kernel: the Q8 kernel with a nibble-unpacking load.
    ///
    /// # Safety
    /// The CPU must support NEON and VFPv4.
    pub unsafe fn dot_q4_x4(row: &[u8], k: usize, xq: &[i8], xs: &[f32]) -> f32 {
        let wt = WType::Q4F16;
        let (nb, n4) = (k / BLOCK, k / BLOCK / 4);
        assert!(nb <= MAX_BLOCKS && row.len() >= wt.row_bytes(k) && xq.len() >= k && xs.len() >= nb);
        let mut acc = 0f32;
        if n4 > 0 {
            let (w, s) = (row.as_ptr(), row.as_ptr().add(k / 2));
            acc = run_x4!(x4_loop!(".fpu neon-vfpv4", load_q4!(), fp16_scales!()), w, s, xq.as_ptr(), xs.as_ptr(), n4);
        }
        acc + tail(row, k, wt, xq, xs, n4 * 4)
    }

    /// f32 dot product, 16 per iteration into 4 accumulators.
    ///
    /// # Safety
    /// The CPU must support NEON; `a.len() == b.len()`, a non-zero multiple of 16.
    pub unsafe fn fdot(a: &[f32], b: &[f32]) -> f32 {
        assert!(a.len() == b.len() && a.len() % 16 == 0 && !a.is_empty());
        let bits: u32;
        asm!(
            ".fpu neon",
            "vmov.i32 q4, #0",
            "vmov.i32 q5, #0",
            "vmov.i32 q6, #0",
            "vmov.i32 q7, #0",
            "2:",
            "vld1.32 {{d0-d3}}, [{a}]!",
            "vld1.32 {{d4-d7}}, [{b}]!",
            "vmla.f32 q4, q0, q2",
            "vmla.f32 q5, q1, q3",
            "vld1.32 {{d0-d3}}, [{a}]!",
            "vld1.32 {{d4-d7}}, [{b}]!",
            "vmla.f32 q6, q0, q2",
            "vmla.f32 q7, q1, q3",
            "subs {n}, {n}, #1",
            "bne 2b",
            "vadd.f32 q4, q4, q5",
            "vadd.f32 q6, q6, q7",
            "vadd.f32 q4, q4, q6",
            "vadd.f32 d8, d8, d9",
            "vpadd.f32 d8, d8, d8",
            "vmov {bits}, s16",
            a = inout(reg) a.as_ptr() => _,
            b = inout(reg) b.as_ptr() => _,
            n = inout(reg) a.len() / 16 => _,
            bits = lateout(reg) bits,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            options(nostack, readonly),
        );
        f32::from_bits(bits)
    }

    /// `dst += alpha * src`, 8 per iteration.
    ///
    /// # Safety
    /// The CPU must support NEON; `dst.len() == src.len()`, a non-zero multiple of 8.
    pub unsafe fn faxpy(dst: &mut [f32], src: &[f32], alpha: f32) {
        assert!(dst.len() == src.len() && dst.len() % 8 == 0 && !dst.is_empty());
        asm!(
            ".fpu neon",
            "vdup.32 q2, {alpha}",
            "2:",
            "vld1.32 {{d0-d3}}, [{s}]!",
            "vld1.32 {{d8-d11}}, [{d}]",
            "vmla.f32 q4, q0, q2",
            "vmla.f32 q5, q1, q2",
            "vst1.32 {{d8-d11}}, [{d}]!",
            "subs {n}, {n}, #1",
            "bne 2b",
            alpha = in(reg) alpha.to_bits(),
            s = inout(reg) src.as_ptr() => _,
            d = inout(reg) dst.as_mut_ptr() => _,
            n = inout(reg) dst.len() / 8 => _,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            options(nostack),
        );
    }

    /// Single-block Q8 kernel, used when fp16 scales meet a NEON core
    /// without VFPv4. Per block: four `vmull.s8`, `vpaddl`/`vpadal` into
    /// four int32 lanes, `vcvt` to f32 and one `vmla` with the block's
    /// `w_scale * x_scale` (precomputed into `ds`).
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

    /// A random row of `k` weights of type `wt` (Q4 weights in -8..=7, Q8
    /// in -127..=127) with small positive scales.
    pub(crate) fn row(k: usize, wt: WType, seed: u32) -> Vec<u8> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            s >> 16
        };
        let mut r = Vec::new();
        match wt {
            WType::Q4F16 => {
                for _ in 0..k / BLOCK {
                    let mut q = [0i8; BLOCK];
                    for v in q.iter_mut() {
                        *v = (next() % 16) as i8 - 8;
                    }
                    let mut packed = [0u8; 16];
                    q4_pack(&q, &mut packed);
                    r.extend(packed);
                }
            }
            _ => {
                for _ in 0..k {
                    r.push(((next() % 255) as i32 - 127) as i8 as u8);
                }
            }
        }
        for b in 0..k / 32 {
            let v = 0.001 + b as f32 * 0.0007;
            if wt.fp16_scales() {
                r.extend(f16::f32_to_f16(v).to_le_bytes());
            } else {
                r.extend(v.to_le_bytes());
            }
        }
        assert_eq!(r.len(), wt.row_bytes(k));
        r
    }

    #[test]
    fn q4_pack_round_trip() {
        let q: [i8; BLOCK] = std::array::from_fn(|i| (i as i8 % 16) - 8);
        let mut packed = [0u8; 16];
        q4_pack(&q, &mut packed);
        assert_eq!(q4_block(&packed, 0), q);
    }

    #[test]
    fn kernels_match_exact_reference() {
        for wt in [WType::Q8F16, WType::Q8F32, WType::Q4F16] {
            for &k in &[32usize, 128, 160, 224, 1024, 3072] {
                let r = row(k, wt, k as u32);
                let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
                let mut xq = vec![0i8; k];
                let mut xs = vec![0f32; k / 32];
                quantize(&x, &mut xq, &mut xs);

                // f64 reference of the quantised product
                let mut w = vec![0f32; k];
                dequant_row(&r, k, wt, &mut w);
                let want: f64 = (0..k).map(|i| w[i] as f64 * xq[i] as f64 * xs[i / 32] as f64).sum();
                for (name, kern) in variants() {
                    let got = kern.dot_q8(&r, k, wt, &xq, &xs) as f64;
                    assert!((got - want).abs() < 1e-5 * want.abs().max(1.0), "{name} k={k} {wt:?}");
                }
                let want_f: f64 = (0..k).map(|i| w[i] as f64 * x[i] as f64).sum();
                let got_f = Kernel::detect().dot_f32(&r, k, wt, &x) as f64;
                assert!((got_f - want_f).abs() < 1e-5 * want_f.abs().max(1.0), "exact k={k} {wt:?}");
            }
        }
    }

    #[test]
    fn f32_kernels_match_scalar() {
        for &n in &[8usize, 16, 24, 128, 136, 1024] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos() * 2.0).collect();
            let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
            for (name, kern) in variants() {
                let got = kern.fdot(&a, &b) as f64;
                assert!((got - want).abs() < 1e-5 * want.abs().max(1.0), "{name} fdot n={n}");
                let mut d = b.clone();
                kern.faxpy(&mut d, &a, -0.75);
                for i in 0..n {
                    assert_eq!(d[i], b[i] + -0.75 * a[i], "{name} faxpy n={n} i={i}");
                }
            }
        }
    }

    #[test]
    fn quantize_matches_round_ties_even() {
        // Reference: the original formulation with libm-style helpers.
        let x: Vec<f32> = (0..32 * 64)
            .map(|i| match i % 7 {
                0 => (i as f32) * 0.5 - 300.0,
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
