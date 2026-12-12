//! Qwen3 forward pass (asm: `transformer_forward` / `gqa_attn_range` in
//! `shared/transformer.asm`, `tp_matmul_q8_0` / `tp_gqa_attn` in
//! `shared/threads.asm`).
//!
//! Per token: Q8_0 embedding row -> for each layer { RMSNorm -> fused
//! Q/K/V matmul -> per-head QK-Norm -> split-half RoPE -> KV-cache ->
//! parallel GQA attention -> O-proj + residual -> RMSNorm -> fused
//! gate/up matmul -> SwiGLU -> down-proj + residual } -> final RMSNorm ->
//! tied LM head.
//!
//! Unlike the asm, which prefills one token at a time, [`Engine::forward_batch`]
//! runs up to `batch` consecutive tokens through each layer together: every
//! weight row is read from memory once and applied to all of them. Each row
//! dot product and every per-token step are computed exactly as for a single
//! token, so the results are bit-identical to token-by-token processing.

use crate::math::{self, rmsnorm, rmsnorm_inplace, rope_apply, rope_cos_sin, silu_mul, softmax, vec_add};
use crate::model::{Model, ModelError};
use crate::pool::{split, Pool, SyncPtr};
use crate::q8::{self, Kernel, Mode, WType};

/// Default number of prompt tokens per prefill batch.
pub const DEFAULT_BATCH: usize = 16;

/// Scratch buffers, each sized for `batch` tokens laid out one after the
/// other; separate from [`Engine`]'s read-only parts so a method can borrow
/// one buffer mutably while reading the model.
struct Bufs {
    x: Vec<f32>,
    xb: Vec<f32>,
    /// Per token: q | k | v, filled by one fused matmul.
    qkv: Vec<f32>,
    att_out: Vec<f32>,
    /// Private score row per (token, head): `batch * n_heads * max_seq`.
    att_scr: Vec<f32>,
    /// Per token: gate | up, filled by one fused matmul.
    gate_up: Vec<f32>,
    logits: Vec<f32>,
    xq: Vec<i8>,
    xs: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Head-major caches: `[layer][kv_head][pos][head_dim]`, so the
    /// timesteps one head reads are contiguous.
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

pub struct Engine<'m> {
    m: &'m Model,
    pool: Pool,
    kernel: Kernel,
    mode: Mode,
    max_seq: usize,
    batch: usize,
    inv_freq: Vec<f64>,
    b: Bufs,
}

/// One batched matmul: rows of the listed matrices times `n` vectors.
struct MatJob<'a> {
    /// `(file offset, rows)` of matrices with `k` columns, concatenated.
    segs: &'a [(usize, usize)],
    k: usize,
    /// Vector `v` is `x[v * x_stride..][..k]`.
    x: &'a [f32],
    x_stride: usize,
    n: usize,
    /// Row `r` of vector `v` goes to `out[v * out_stride + r]`.
    out_stride: usize,
}

impl<'m> Engine<'m> {
    /// `max_seq` 0 or larger than the header's limit uses the header's.
    pub fn new(m: &'m Model, max_seq: usize, threads: usize, mode: Mode) -> Result<Engine<'m>, ModelError> {
        Engine::with_options(m, max_seq, threads, mode, Kernel::detect(), DEFAULT_BATCH)
    }

    pub fn with_kernel(
        m: &'m Model,
        max_seq: usize,
        threads: usize,
        mode: Mode,
        kernel: Kernel,
    ) -> Result<Engine<'m>, ModelError> {
        Engine::with_options(m, max_seq, threads, mode, kernel, DEFAULT_BATCH)
    }

    /// `batch` (>= 1) is the most tokens one [`Engine::forward_batch`] call
    /// takes; scratch memory grows linearly with it.
    pub fn with_options(
        m: &'m Model,
        max_seq: usize,
        threads: usize,
        mode: Mode,
        kernel: Kernel,
        batch: usize,
    ) -> Result<Engine<'m>, ModelError> {
        let c = &m.cfg;
        let max_seq = if max_seq == 0 || max_seq > c.max_seq_len { c.max_seq_len } else { max_seq };
        let batch = batch.clamp(1, max_seq);
        let too_big = || ModelError("error: KV-cache does not fit in the address space (lower -c)".into());
        let cache = c
            .n_layers
            .checked_mul(max_seq)
            .and_then(|v| v.checked_mul(c.kv_dim))
            // A Vec holds at most isize::MAX bytes (2 GiB on 32-bit ARM).
            .filter(|&v| v <= isize::MAX as usize / 4)
            .ok_or_else(too_big)?;
        let scr = batch
            .checked_mul(c.n_heads)
            .and_then(|v| v.checked_mul(max_seq))
            .filter(|&v| v <= isize::MAX as usize / 4)
            .ok_or_else(too_big)?;
        let max_k = c.dim.max(c.hidden_dim).max(c.q_dim);
        let half = c.head_dim / 2;
        let b = Bufs {
            x: vec![0.0; batch * c.dim],
            xb: vec![0.0; batch * c.dim],
            qkv: vec![0.0; batch * (c.q_dim + 2 * c.kv_dim)],
            att_out: vec![0.0; batch * c.q_dim],
            att_scr: vec![0.0; scr],
            gate_up: vec![0.0; batch * 2 * c.hidden_dim],
            logits: vec![0.0; c.vocab_size],
            xq: vec![0; batch * max_k],
            xs: vec![0.0; batch * max_k / q8::BLOCK],
            cos: vec![0.0; batch * half],
            sin: vec![0.0; batch * half],
            k_cache: vec![0.0; cache],
            v_cache: vec![0.0; cache],
        };
        Ok(Engine {
            m,
            pool: Pool::new(threads),
            kernel,
            mode,
            max_seq,
            batch,
            inv_freq: math::rope_inv_freq(c.head_dim, c.rope_theta),
            b,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    pub fn kernel_name(&self) -> &'static str {
        match self.mode {
            Mode::Int8 => self.kernel.name(),
            Mode::Exact => "exact-f32",
        }
    }

    /// Logits of the last forward pass run with `compute_logits`.
    pub fn logits(&self) -> &[f32] {
        &self.b.logits
    }

    /// Runs token `token` at position `pos` (< `max_seq`), storing its K/V.
    /// Logits are computed only when `compute_logits`.
    pub fn forward(&mut self, token: u32, pos: usize, compute_logits: bool) {
        self.forward_batch(&[token], pos, compute_logits);
    }

    /// Runs `tokens` (1..=`batch` of them) at positions `pos..pos + n`,
    /// storing their K/V; each token attends to every position up to its
    /// own. With `compute_logits`, leaves the logits of the last token.
    pub fn forward_batch(&mut self, tokens: &[u32], pos: usize, compute_logits: bool) {
        let m = self.m;
        let c = &m.cfg;
        let data = m.bytes();
        let (et, lt) = (m.emb_type, m.layer_type);
        let n = tokens.len();
        assert!((1..=self.batch).contains(&n), "batch of {n} tokens, engine takes 1..={}", self.batch);
        assert!(pos + n <= self.max_seq, "positions {pos}..{} beyond KV-cache length {}", pos + n, self.max_seq);

        let (dim, qd, kvd, hd, hid) = (c.dim, c.q_dim, c.kv_dim, c.head_dim, c.hidden_dim);
        let qkv_dim = qd + 2 * kvd;
        let half = hd / 2;

        // 1. Embedding rows and RoPE cos/sin (shared by every layer)
        let ers = et.row_bytes(dim);
        for (i, &t) in tokens.iter().enumerate() {
            assert!((t as usize) < c.vocab_size, "token {t} outside the vocabulary");
            let e = m.embed + t as usize * ers;
            q8::dequant_row(&data[e..e + ers], dim, et, &mut self.b.x[i * dim..(i + 1) * dim]);
            let (cs, sn) = (&mut self.b.cos[i * half..(i + 1) * half], &mut self.b.sin[i * half..(i + 1) * half]);
            rope_cos_sin(cs, sn, &self.inv_freq, pos + i);
        }

        for (l, layer) in m.layers.iter().enumerate() {
            let o = &layer.off;
            let b = &mut self.b;

            for i in 0..n {
                let r = i * dim..(i + 1) * dim;
                rmsnorm(&mut b.xb[r.clone()], &b.x[r], &layer.in_norm, c.rms_eps);
            }
            let job =
                MatJob { segs: &[(o.q, qd), (o.k, kvd), (o.v, kvd)], k: dim, x: &b.xb, x_stride: dim, n, out_stride: qkv_dim };
            matmul(&self.pool, self.kernel, self.mode, data, lt, &job, &mut b.qkv, &mut b.xq, &mut b.xs);

            let layer_base = l * c.n_kv_heads * self.max_seq * hd;
            for i in 0..n {
                let (q, kv) = b.qkv[i * qkv_dim..(i + 1) * qkv_dim].split_at_mut(qd);
                let (k, v) = kv.split_at_mut(kvd);
                for h in q.chunks_exact_mut(hd) {
                    rmsnorm_inplace(h, &layer.q_norm, c.rms_eps);
                }
                for h in k.chunks_exact_mut(hd) {
                    rmsnorm_inplace(h, &layer.k_norm, c.rms_eps);
                }
                let (cs, sn) = (&b.cos[i * half..(i + 1) * half], &b.sin[i * half..(i + 1) * half]);
                rope_apply(q, cs, sn, hd);
                rope_apply(k, cs, sn, hd);

                // KV-cache store at [l][kv_h][pos + i]
                for kh in 0..c.n_kv_heads {
                    let dst = layer_base + (kh * self.max_seq + pos + i) * hd;
                    b.k_cache[dst..dst + hd].copy_from_slice(&k[kh * hd..(kh + 1) * hd]);
                    b.v_cache[dst..dst + hd].copy_from_slice(&v[kh * hd..(kh + 1) * hd]);
                }
            }

            self.attention(l, pos, n);

            let b = &mut self.b;
            let job = MatJob { segs: &[(o.o, dim)], k: qd, x: &b.att_out, x_stride: qd, n, out_stride: dim };
            matmul(&self.pool, self.kernel, self.mode, data, lt, &job, &mut b.xb, &mut b.xq, &mut b.xs);
            vec_add(&mut b.x[..n * dim], &b.xb[..n * dim]);

            for i in 0..n {
                let r = i * dim..(i + 1) * dim;
                rmsnorm(&mut b.xb[r.clone()], &b.x[r], &layer.post_norm, c.rms_eps);
            }
            let job =
                MatJob { segs: &[(o.gate, hid), (o.up, hid)], k: dim, x: &b.xb, x_stride: dim, n, out_stride: 2 * hid };
            matmul(&self.pool, self.kernel, self.mode, data, lt, &job, &mut b.gate_up, &mut b.xq, &mut b.xs);
            for gu in b.gate_up[..n * 2 * hid].chunks_exact_mut(2 * hid) {
                let (gate, up) = gu.split_at_mut(hid);
                silu_mul(gate, up);
            }
            // down_proj reads each token's gate half: stride 2 * hidden_dim
            let job = MatJob { segs: &[(o.down, dim)], k: hid, x: &b.gate_up, x_stride: 2 * hid, n, out_stride: dim };
            matmul(&self.pool, self.kernel, self.mode, data, lt, &job, &mut b.xb, &mut b.xq, &mut b.xs);
            vec_add(&mut b.x[..n * dim], &b.xb[..n * dim]);
        }

        if compute_logits {
            let b = &mut self.b;
            let last = &mut b.x[(n - 1) * dim..n * dim];
            rmsnorm_inplace(last, &m.final_norm, c.rms_eps);
            let job = MatJob { segs: &[(m.embed, c.vocab_size)], k: dim, x: last, x_stride: dim, n: 1, out_stride: 0 };
            matmul(&self.pool, self.kernel, self.mode, data, et, &job, &mut b.logits, &mut b.xq, &mut b.xs);
        }
    }

    /// GQA attention for every (token, query head) pair; token `i` of the
    /// batch covers positions `0..=pos + i`. Query head `h` reads KV head
    /// `h / (n_heads / n_kv_heads)`. Work is split by (token, KV head): the
    /// query heads sharing a KV head are done together, so each K/V row is
    /// read once per group instead of once per query head. The dot products
    /// and value sums use [`Kernel::fdot`] / [`Kernel::faxpy`] (NEON on
    /// armv7, where attention dominates decode at long context). Each head's
    /// result does not depend on the batch or thread split.
    fn attention(&mut self, l: usize, pos: usize, n: usize) {
        let c = &self.m.cfg;
        let (hd, max_seq, n_heads, n_kv) = (c.head_dim, self.max_seq, c.n_heads, c.n_kv_heads);
        let qkv_dim = c.q_dim + 2 * c.kv_dim;
        let q_dim = c.q_dim;
        let group = n_heads / n_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let b = &mut self.b;
        let qkv = &b.qkv[..];
        let layer_base = l * n_kv * max_seq * hd;
        let (kc, vc) = (&b.k_cache[..], &b.v_cache[..]);
        let out = SyncPtr(b.att_out.as_mut_ptr());
        let scr = SyncPtr(b.att_scr.as_mut_ptr());
        let kernel = self.kernel;

        self.pool.run(&|tid, nt| {
            let (j0, j1) = split(n * n_kv, tid, nt, 1);
            for j in j0..j1 {
                let (i, kh) = (j / n_kv, j % n_kv);
                let len = pos + i + 1;
                let h0 = kh * group;
                // SAFETY: pair (i, kh) owns query heads h0..h0 + group of
                // token i: att_out[i*q_dim + h0*hd..][..group*hd] and their
                // score rows att_scr[(i*n_heads + h0)*max_seq..][..group*max_seq]
                // (inside the batch*n_heads*max_seq buffer); workers get
                // disjoint j ranges.
                let (out, s) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(out.get().add(i * q_dim + h0 * hd), group * hd),
                        std::slice::from_raw_parts_mut(scr.get().add((i * n_heads + h0) * max_seq), group * max_seq),
                    )
                };
                let q = &qkv[i * qkv_dim + h0 * hd..][..group * hd];
                let base = layer_base + kh * max_seq * hd;
                for t in 0..len {
                    let k = &kc[base + t * hd..][..hd];
                    for (g, qh) in q.chunks_exact(hd).enumerate() {
                        s[g * max_seq + t] = kernel.fdot(qh, k) * scale;
                    }
                }
                for g in 0..group {
                    softmax(&mut s[g * max_seq..][..len]);
                }
                out.fill(0.0);
                for t in 0..len {
                    let v = &vc[base + t * hd..][..hd];
                    for (g, oh) in out.chunks_exact_mut(hd).enumerate() {
                        kernel.faxpy(oh, v, s[g * max_seq + t]);
                    }
                }
            }
        });
    }
}

/// Runs a [`MatJob`] on the pool. Rows are split across workers; each worker
/// streams its rows once and applies every row to all `n` vectors while it
/// is still in cache. The asm relies on q/k/v and gate/up being adjacent in
/// the file; listing them as segments keeps one dispatch without that.
#[allow(clippy::too_many_arguments)]
fn matmul(
    pool: &Pool,
    kernel: Kernel,
    mode: Mode,
    data: &[u8],
    wt: WType,
    job: &MatJob,
    out: &mut [f32],
    xq: &mut [i8],
    xs: &mut [f32],
) {
    let MatJob { segs, k, x, x_stride, n, out_stride } = *job;
    let total: usize = segs.iter().map(|s| s.1).sum();
    let nb = k / q8::BLOCK;
    assert!(n >= 1 && x.len() >= (n - 1) * x_stride + k);
    assert!(out.len() >= (n - 1) * out_stride + total);
    if mode == Mode::Int8 {
        for v in 0..n {
            q8::quantize(&x[v * x_stride..][..k], &mut xq[v * k..(v + 1) * k], &mut xs[v * nb..(v + 1) * nb]);
        }
    }
    let (xq, xs) = (&xq[..], &xs[..]);
    let stride = wt.row_bytes(k);
    let out = SyncPtr(out.as_mut_ptr());

    pool.run(&|tid, nt| {
        let (r0, r1) = split(total, tid, nt, 4);
        let mut start = 0;
        for &(off, rows) in segs {
            let (lo, hi) = (r0.max(start), r1.min(start + rows));
            for r in lo..hi {
                let base = off + (r - start) * stride;
                let row = &data[base..base + stride];
                for v in 0..n {
                    let val = match mode {
                        Mode::Int8 => kernel.dot_q8(row, k, wt, &xq[v * k..][..k], &xs[v * nb..][..nb]),
                        Mode::Exact => kernel.dot_f32(row, k, wt, &x[v * x_stride..][..k]),
                    };
                    // SAFETY: rows r0..r1 belong to this worker only, and
                    // v * out_stride + r < out.len() (asserted above).
                    unsafe { *out.get().add(v * out_stride + r) = val };
                }
            }
            start += rows;
        }
    });
}
