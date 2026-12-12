//! End-to-end checks on a fabricated `.asmbin` (no real weights needed):
//! the file is written exactly as `scripts/export_weights.py` lays it out,
//! then the engine is compared with a straightforward f64 implementation
//! of the same Qwen3 forward pass over the dequantised weights.

#![allow(unknown_lints)]
#![allow(clippy::manual_is_multiple_of)] // MSRV 1.80

use llm_rs::engine::Engine;
use llm_rs::f16::{f16_to_f32, f32_to_f16};
use llm_rs::model::{Bytes, Model};
use llm_rs::q8::{dequant_row, variants, Kernel, Mode, WType};
use llm_rs::quant::quantize_row;
use llm_rs::tokenizer::{Prompt, Tokenizer};

const VOCAB: usize = 151_680; // must exceed the Qwen3 special token ids
const DIM: usize = 64;
const HIDDEN: usize = 96;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const MAX_SEQ: usize = 16;
const EPS: f32 = 1e-6;
const THETA: f32 = 1e6;
const HT_SLOTS: usize = 1 << 19;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn align64(v: &mut Vec<u8>) {
    while v.len() % 64 != 0 {
        v.push(0);
    }
}

/// Quantises a row-major `[rows, k]` matrix like the exporter and returns
/// the dequantised values the engine will see.
fn put_q8(out: &mut Vec<u8>, w: &[f32], rows: usize, k: usize, fp16: bool) -> Vec<f32> {
    let mut deq = vec![0f32; rows * k];
    for r in 0..rows {
        let row = &w[r * k..(r + 1) * k];
        let mut q = Vec::with_capacity(k);
        let mut scales = Vec::new();
        for (b, blk) in row.chunks(32).enumerate() {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let mut s = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            if fp16 {
                s = f16_to_f32(f32_to_f16(s));
                scales.extend(f32_to_f16(s).to_le_bytes());
            } else {
                scales.extend(s.to_le_bytes());
            }
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for (i, &v) in blk.iter().enumerate() {
                let qi = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                q.push(qi as u8);
                deq[r * k + b * 32 + i] = qi as f32 * s;
            }
        }
        out.extend(q);
        out.extend(scales);
    }
    deq
}

/// Writes `[rows, k]` weights as `wt` rows (Q8 like the exporter, Q4 with
/// `llm-rs-quant`'s quantiser) and returns the dequantised values.
fn put_rows(out: &mut Vec<u8>, w: &[f32], rows: usize, k: usize, wt: WType) -> Vec<f32> {
    if wt != WType::Q4F16 {
        return put_q8(out, w, rows, k, wt == WType::Q8F16);
    }
    let mut deq = vec![0f32; rows * k];
    let mut row = vec![0u8; wt.row_bytes(k)];
    for r in 0..rows {
        quantize_row(&w[r * k..(r + 1) * k], wt, &mut row);
        dequant_row(&row, k, wt, &mut deq[r * k..(r + 1) * k]);
        out.extend(&row);
    }
    deq
}

fn put_f32(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

struct RefLayer {
    in_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Reference {
    emb: Vec<f32>,
    layers: Vec<RefLayer>,
    final_norm: Vec<f32>,
}

/// Tokenizer: byte b -> token id b; merges (rank order):
///   "a"+"b" -> 300, "ab"+"c" -> 301, "c"+"c" -> 302.
/// Token bytes: id < 256 is its byte, 300..=302 as above, others empty.
fn tokenizer_blob() -> Vec<u8> {
    let mut tok_bytes: Vec<Vec<u8>> = vec![Vec::new(); VOCAB];
    for (b, t) in tok_bytes.iter_mut().take(256).enumerate() {
        *t = vec![b as u8];
    }
    tok_bytes[300] = b"ab".to_vec();
    tok_bytes[301] = b"abc".to_vec();
    tok_bytes[302] = b"cc".to_vec();
    let merges = [(b'a' as u32, b'b' as u32, 300u32), (300, b'c' as u32, 301), (b'c' as u32, b'c' as u32, 302)];

    let mut ht = vec![(0u64, 0u32, u32::MAX); HT_SLOTS];
    for (rank, &(a, b, c)) in merges.iter().enumerate() {
        let key = ((a as u64) << 32) | b as u64;
        let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 45) as usize;
        while ht[slot].2 != u32::MAX {
            slot = (slot + 1) & (HT_SLOTS - 1);
        }
        ht[slot] = (key, c, rank as u32);
    }

    let mut offs = vec![0u32];
    let mut pool = Vec::new();
    for t in &tok_bytes {
        pool.extend(t);
        offs.push(pool.len() as u32);
    }
    let off_b2t = 64usize;
    let off_offs = off_b2t + 1024;
    let off_bytes = (off_offs + offs.len() * 4 + 63) & !63;
    let off_ht = (off_bytes + pool.len() + 63) & !63;
    let mut blob = Vec::new();
    for o in [off_b2t, off_offs, off_bytes, off_ht] {
        blob.extend((o as u64).to_le_bytes());
    }
    blob.resize(off_b2t, 0);
    for b in 0..256u32 {
        blob.extend(b.to_le_bytes());
    }
    for o in &offs {
        blob.extend(o.to_le_bytes());
    }
    blob.resize(off_bytes, 0);
    blob.extend(&pool);
    blob.resize(off_ht, 0);
    for (key, merged, rank) in ht {
        blob.extend(key.to_le_bytes());
        blob.extend(merged.to_le_bytes());
        blob.extend(rank.to_le_bytes());
    }
    align64(&mut blob);
    blob
}

fn build(fp16: bool, seed: u64) -> (Vec<u8>, Reference) {
    let t = if fp16 { WType::Q8F16 } else { WType::Q8F32 };
    build_typed(t, t, seed)
}

/// A model with embedding type `emb` and layer matrix type `lay` (v3 when
/// either is Q4).
fn build_typed(emb_t: WType, lay_t: WType, seed: u64) -> (Vec<u8>, Reference) {
    let fp16 = emb_t.fp16_scales();
    let v3 = emb_t == WType::Q4F16 || lay_t == WType::Q4F16;
    let mut rng = Rng(seed);
    let mut rand = |n: usize, s: f32| (0..n).map(|_| rng.f() * s).collect::<Vec<f32>>();
    let qd = HEADS * HEAD_DIM;
    let kvd = KV_HEADS * HEAD_DIM;

    let mut f = vec![0u8; 128];
    let off_tok = f.len();
    f.extend(tokenizer_blob());
    align64(&mut f);
    let off_embed = f.len();
    let emb = put_rows(&mut f, &rand(VOCAB * DIM, 1.0), VOCAB, DIM, emb_t);
    align64(&mut f);
    let off_layers = f.len();
    let mut layers = Vec::new();
    let mut stride = 0;
    for _ in 0..LAYERS {
        let start = f.len();
        let norm = |rand: &mut dyn FnMut(usize, f32) -> Vec<f32>, n| {
            rand(n, 0.2).iter().map(|v| 1.0 + v).collect::<Vec<f32>>()
        };
        let in_norm = norm(&mut rand, DIM);
        let q_norm = norm(&mut rand, HEAD_DIM);
        let k_norm = norm(&mut rand, HEAD_DIM);
        let post_norm = norm(&mut rand, DIM);
        for v in [&in_norm, &q_norm, &k_norm, &post_norm] {
            put_f32(&mut f, v);
        }
        let mut mat = |rows, k, f: &mut Vec<u8>| {
            align64(f);
            let w = rand(rows * k, 1.0 / (k as f32).sqrt());
            put_rows(f, &w, rows, k, lay_t)
        };
        let q = mat(qd, DIM, &mut f);
        let k = mat(kvd, DIM, &mut f);
        let v = mat(kvd, DIM, &mut f);
        let o = mat(DIM, qd, &mut f);
        let gate = mat(HIDDEN, DIM, &mut f);
        let up = mat(HIDDEN, DIM, &mut f);
        let down = mat(DIM, HIDDEN, &mut f);
        align64(&mut f);
        stride = f.len() - start;
        layers.push(RefLayer { in_norm, q_norm, k_norm, post_norm, q, k, v, o, gate, up, down });
    }
    let off_final = f.len();
    let final_norm: Vec<f32> = rand(DIM, 0.2).iter().map(|v| 1.0 + v).collect();
    put_f32(&mut f, &final_norm);
    align64(&mut f);
    let size = f.len();

    let mut h = Vec::new();
    h.extend(b"ASML");
    let u32s = [
        if v3 { 3 } else if fp16 { 2 } else { 1 },
        DIM as u32,
        HIDDEN as u32,
        LAYERS as u32,
        HEADS as u32,
        KV_HEADS as u32,
        HEAD_DIM as u32,
        VOCAB as u32,
        MAX_SEQ as u32,
    ];
    for v in u32s {
        h.extend(v.to_le_bytes());
    }
    h.extend(EPS.to_le_bytes());
    h.extend(THETA.to_le_bytes());
    let q4_flags = (if lay_t == WType::Q4F16 { 8 } else { 0 }) | (if emb_t == WType::Q4F16 { 16 } else { 0 });
    for v in [151645u32, 151643, (HT_SLOTS - 1) as u32, 1 | 2 | if fp16 { 4 } else { 0 } | q4_flags] {
        h.extend(v.to_le_bytes());
    }
    for v in [off_tok, off_embed, off_layers, stride, off_final, size, 0] {
        h.extend((v as u64).to_le_bytes());
    }
    h.resize(128, 0);
    f[..128].copy_from_slice(&h);
    (f, Reference { emb, layers, final_norm })
}

// ---- f64 reference forward pass ----

fn matvec(w: &[f32], x: &[f64], rows: usize) -> Vec<f64> {
    let k = x.len();
    (0..rows).map(|r| (0..k).map(|i| w[r * k + i] as f64 * x[i]).sum()).collect()
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + EPS as f64).sqrt();
    x.iter().zip(w).map(|(v, &g)| v * inv * g as f64).collect()
}

fn rope(v: &mut [f64], pos: usize) {
    let half = HEAD_DIM / 2;
    for head in v.chunks_mut(HEAD_DIM) {
        for i in 0..half {
            let f = (THETA as f64).powf(-2.0 * i as f64 / HEAD_DIM as f64);
            let (s, c) = (pos as f64 * f).sin_cos();
            let (x1, x2) = (head[i], head[i + half]);
            head[i] = x1 * c - x2 * s;
            head[i + half] = x2 * c + x1 * s;
        }
    }
}

/// Logits after feeding `toks` from position 0.
fn reference_logits(r: &Reference, toks: &[u32]) -> Vec<f64> {
    let qd = HEADS * HEAD_DIM;
    let kvd = KV_HEADS * HEAD_DIM;
    let mut kc = vec![vec![]; LAYERS];
    let mut vc = vec![vec![]; LAYERS];
    let mut x = vec![];
    for (pos, &t) in toks.iter().enumerate() {
        x = r.emb[t as usize * DIM..(t as usize + 1) * DIM].iter().map(|&v| v as f64).collect();
        for (l, ly) in r.layers.iter().enumerate() {
            let xb = rms(&x, &ly.in_norm);
            let mut q = matvec(&ly.q, &xb, qd);
            let mut k = matvec(&ly.k, &xb, kvd);
            let v = matvec(&ly.v, &xb, kvd);
            for h in q.chunks_mut(HEAD_DIM) {
                let n = rms(h, &ly.q_norm);
                h.copy_from_slice(&n);
            }
            for h in k.chunks_mut(HEAD_DIM) {
                let n = rms(h, &ly.k_norm);
                h.copy_from_slice(&n);
            }
            rope(&mut q, pos);
            rope(&mut k, pos);
            kc[l].push(k);
            vc[l].push(v);
            let mut att = vec![0f64; qd];
            for h in 0..HEADS {
                let kh = h / (HEADS / KV_HEADS);
                let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                let sc: Vec<f64> = (0..=pos)
                    .map(|t| {
                        let kt = &kc[l][t][kh * HEAD_DIM..(kh + 1) * HEAD_DIM];
                        qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f64>() / (HEAD_DIM as f64).sqrt()
                    })
                    .collect();
                let m = sc.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for t in 0..=pos {
                    for d in 0..HEAD_DIM {
                        att[h * HEAD_DIM + d] += e[t] / z * vc[l][t][kh * HEAD_DIM + d];
                    }
                }
            }
            let o = matvec(&ly.o, &att, DIM);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xb = rms(&x, &ly.post_norm);
            let g = matvec(&ly.gate, &xb, HIDDEN);
            let u = matvec(&ly.up, &xb, HIDDEN);
            let hmid: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = matvec(&ly.down, &hmid, DIM);
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
    }
    let xn = rms(&x, &r.final_norm);
    matvec(&r.emb, &xn, VOCAB)
}

fn run_engine(m: &Model, toks: &[u32], threads: usize, mode: Mode, kernel: Kernel) -> Vec<f32> {
    let mut e = Engine::with_kernel(m, 0, threads, mode, kernel).unwrap();
    for (pos, &t) in toks.iter().enumerate() {
        e.forward(t, pos, pos + 1 == toks.len());
    }
    e.logits().to_vec()
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * y).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (na * nb)
}

const TOKS: [u32; 6] = [151644, 872, 198, 97, 98, 99];

#[test]
fn exact_mode_matches_f64_reference() {
    for fp16 in [true, false] {
        let (bytes, r) = build(fp16, 0x1234_5678 + fp16 as u64);
        let m = Model::from_bytes(Bytes::Owned(bytes)).unwrap();
        assert_eq!(m.layer_type.fp16_scales(), fp16);
        let want = reference_logits(&r, &TOKS);
        let got = run_engine(&m, &TOKS, 2, Mode::Exact, Kernel::detect());
        let max_diff = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        assert!(max_diff < 1e-3, "fp16={fp16} max_diff={max_diff}");
    }
}

#[test]
fn int8_mode_close_and_thread_invariant() {
    let (bytes, r) = build(true, 99);
    let m = Model::from_bytes(Bytes::Owned(bytes)).unwrap();
    let want = reference_logits(&r, &TOKS);

    let one = run_engine(&m, &TOKS, 1, Mode::Int8, Kernel::detect());
    assert!(cosine(&one, &want) > 0.999, "cosine {}", cosine(&one, &want));
    // Every row is computed identically however the rows are split.
    for t in [2, 3, 5] {
        assert_eq!(one, run_engine(&m, &TOKS, t, Mode::Int8, Kernel::detect()), "threads={t}");
    }
    // The portable kernel agrees with the SIMD one up to f32 summation order.
    let scalar = run_engine(&m, &TOKS, 3, Mode::Int8, Kernel::scalar());
    let max_diff = one.iter().zip(&scalar).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_diff < 1e-3, "max_diff={max_diff}");
}

#[test]
fn batched_prefill_is_bit_identical_to_token_by_token() {
    let (bytes, _) = build(true, 77);
    let m = Model::from_bytes(Bytes::Owned(bytes)).unwrap();
    let prompt: Vec<u32> = (0..11).map(|i| (i * 7919 % 2000) as u32).collect();
    for mode in [Mode::Int8, Mode::Exact] {
        // Reference: one token at a time, then two decode steps.
        let mut seq = Engine::with_options(&m, 0, 2, mode, Kernel::detect(), 1).unwrap();
        for (p, &t) in prompt.iter().enumerate() {
            seq.forward(t, p, p + 1 == prompt.len());
        }
        let mut want = vec![seq.logits().to_vec()];
        for (k, t) in [5u32, 9].into_iter().enumerate() {
            seq.forward(t, prompt.len() + k, true);
            want.push(seq.logits().to_vec());
        }

        for (batch, threads) in [(2, 1), (4, 3), (5, 2), (16, 4)] {
            let mut e = Engine::with_options(&m, 0, threads, mode, Kernel::detect(), batch).unwrap();
            let chunks: Vec<&[u32]> = prompt.chunks(batch).collect();
            let mut pos = 0;
            for (i, c) in chunks.iter().enumerate() {
                e.forward_batch(c, pos, i + 1 == chunks.len());
                pos += c.len();
            }
            let mut got = vec![e.logits().to_vec()];
            // Decoding after a batched prefill reads the K/V it stored.
            for (k, t) in [5u32, 9].into_iter().enumerate() {
                e.forward(t, prompt.len() + k, true);
                got.push(e.logits().to_vec());
            }
            assert!(got == want, "{mode:?} batch={batch} threads={threads}");
        }
    }
}

#[test]
fn tokenizer_merges_and_chat_template() {
    let (bytes, _) = build(true, 5);
    let m = Model::from_bytes(Bytes::Owned(bytes)).unwrap();
    let t = Tokenizer::new(&m);
    // "abcc": a+b (rank 0) -> 300, then 300+c (rank 1) -> 301, then left "c"
    assert_eq!(t.encode(b"abcc", 100), vec![301, b'c' as u32]);
    // "ccab": c+c is rank 2, a+b rank 0 goes first
    assert_eq!(t.encode(b"ccab", 100), vec![302, 300]);
    assert_eq!(t.encode(b"xyz", 2), vec![b'x' as u32, b'y' as u32]);
    assert_eq!(t.decode(&t.encode(b"abcabcc", 100)), b"abcabcc");

    let (p, dropped) = t.chat_prompt("ab", false, false).fit(usize::MAX);
    assert_eq!(p, vec![151644, 872, 198, 300, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]);
    assert_eq!(dropped, 0);
    assert_eq!(t.chat_prompt("ab", false, true).len(), 9);
    assert_eq!(t.chat_prompt("ab", true, false), Prompt::raw(vec![300]));
    // Too long for the context: the text is cut, the template stays.
    let (p, dropped) = t.chat_prompt("ccab", false, true).fit(9);
    assert_eq!((p, dropped), (vec![151644, 872, 198, 300, 151645, 198, 151644, 77091, 198], 1));
}

#[test]
fn rejects_bad_files() {
    let (bytes, _) = build(true, 1);
    let load = |b: Vec<u8>| Model::from_bytes(Bytes::Owned(b)).err().map(|e| e.0);

    assert!(load(bytes[..100].to_vec()).unwrap().contains("128-byte"));
    let mut b = bytes.clone();
    b[0] = b'X';
    assert!(load(b).unwrap().contains("magic"));
    assert!(load(bytes[..bytes.len() - 64].to_vec()).unwrap().contains("shorter than its header"));
    let mut b = bytes.clone();
    b[60] &= !2; // drop the QK-norm flag
    assert!(load(b).unwrap().contains("QK-norm"));
    let mut b = bytes.clone();
    b[88..96].copy_from_slice(&64u64.to_le_bytes()); // layer_stride too small
    assert!(load(b).unwrap().contains("layer_stride"));
    let mut b = bytes.clone();
    b[4] = 4; // unknown version
    assert!(load(b).unwrap().contains("magic or version"));
    assert!(load(bytes).is_none());

    // v3 must carry fp16 scales.
    let (q4, _) = build_typed(WType::Q8F16, WType::Q4F16, 1);
    let mut b = q4.clone();
    b[60] &= !4;
    assert!(load(b).unwrap().contains("v3 requires fp16"));
    assert!(load(q4).is_none());
}

#[test]
fn q4_models_match_f64_reference() {
    for (emb_t, lay_t) in [(WType::Q8F16, WType::Q4F16), (WType::Q4F16, WType::Q4F16)] {
        let (bytes, r) = build_typed(emb_t, lay_t, 4242);
        let m = Model::from_bytes(Bytes::Owned(bytes)).unwrap();
        assert_eq!((m.emb_type, m.layer_type), (emb_t, lay_t));
        let want = reference_logits(&r, &TOKS);

        // Exact mode: only f32 rounding separates it from the reference
        // built on the same dequantised weights.
        let got = run_engine(&m, &TOKS, 2, Mode::Exact, Kernel::detect());
        let max_diff = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        assert!(max_diff < 1e-3, "{emb_t:?}/{lay_t:?} exact max_diff={max_diff}");

        // INT8 activations: every kernel set agrees, and stays close.
        let base = run_engine(&m, &TOKS, 3, Mode::Int8, Kernel::scalar());
        assert!(cosine(&base, &want) > 0.999, "{emb_t:?}/{lay_t:?} cosine {}", cosine(&base, &want));
        for (name, kern) in variants() {
            let got = run_engine(&m, &TOKS, 3, Mode::Int8, kern);
            let d = got.iter().zip(&base).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d < 1e-3, "{name} {emb_t:?}/{lay_t:?} max_diff={d}");
        }
    }
}
