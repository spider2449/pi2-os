//! `.asmbin` loader and validator (asm: `model_init` / `model_check` in
//! `shared/transformer.asm`, layout from `scripts/export_weights.py`).
//!
//! Header (128 bytes, little endian):
//! ```text
//!   0 magic "ASML"   4 version (1 = Q8 fp32 scales, 2 = Q8 fp16 scales,
//!                             3 = llm-rs: Q4 layers and/or embedding)
//!   8 dim  12 hidden_dim  16 n_layers  20 n_heads  24 n_kv_heads  28 head_dim
//!  32 vocab_size  36 max_seq_len  40 rms_eps(f32)  44 rope_theta(f32)
//!  48 eos_1  52 eos_2  56 ht_mask  60 flags
//!  64 off_tokenizer  72 off_embed  80 off_layers  88 layer_stride
//!  96 off_final_norm  104 file_size  112 off_lm_head (0 = tied)
//! ```
//!
//! Version 3 is written by `llm-rs-quant` only. Its layout is that of v2
//! (fp16 scales required), with the 7 projection matrices of every layer
//! stored as Q4 when [`FLAG_Q4_LAYERS`] is set and the tied embedding / LM
//! head as Q4 when [`FLAG_Q4_EMBED`] is set (see [`WType`]). The original
//! asm and older llm-rs accept only v1/v2, so they refuse a v3 file
//! instead of misreading it.

use std::fmt;
use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;

use crate::q8::WType;

pub const MAGIC: u32 = 0x4C4D_5341; // "ASML"
pub const HEADER_BYTES: usize = 128;
pub const FLAG_TIED_EMB: u32 = 1;
pub const FLAG_QK_NORM: u32 = 2;
pub const FLAG_FP16_SCALES: u32 = 4;
/// v3: the layer matrices are Q4.
pub const FLAG_Q4_LAYERS: u32 = 8;
/// v3: the tied embedding / LM head is Q4.
pub const FLAG_Q4_EMBED: u32 = 16;

pub const HT_MASK: u32 = 0x7FFFF; // 2^19 - 1 slots
pub const HT_ENTRY_BYTES: usize = 16;
pub const TOK_HEADER_BYTES: u64 = 64;
pub const TOK_B2T_BYTES: u64 = 1024;
pub const TOK_HT_BYTES: u64 = (HT_MASK as u64 + 1) * HT_ENTRY_BYTES as u64;

pub const MAX_K: u64 = 16384;
pub const MAX_LAYERS: u64 = 255;

/// Qwen3 special tokens the chat template uses.
pub const TOK_ENDOFTEXT: u32 = 151643;
pub const TOK_IM_START: u32 = 151644;
pub const TOK_IM_END: u32 = 151645;
pub const TOK_THINK_START: u32 = 151667;
pub const TOK_THINK_END: u32 = 151668;
pub const TOK_USER: u32 = 872;
pub const TOK_ASSISTANT: u32 = 77091;
pub const TOK_NL: u32 = 198;
pub const TOK_NL2: u32 = 271;

#[derive(Debug)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

fn err<T>(msg: &str) -> Result<T, ModelError> {
    Err(ModelError(msg.to_string()))
}

/// Backing bytes: a read-only file mapping, or an owned buffer (tests).
pub enum Bytes {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(m) => m,
            Bytes::Owned(v) => v,
        }
    }
}

pub fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

pub fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_bits(rd_u32(b, off))
}

#[derive(Clone, Debug)]
pub struct Header {
    pub version: u32,
    pub dim: u32,
    pub hidden_dim: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub max_seq_len: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub eos_1: u32,
    pub eos_2: u32,
    pub ht_mask: u32,
    pub flags: u32,
    pub off_tokenizer: u64,
    pub off_embed: u64,
    pub off_layers: u64,
    pub layer_stride: u64,
    pub off_final_norm: u64,
    pub file_size: u64,
    pub off_lm_head: u64,
}

impl Header {
    fn parse(b: &[u8]) -> Header {
        Header {
            version: rd_u32(b, 4),
            dim: rd_u32(b, 8),
            hidden_dim: rd_u32(b, 12),
            n_layers: rd_u32(b, 16),
            n_heads: rd_u32(b, 20),
            n_kv_heads: rd_u32(b, 24),
            head_dim: rd_u32(b, 28),
            vocab_size: rd_u32(b, 32),
            max_seq_len: rd_u32(b, 36),
            rms_eps: rd_f32(b, 40),
            rope_theta: rd_f32(b, 44),
            eos_1: rd_u32(b, 48),
            eos_2: rd_u32(b, 52),
            ht_mask: rd_u32(b, 56),
            flags: rd_u32(b, 60),
            off_tokenizer: rd_u64(b, 64),
            off_embed: rd_u64(b, 72),
            off_layers: rd_u64(b, 80),
            layer_stride: rd_u64(b, 88),
            off_final_norm: rd_u64(b, 96),
            file_size: rd_u64(b, 104),
            off_lm_head: rd_u64(b, 112),
        }
    }

    /// v2+ files and v1 files carrying the fp16 flag use fp16 block scales.
    pub fn fp16_scales(&self) -> bool {
        self.version >= 2 || self.flags & FLAG_FP16_SCALES != 0
    }

    /// Storage types of (embedding / LM head, layer matrices).
    pub fn weight_types(&self) -> (WType, WType) {
        let q8 = if self.fp16_scales() { WType::Q8F16 } else { WType::Q8F32 };
        let pick = |flag: u32| if self.version == 3 && self.flags & flag != 0 { WType::Q4F16 } else { q8 };
        (pick(FLAG_Q4_EMBED), pick(FLAG_Q4_LAYERS))
    }
}

fn align64(x: u64) -> u64 {
    (x + 63) & !63
}

/// File offsets of one layer's tensors.
#[derive(Clone, Debug)]
pub struct LayerOffsets {
    pub in_norm: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    pub post_norm: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub o: usize,
    pub gate: usize,
    pub up: usize,
    pub down: usize,
    /// One past the last byte of down_proj.
    pub end: u64,
}

/// Same pointer walk as `transformer_forward`: 4 f32 norm vectors, then the
/// 7 matrices of type `wt`, each starting at the next 64-byte aligned offset.
pub fn layer_offsets(base: u64, c: &Config, wt: WType) -> LayerOffsets {
    let (dim, hd, qd, kvd, hid) =
        (c.dim as u64, c.head_dim as u64, c.q_dim as u64, c.kv_dim as u64, c.hidden_dim as u64);
    let rs = |k: u64| wt.row_bytes(k as usize) as u64;
    let in_norm = base;
    let q_norm = in_norm + dim * 4;
    let k_norm = q_norm + hd * 4;
    let post_norm = k_norm + hd * 4;
    let q = align64(post_norm + dim * 4);
    let k = align64(q + qd * rs(dim));
    let v = align64(k + kvd * rs(dim));
    let o = align64(v + kvd * rs(dim));
    let gate = align64(o + dim * rs(qd));
    let up = align64(gate + hid * rs(dim));
    let down = align64(up + hid * rs(dim));
    let end = down + dim * rs(hid);
    let u = |x: u64| x as usize;
    LayerOffsets {
        in_norm: u(in_norm),
        q_norm: u(q_norm),
        k_norm: u(k_norm),
        post_norm: u(post_norm),
        q: u(q),
        k: u(k),
        v: u(v),
        o: u(o),
        gate: u(gate),
        up: u(up),
        down: u(down),
        end,
    }
}

/// Model shape as `usize`.
#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub eos: [u32; 2],
}

pub struct Layer {
    pub off: LayerOffsets,
    pub in_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
}

/// Offsets of the tokenizer tables.
#[derive(Clone, Debug)]
pub struct TokOffsets {
    pub b2t: usize,
    pub offsets: usize,
    pub bytes: usize,
    pub bytes_len: usize,
    pub ht: usize,
}

pub struct Model {
    pub data: Bytes,
    pub header: Header,
    pub cfg: Config,
    /// Storage type of the tied embedding / LM head.
    pub emb_type: WType,
    /// Storage type of the layer matrices.
    pub layer_type: WType,
    pub embed: usize,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
    pub tok: TokOffsets,
}

impl Model {
    pub fn open(path: &Path) -> Result<Model, ModelError> {
        let file = File::open(path)
            .map_err(|e| ModelError(format!("error: cannot open {}: {e}", path.display())))?;
        // SAFETY: the file is mapped read-only; like the asm we assume no one
        // truncates it while it is in use.
        let map = unsafe { Mmap::map(&file) }
            .map_err(|e| ModelError(format!("error: cannot mmap {}: {e}", path.display())))?;
        Model::from_bytes(Bytes::Mapped(map))
    }

    pub fn from_bytes(data: Bytes) -> Result<Model, ModelError> {
        let b: &[u8] = &data;
        if b.len() < HEADER_BYTES {
            return err("error: model file is shorter than the 128-byte .asmbin header");
        }
        if rd_u32(b, 0) != MAGIC || !matches!(rd_u32(b, 4), 1..=3) {
            return err("error: not an .asmbin v1/v2/v3 model (bad magic or version)");
        }
        let h = Header::parse(b);
        check(&h, b)?;
        let (emb_type, layer_type) = h.weight_types();

        let cfg = Config {
            dim: h.dim as usize,
            hidden_dim: h.hidden_dim as usize,
            n_layers: h.n_layers as usize,
            n_heads: h.n_heads as usize,
            n_kv_heads: h.n_kv_heads as usize,
            head_dim: h.head_dim as usize,
            q_dim: (h.n_heads * h.head_dim) as usize,
            kv_dim: (h.n_kv_heads * h.head_dim) as usize,
            vocab_size: h.vocab_size as usize,
            max_seq_len: h.max_seq_len as usize,
            rms_eps: h.rms_eps,
            rope_theta: h.rope_theta,
            eos: [h.eos_1, h.eos_2],
        };

        let f32s = |off: usize, n: usize| -> Vec<f32> {
            b[off..off + n * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers as u64 {
            let off = layer_offsets(h.off_layers + l * h.layer_stride, &cfg, layer_type);
            if off.end > b.len() as u64 {
                return err("error: a tensor in the model header lies outside the file");
            }
            layers.push(Layer {
                in_norm: f32s(off.in_norm, cfg.dim),
                q_norm: f32s(off.q_norm, cfg.head_dim),
                k_norm: f32s(off.k_norm, cfg.head_dim),
                post_norm: f32s(off.post_norm, cfg.dim),
                off,
            });
        }
        let final_norm = f32s(h.off_final_norm as usize, cfg.dim);

        let t = h.off_tokenizer as usize;
        let offsets = t + rd_u64(b, t + 8) as usize;
        let tok = TokOffsets {
            b2t: t + rd_u64(b, t) as usize,
            offsets,
            bytes: t + rd_u64(b, t + 16) as usize,
            bytes_len: rd_u32(b, offsets + cfg.vocab_size * 4) as usize,
            ht: t + rd_u64(b, t + 24) as usize,
        };
        // Every id the tokenizer can produce must index the embedding matrix.
        let vocab = h.vocab_size;
        let bad_b2t = (0..256).any(|i| rd_u32(b, tok.b2t + i * 4) >= vocab);
        let bad_ht = (0..=HT_MASK as usize).any(|s| {
            let e = tok.ht + s * HT_ENTRY_BYTES;
            rd_u32(b, e + 12) != u32::MAX && rd_u32(b, e + 8) >= vocab
        });
        if bad_b2t || bad_ht {
            return err("error: tokenizer tables hold token ids outside the vocabulary");
        }

        Ok(Model { embed: h.off_embed as usize, header: h, cfg, emb_type, layer_type, layers, final_norm, tok, data })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Asks the kernel to start reading the whole file in now
    /// (`madvise(MADV_WILLNEED)`); every token streams all of it anyway.
    /// Best effort, no-op off Unix.
    pub fn prefetch(&self) {
        #[cfg(unix)]
        if let Bytes::Mapped(m) = &self.data {
            let _ = m.advise(memmap2::Advice::WillNeed);
        }
    }

    /// Pins the mapped file in RAM (`mlock`), so memory pressure cannot evict
    /// it and turn every token into a re-read from disk. Loads the whole file
    /// first. Needs root, `CAP_IPC_LOCK` or a large enough `ulimit -l`.
    pub fn lock_in_memory(&self) -> std::io::Result<()> {
        match &self.data {
            #[cfg(unix)]
            Bytes::Mapped(m) => m.lock(),
            #[cfg(not(unix))]
            Bytes::Mapped(_) => {
                Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "mlock is only supported on Unix"))
            }
            Bytes::Owned(_) => Ok(()),
        }
    }
}

/// Port of `model_check`: the engine supports the header's shape and every
/// tensor and tokenizer table lies inside the file. Offsets and lengths from
/// the file are compared against what is left, never added unchecked.
fn check(h: &Header, b: &[u8]) -> Result<(), ModelError> {
    let size = b.len() as u64;
    if h.file_size > size {
        return err("error: model file is shorter than its header says (truncated or incomplete copy)");
    }
    if h.off_lm_head != 0 {
        return err("error: model stores an untied lm_head (header off_lm_head), which is not supported");
    }
    if h.flags & FLAG_TIED_EMB == 0 {
        return err("error: model header has neither tied embeddings nor an lm_head");
    }
    if h.flags & FLAG_QK_NORM == 0 {
        return err("error: model header lacks the QK-norm flag: not a Qwen3 .asmbin");
    }
    if h.ht_mask != HT_MASK {
        return err("error: tokenizer merge table is not 2^19 slots");
    }
    let dims = [h.dim, h.hidden_dim, h.n_layers, h.n_heads, h.n_kv_heads, h.head_dim, h.vocab_size, h.max_seq_len];
    if dims.contains(&0) {
        return err("error: model header has a zero dimension");
    }
    if h.n_layers as u64 > MAX_LAYERS {
        return err("error: model has more than 255 layers");
    }
    if h.dim % 32 != 0 || h.hidden_dim % 32 != 0 {
        return err("error: dim and hidden_dim must be multiples of 32");
    }
    if h.head_dim % 32 != 0 {
        return err("error: head_dim must be a multiple of 32");
    }
    if h.n_heads % h.n_kv_heads != 0 {
        return err("error: n_heads must be a multiple of n_kv_heads");
    }
    let (dim, hid, hd) = (h.dim as u64, h.hidden_dim as u64, h.head_dim as u64);
    let q_dim = h.n_heads as u64 * hd;
    let kv_dim = h.n_kv_heads as u64 * hd;
    if dim > MAX_K || hid > MAX_K || q_dim > MAX_K {
        return err("error: dim, hidden_dim and n_heads*head_dim must be at most 16384");
    }
    if h.vocab_size <= TOK_THINK_END || h.eos_1 >= h.vocab_size || h.eos_2 >= h.vocab_size {
        return err("error: vocab_size is too small for the Qwen3 special tokens");
    }

    // One layer's tensors must fit in layer_stride.
    let cfg = Config {
        dim: dim as usize,
        hidden_dim: hid as usize,
        n_layers: 0,
        n_heads: 0,
        n_kv_heads: 0,
        head_dim: hd as usize,
        q_dim: q_dim as usize,
        kv_dim: kv_dim as usize,
        vocab_size: 0,
        max_seq_len: 0,
        rms_eps: 0.0,
        rope_theta: 0.0,
        eos: [0, 0],
    };
    if h.version == 3 && h.flags & FLAG_FP16_SCALES == 0 {
        return err("error: .asmbin v3 requires fp16 block scales");
    }
    let (emb_type, layer_type) = h.weight_types();
    if layer_offsets(0, &cfg, layer_type).end > h.layer_stride {
        return err("error: layer_stride is smaller than one layer's tensors");
    }

    // Is [off, off + len) inside [0, bound)? Returns bound - off.
    let within = |off: u64, len: u64, bound: u64| -> Option<u64> {
        if off > bound || len > bound - off {
            None
        } else {
            Some(bound - off)
        }
    };
    const RANGE: &str = "error: a tensor in the model header lies outside the file";
    let room = within(h.off_layers, 0, size).ok_or(ModelError(RANGE.into()))?;
    if h.layer_stride > room / h.n_layers as u64 {
        return err(RANGE);
    }
    let emb_len = h.vocab_size as u64 * emb_type.row_bytes(h.dim as usize) as u64;
    within(h.off_embed, emb_len, size).ok_or(ModelError(RANGE.into()))?;
    within(h.off_final_norm, dim * 4, size).ok_or(ModelError(RANGE.into()))?;

    let tok_room = within(h.off_tokenizer, TOK_HEADER_BYTES, size)
        .ok_or(ModelError("error: tokenizer section header lies outside the file".into()))?;
    let t = h.off_tokenizer as usize;
    const TOK: &str = "error: a tokenizer table lies outside the file";
    let off_b2t = rd_u64(b, t);
    let off_offs = rd_u64(b, t + 8);
    let off_bytes = rd_u64(b, t + 16);
    let off_ht = rd_u64(b, t + 24);
    within(off_b2t, TOK_B2T_BYTES, tok_room).ok_or(ModelError(TOK.into()))?;
    within(off_ht, TOK_HT_BYTES, tok_room).ok_or(ModelError(TOK.into()))?;
    let vocab = h.vocab_size as u64;
    within(off_offs, vocab * 4 + 4, tok_room).ok_or(ModelError(TOK.into()))?;
    let bytes_room = within(off_bytes, 0, tok_room).ok_or(ModelError(TOK.into()))?;

    // Token offsets must not descend, and the last must fit in tok_bytes.
    let offs = t + off_offs as usize;
    let mut prev = rd_u32(b, offs);
    for i in 1..=vocab as usize {
        let cur = rd_u32(b, offs + i * 4);
        if cur < prev {
            return err("error: tokenizer token offsets descend or run past the token bytes");
        }
        prev = cur;
    }
    if prev as u64 > bytes_room {
        return err("error: tokenizer token offsets descend or run past the token bytes");
    }
    Ok(())
}
