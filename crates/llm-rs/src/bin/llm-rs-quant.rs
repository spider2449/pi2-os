//! `llm-rs-quant`: writes an `.asmbin` v3 with Q4 weights.
//!
//! The tokenizer section, norm vectors and (by default) the Q8 embedding
//! are copied from an existing v2 `.asmbin`; the projection matrices (and
//! with `--embed q4` the embedding) are quantised from the original BF16 /
//! F16 / F32 safetensors, never from the already-quantised Q8 data.
//!
//! ```text
//! llm-rs-quant --from model-q8.asmbin --weights <dir or .safetensors> --out model-q4.asmbin [--embed q8|q4]
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::exit;
use std::time::Instant;

use memmap2::Mmap;

use llm_rs::model::{
    layer_offsets, Model, FLAG_FP16_SCALES, FLAG_Q4_EMBED, FLAG_Q4_LAYERS, HEADER_BYTES, TOK_B2T_BYTES, TOK_HT_BYTES,
};
use llm_rs::q8::WType;
use llm_rs::quant::quantize_row;

const USAGE: &str = "\
llm-rs-quant: write an .asmbin v3 with Q4 layer weights
Usage: llm-rs-quant --from <v2 .asmbin> --weights <dir|file.safetensors> --out <path> [--embed q8|q4]
  --from <path>     v2 .asmbin of the same model (tokenizer, norms, Q8 embedding are copied)
  --weights <path>  original safetensors: a file, or a directory of *.safetensors shards
  --out <path>      output .asmbin v3
  --embed q8|q4     tied embedding / LM head type (default: q8)
";

fn die(msg: impl std::fmt::Display) -> ! {
    let msg = msg.to_string();
    // Loader errors already start with "error:".
    eprintln!("{}{msg}", if msg.starts_with("error:") { "" } else { "error: " });
    exit(1);
}

/// One tensor inside a mapped safetensors file.
struct Tensor {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafeTensors {
    maps: Vec<Mmap>,
    tensors: HashMap<String, Tensor>,
}

impl SafeTensors {
    fn open(path: &Path) -> SafeTensors {
        let mut files: Vec<PathBuf> = if path.is_dir() {
            std::fs::read_dir(path)
                .unwrap_or_else(|e| die(format!("{}: {e}", path.display())))
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                .collect()
        } else {
            vec![path.to_path_buf()]
        };
        files.sort();
        if files.is_empty() {
            die(format!("no .safetensors files in {}", path.display()));
        }
        let mut maps = Vec::new();
        let mut tensors = HashMap::new();
        for (i, p) in files.iter().enumerate() {
            let f = File::open(p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
            // SAFETY: read-only mapping of a file we do not modify.
            let m = unsafe { Mmap::map(&f) }.unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
            fn not_safetensors(p: &Path) -> ! {
                die(format!("{}: not a safetensors file", p.display()))
            }
            let bad = || -> ! { not_safetensors(p) };
            if m.len() < 8 {
                bad();
            }
            let n = u64::from_le_bytes(m[..8].try_into().unwrap()) as usize;
            let hdr: serde_json::Value = m
                .get(8..8 + n)
                .and_then(|h| serde_json::from_slice(h).ok())
                .unwrap_or_else(|| bad());
            let base = 8 + n;
            for (name, t) in hdr.as_object().unwrap_or_else(|| bad()) {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = t["dtype"].as_str().unwrap_or_else(|| bad()).to_string();
                let shape = t["shape"]
                    .as_array()
                    .unwrap_or_else(|| bad())
                    .iter()
                    .map(|v| v.as_u64().unwrap_or_else(|| bad()) as usize)
                    .collect();
                let offs = t["data_offsets"].as_array().unwrap_or_else(|| bad());
                let (a, b) = (offs[0].as_u64().unwrap_or_else(|| bad()) as usize, offs[1].as_u64().unwrap_or_else(|| bad()) as usize);
                if a > b || base + b > m.len() {
                    bad();
                }
                tensors.insert(name.clone(), Tensor { file: i, dtype, shape, start: base + a, end: base + b });
            }
            maps.push(m);
        }
        SafeTensors { maps, tensors }
    }

    /// The `[rows, cols]` matrix `name` as an f32 row reader.
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Matrix<'_> {
        let t = self.tensors.get(name).unwrap_or_else(|| die(format!("tensor {name} not found")));
        if t.shape != [rows, cols] {
            die(format!("{name}: shape {:?}, expected [{rows}, {cols}]", t.shape));
        }
        let elem = match t.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            d => die(format!("{name}: unsupported dtype {d}")),
        };
        if t.end - t.start != rows * cols * elem {
            die(format!("{name}: data size does not match its shape"));
        }
        Matrix { bytes: &self.maps[t.file][t.start..t.end], dtype: t.dtype.clone(), cols }
    }
}

struct Matrix<'a> {
    bytes: &'a [u8],
    dtype: String,
    cols: usize,
}

impl Matrix<'_> {
    fn row(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        match self.dtype.as_str() {
            "BF16" => {
                for (o, b) in out.iter_mut().zip(self.bytes[r * c * 2..(r + 1) * c * 2].chunks_exact(2)) {
                    *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                }
            }
            "F16" => {
                for (o, b) in out.iter_mut().zip(self.bytes[r * c * 2..(r + 1) * c * 2].chunks_exact(2)) {
                    *o = llm_rs::f16::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                }
            }
            _ => {
                for (o, b) in out.iter_mut().zip(self.bytes[r * c * 4..(r + 1) * c * 4].chunks_exact(4)) {
                    *o = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
    }
}

/// Quantises a whole matrix to `wt`, rows split across all cores; returns
/// the relative RMS error (quantised vs original).
fn quantize_matrix(m: &Matrix, rows: usize, wt: WType) -> (Vec<u8>, f64) {
    let k = m.cols;
    let rb = wt.row_bytes(k);
    let mut out = vec![0u8; rows * rb];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads).max(1);
    let errs: Vec<(f64, f64)> = std::thread::scope(|sc| {
        let handles: Vec<_> = out
            .chunks_mut(per * rb)
            .enumerate()
            .map(|(i, chunk)| {
                sc.spawn(move || {
                    let mut w = vec![0f32; k];
                    let mut back = vec![0f32; k];
                    let (mut num, mut den) = (0f64, 0f64);
                    for (j, dst) in chunk.chunks_mut(rb).enumerate() {
                        m.row(i * per + j, &mut w);
                        quantize_row(&w, wt, dst);
                        llm_rs::q8::dequant_row(dst, k, wt, &mut back);
                        for (a, b) in w.iter().zip(&back) {
                            num += ((a - b) as f64).powi(2);
                            den += (*a as f64).powi(2);
                        }
                    }
                    (num, den)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (num, den) = errs.iter().fold((0f64, 0f64), |(a, b), (n, d)| (a + n, b + d));
    (out, (num / den.max(f64::MIN_POSITIVE)).sqrt())
}

struct Out {
    w: BufWriter<File>,
    pos: u64,
}

impl Out {
    fn write(&mut self, b: &[u8]) {
        self.w.write_all(b).unwrap_or_else(|e| die(format!("write: {e}")));
        self.pos += b.len() as u64;
    }
    fn pad64(&mut self) -> u64 {
        let pad = (64 - self.pos % 64) % 64;
        self.write(&vec![0u8; pad as usize]);
        self.pos
    }
}

fn main() {
    let (mut from, mut weights, mut out_path, mut embed) = (None, None, None, WType::Q8F16);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| die(format!("{a} needs a value\n{USAGE}")));
        match a.as_str() {
            "--from" => from = Some(PathBuf::from(val())),
            "--weights" => weights = Some(PathBuf::from(val())),
            "--out" => out_path = Some(PathBuf::from(val())),
            "--embed" => {
                embed = match val().as_str() {
                    "q8" => WType::Q8F16,
                    "q4" => WType::Q4F16,
                    v => die(format!("--embed {v}: expected q8 or q4")),
                }
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            _ => die(format!("unknown argument {a}\n{USAGE}")),
        }
    }
    let (Some(from), Some(weights), Some(out_path)) = (from, weights, out_path) else {
        eprint!("{USAGE}");
        exit(1);
    };
    let t0 = Instant::now();

    let src = Model::open(&from).unwrap_or_else(|e| die(e));
    if src.emb_type != WType::Q8F16 || src.layer_type != WType::Q8F16 {
        die("--from must be an .asmbin v2 (Q8, fp16 scales)");
    }
    let sb = src.bytes();
    let h = &src.header;
    let c = &src.cfg;
    let st = SafeTensors::open(&weights);
    let lt = WType::Q4F16;

    let file = File::create(&out_path).unwrap_or_else(|e| die(format!("{}: {e}", out_path.display())));
    let mut o = Out { w: BufWriter::with_capacity(8 << 20, file), pos: 0 };
    o.write(&[0u8; HEADER_BYTES]);

    // Tokenizer section: copied verbatim (its internal offsets are relative),
    // up to the end of its last table, wherever the section sits in the file.
    let off_tok = o.pad64();
    let t = &src.tok;
    let tok_end = [
        t.b2t + TOK_B2T_BYTES as usize,
        t.offsets + (c.vocab_size + 1) * 4,
        t.bytes + t.bytes_len,
        t.ht + TOK_HT_BYTES as usize,
    ]
    .into_iter()
    .max()
    .unwrap();
    o.write(&sb[h.off_tokenizer as usize..tok_end]);

    // Tied embedding / LM head
    let off_embed = o.pad64();
    if embed == WType::Q8F16 {
        let len = c.vocab_size * WType::Q8F16.row_bytes(c.dim);
        o.write(&sb[src.embed..src.embed + len]);
        eprintln!("embed_tokens: copied Q8 ({} MiB)", len >> 20);
    } else {
        let m = st.matrix("model.embed_tokens.weight", c.vocab_size, c.dim);
        let (q, err) = quantize_matrix(&m, c.vocab_size, embed);
        eprintln!("embed_tokens: Q4 ({} MiB), rel RMS error {err:.4}", q.len() >> 20);
        o.write(&q);
    }

    // Layers: 4 norm vectors copied, 7 matrices quantised from safetensors.
    let off_layers = o.pad64();
    let mut stride = 0u64;
    let (dim, hid, qd, kvd) = (c.dim, c.hidden_dim, c.q_dim, c.kv_dim);
    let mut err_sum = 0f64;
    for (l, layer) in src.layers.iter().enumerate() {
        let start = o.pad64();
        let norms = (2 * dim + 2 * c.head_dim) * 4;
        o.write(&sb[layer.off.in_norm..layer.off.in_norm + norms]);
        let p = format!("model.layers.{l}");
        let mats = [
            (format!("{p}.self_attn.q_proj.weight"), qd, dim),
            (format!("{p}.self_attn.k_proj.weight"), kvd, dim),
            (format!("{p}.self_attn.v_proj.weight"), kvd, dim),
            (format!("{p}.self_attn.o_proj.weight"), dim, qd),
            (format!("{p}.mlp.gate_proj.weight"), hid, dim),
            (format!("{p}.mlp.up_proj.weight"), hid, dim),
            (format!("{p}.mlp.down_proj.weight"), dim, hid),
        ];
        for (name, rows, cols) in &mats {
            o.pad64();
            let (q, err) = quantize_matrix(&st.matrix(name, *rows, *cols), *rows, lt);
            err_sum += err;
            o.write(&q);
        }
        let this = o.pad64() - start;
        if l == 0 {
            stride = this;
            let want = layer_offsets(0, c, lt).end.div_ceil(64) * 64;
            assert_eq!(stride, want, "layer layout differs from the loader's");
        } else {
            assert_eq!(this, stride, "layer {l} stride differs");
        }
        eprint!("\rlayers: {}/{}", l + 1, c.n_layers);
    }
    eprintln!(", Q4 mean rel RMS error {:.4}", err_sum / (7 * c.n_layers) as f64);

    let off_final = o.pad64();
    o.write(&sb[h.off_final_norm as usize..h.off_final_norm as usize + dim * 4]);
    let size = o.pad64();

    // Header: the source's, with version 3, the Q4 flags and new offsets.
    let mut hdr = sb[..HEADER_BYTES].to_vec();
    let put32 = |hdr: &mut Vec<u8>, at: usize, v: u32| hdr[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 = |hdr: &mut Vec<u8>, at: usize, v: u64| hdr[at..at + 8].copy_from_slice(&v.to_le_bytes());
    put32(&mut hdr, 4, 3);
    // v2 implies fp16 scales by its version alone; v3 must say so in flags.
    let flags = h.flags | FLAG_FP16_SCALES | FLAG_Q4_LAYERS | if embed == WType::Q4F16 { FLAG_Q4_EMBED } else { 0 };
    put32(&mut hdr, 60, flags);
    for (at, v) in [(64, off_tok), (72, off_embed), (80, off_layers), (88, stride), (96, off_final), (104, size), (112, 0)] {
        put64(&mut hdr, at, v);
    }
    o.w.flush().unwrap_or_else(|e| die(format!("write: {e}")));
    let mut f = o.w.into_inner().unwrap_or_else(|e| die(format!("write: {e}")));
    f.seek(SeekFrom::Start(0)).and_then(|_| f.write_all(&hdr)).unwrap_or_else(|e| die(format!("write: {e}")));
    drop(f);

    // Re-open through the normal loader: every check must pass.
    let m = Model::open(&out_path).unwrap_or_else(|e| die(format!("written file does not load: {e}")));
    eprintln!(
        "wrote {} ({} bytes = {:.2} MiB, embed {}, layers {}) in {:.1} s",
        out_path.display(),
        size,
        size as f64 / (1 << 20) as f64,
        m.emb_type.name(),
        m.layer_type.name(),
        t0.elapsed().as_secs_f64()
    );
}
