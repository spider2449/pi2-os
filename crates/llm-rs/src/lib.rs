//! Qwen3 Q8_0 inference engine: a Rust port of phase 01 of llm.asm
//! (<https://github.com/alesha-pro/llm.asm>, `01-qwen3-inference` + `shared/`).
//!
//! It reads the same `.asmbin` files (v1 FP32 block scales and v2 FP16 block
//! scales) that `scripts/export_weights.py` writes, and runs the same model:
//! GQA, per-head QK-Norm, split-half NeoX RoPE, SwiGLU MLP, tied LM head,
//! byte-level BPE through the pre-built merge hash table, Qwen3 chat template.

// These lints suggest APIs newer than the workspace MSRV (1.80):
// `as_chunks` (1.88), `is_multiple_of` (1.87), `Option::is_none_or` (1.82).
#![allow(unknown_lints)]
#![allow(clippy::chunks_exact_to_as_chunks, clippy::manual_is_multiple_of, clippy::unnecessary_map_or)]

pub mod engine;
pub mod f16;
pub mod math;
pub mod model;
pub mod pool;
pub mod q8;
pub mod quant;
pub mod sampler;
pub mod tokenizer;
