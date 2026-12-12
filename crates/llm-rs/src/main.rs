//! `llm-rs`: CLI of the Qwen3 Q8_0 engine (asm: `01-qwen3-inference/main.asm`).

use std::fs::File;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::exit;
use std::time::Instant;

use llm_rs::engine::{Engine, DEFAULT_BATCH};
use llm_rs::model::{Model, TOK_IM_END, TOK_NL};
use llm_rs::pool::{default_threads, MAX_THREADS};
use llm_rs::q8::{Kernel, Mode};
use llm_rs::sampler::Sampler;
use llm_rs::tokenizer::{tail_str, Prompt, Tokenizer};

/// `--tokens` limit.
const MAX_PROMPT_TOKENS: usize = 8192;
/// Prompt text limit in bytes (its last bytes are kept); encoding is
/// quadratic in the length and the context is far shorter anyway.
const MAX_PROMPT_BYTES: usize = 8192;
const MAX_GEN_TOKENS: usize = 8192;

const USAGE: &str = "\
llm-rs (Rust port of llm.asm: Qwen3 Q8_0 .asmbin inference)
Usage: llm-rs -m <model.asmbin> [options]
  -m <path>            Path to .asmbin model (required)
  -p <prompt>          Prompt text (default: Hello!)
  -n <max_tokens>      Max generated tokens (default: 128)
  -t <threads>         Thread count (default: auto)
  -c <ctx_len>         Max context / KV cache length (default: 2048)
  -b <batch>           Prompt tokens per prefill batch (default: 16; 1 = one at a time)
  --chat               Interactive multi-turn chat (preserves KV-cache)
  --think              Enable Qwen3 <think> reasoning mode
  --raw                Do not wrap prompt in Qwen3 chat template
  --tokens <csv>       Pass exact comma-separated token IDs
  --temp <float>       Temperature (0.0 = greedy, default: 0.0)
  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)
  --seed <uint>        PRNG seed for sampling (default: 42)
  --exact              Q8_0 x FP32 matmul (asm FAST_Q8=0) instead of INT8 x INT8
  --mlock              Pin the model in RAM (mlock; needs root or CAP_IPC_LOCK)
  --dump-logits <path> Dump float32 prefill logits to file
  --print-tokens       Print prompt & generated token IDs to stderr
  --ppl <file>         Print the perplexity of a text file (raw, up to -c tokens) and exit
";

struct Opts {
    model: Option<PathBuf>,
    prompt: String,
    has_prompt: bool,
    max_tok: usize,
    threads: usize,
    ctx_len: usize,
    batch: usize,
    think: bool,
    raw: bool,
    chat: bool,
    tokens_csv: Option<String>,
    dump_logits: Option<PathBuf>,
    ppl: Option<PathBuf>,
    print_tokens: bool,
    temp: f32,
    topp: f32,
    seed: u64,
    mode: Mode,
    mlock: bool,
}

fn usage() -> ! {
    eprint!("{USAGE}");
    exit(1);
}

fn parse_args() -> Opts {
    let mut o = Opts {
        model: None,
        prompt: "Hello!".into(),
        has_prompt: false,
        max_tok: 128,
        threads: 0,
        ctx_len: 2048,
        batch: DEFAULT_BATCH,
        think: false,
        raw: false,
        chat: false,
        tokens_csv: None,
        dump_logits: None,
        ppl: None,
        print_tokens: false,
        temp: 0.0,
        topp: 0.95,
        seed: 42,
        mode: Mode::Int8,
        mlock: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        fn num<T: std::str::FromStr>(s: String) -> T {
            s.trim().parse().unwrap_or_else(|_| {
                eprintln!("error: bad number: {s}");
                exit(1)
            })
        }
        match a.as_str() {
            "-m" => o.model = Some(val().into()),
            "-p" => {
                o.prompt = val();
                o.has_prompt = true;
            }
            "-n" => o.max_tok = num::<usize>(val()).min(MAX_GEN_TOKENS),
            "-t" => o.threads = num(val()),
            "-c" => o.ctx_len = num(val()),
            "-b" => o.batch = num(val()),
            "--think" => o.think = true,
            "--raw" => o.raw = true,
            "--chat" => o.chat = true,
            "--tokens" => o.tokens_csv = Some(val()),
            "--temp" => o.temp = num(val()),
            "--topp" => o.topp = num(val()),
            "--seed" => o.seed = num(val()),
            "--dump-logits" => o.dump_logits = Some(val().into()),
            "--print-tokens" => o.print_tokens = true,
            "--ppl" => o.ppl = Some(val().into()),
            "--exact" => o.mode = Mode::Exact,
            "--mlock" => o.mlock = true,
            "-h" | "--help" => usage(),
            // The asm ignores unknown arguments; keep going, but say so.
            _ => eprintln!("warning: unknown argument ignored: {a}"),
        }
    }
    o
}

struct Session<'m> {
    eng: Engine<'m>,
    tok: Tokenizer<'m>,
    sampler: Sampler,
    probs: Vec<f32>,
    eos: [u32; 2],
    chat_pos: usize,
}

fn csv_line(label: &str, toks: &[u32]) {
    let s: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
    eprintln!("{label}{}", s.join(","));
}

impl Session<'_> {
    fn pick(&mut self) -> u32 {
        self.sampler.pick(self.eng.logits(), &mut self.probs)
    }

    /// Encodes `text` (its last [`MAX_PROMPT_BYTES`]) per `--raw` / `--think`.
    fn prompt(&self, o: &Opts, text: &str) -> Prompt {
        let kept = tail_str(text, MAX_PROMPT_BYTES);
        if kept.len() < text.len() {
            eprintln!(
                "warning: prompt is {} bytes, only its last {} are used (limit {MAX_PROMPT_BYTES})",
                text.len(),
                kept.len()
            );
        }
        self.tok.chat_prompt(kept, o.raw, o.think)
    }

    /// Prefill from `chat_pos`, then stream decode (asm: `run_tokens`).
    fn run_tokens(&mut self, o: &Opts, prompt: &Prompt) {
        let max_seq = self.eng.max_seq();
        // Context kept free for the reply: -n tokens, at most a quarter of it.
        let reserve = o.max_tok.min(max_seq / 4);
        if o.chat && self.chat_pos > 0 && self.chat_pos + prompt.len() + reserve > max_seq {
            self.chat_pos = 0;
            eprintln!("[chat] context full, resetting KV-cache");
        }
        // After a reset (or on the first turn) chat_pos is 0 and reserve <=
        // max_seq / 4; otherwise the prompt and reserve fit after chat_pos.
        let limit = (max_seq - self.chat_pos).saturating_sub(reserve).max(1);
        let (prompt, dropped) = prompt.fit(limit);
        if dropped > 0 {
            eprintln!(
                "warning: prompt is {} tokens, only {} fit in the context ({max_seq}, {reserve} kept for the reply): \
                 dropped the first {dropped} tokens of the text (raise -c or shorten it)",
                prompt.len() + dropped,
                prompt.len()
            );
        }
        let prompt = &prompt[..];
        if o.print_tokens {
            csv_line("PROMPT_TOKENS:", prompt);
        }

        // Prefill
        let t0 = Instant::now();
        let mut pos = self.chat_pos;
        let batch = self.eng.batch();
        let n_chunks = prompt.len().div_ceil(batch);
        for (i, chunk) in prompt.chunks(batch).enumerate() {
            self.eng.forward_batch(chunk, pos, i + 1 == n_chunks);
            pos += chunk.len();
        }
        let prefill = t0.elapsed();

        if let Some(path) = &o.dump_logits {
            let bytes: Vec<u8> = self.eng.logits().iter().flat_map(|v| v.to_le_bytes()).collect();
            if let Err(e) = File::create(path).and_then(|mut f| f.write_all(&bytes)) {
                eprintln!("warning: cannot write {}: {e}", path.display());
            }
        }

        // Decode
        let mut next = self.pick();
        let t1 = Instant::now();
        let mut gen = Vec::new();
        let mut unfed = false;
        // Forward passes timed by `decode` (the first token comes from prefill).
        let mut passes = 0usize;
        let stdout = io::stdout();
        let mut out = stdout.lock();
        while gen.len() < o.max_tok && !self.eos.contains(&next) {
            gen.push(next);
            let _ = out.write_all(self.tok.token_bytes(next));
            let _ = out.flush();
            if gen.len() >= o.max_tok {
                unfed = true;
                break;
            }
            if pos >= max_seq {
                break;
            }
            self.eng.forward(next, pos, true);
            passes += 1;
            pos += 1;
            next = self.pick();
        }
        let decode = t1.elapsed();
        let _ = out.write_all(b"\n");
        let _ = out.flush();
        drop(out);

        // Chat: close the assistant turn in the KV-cache.
        if o.chat {
            if unfed && pos < max_seq {
                self.eng.forward(next, pos, false);
                pos += 1;
            }
            if !o.raw && pos + 2 <= max_seq {
                self.eng.forward(TOK_IM_END, pos, false);
                self.eng.forward(TOK_NL, pos + 1, false);
                pos += 2;
            }
            self.chat_pos = pos;
        }

        if o.print_tokens {
            csv_line("GEN_TOKENS:", &gen);
        }

        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        let rate = |n: usize, d: std::time::Duration| if n == 0 { 0.0 } else { n as f64 / d.as_secs_f64().max(1e-9) };
        eprintln!(
            "[llm-rs] prefill: {} tok in {:.2} ms ({:.2} tok/s, batch={})",
            prompt.len(),
            ms(prefill),
            rate(prompt.len(), prefill),
            self.eng.batch()
        );
        let tail = if o.chat { format!(") ctx={pos}/{max_seq}") } else { ")".to_string() };
        eprintln!(
            "[llm-rs] decode : {} tok in {:.2} ms ({:.2} tok/s, threads={}, kernel={}{tail}",
            gen.len(),
            ms(decode),
            rate(passes, decode),
            self.eng.threads(),
            self.eng.kernel_name()
        );
    }
}

fn parse_csv(s: &str, vocab: usize) -> Vec<u32> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .take(MAX_PROMPT_TOKENS)
        .map(|t| match t.parse::<u32>() {
            Ok(v) if (v as usize) < vocab => v,
            _ => {
                eprintln!("error: bad token id in --tokens: {t}");
                exit(1)
            }
        })
        .collect()
}

/// Perplexity of `text` (raw bytes, no chat template): each token predicts
/// the next; at most `max_seq` tokens are scored. Lower is better; compare
/// models on the same text, context length and mode.
fn perplexity(eng: &mut Engine, tok: &Tokenizer, text: &[u8]) {
    let toks = tok.encode(text, text.len());
    let n = toks.len().min(eng.max_seq());
    if n < 2 {
        eprintln!("error: --ppl text is shorter than 2 tokens");
        exit(3);
    }
    let t = Instant::now();
    let mut nll = 0f64;
    for i in 0..n - 1 {
        eng.forward(toks[i], i, true);
        let l = eng.logits();
        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = max + l.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
        nll += lse - l[toks[i + 1] as usize] as f64;
    }
    let ppl = (nll / (n - 1) as f64).exp();
    println!("ppl {ppl:.4} over {} tokens", n - 1);
    eprintln!("[llm-rs] ppl: {ppl:.4} over {} tokens ({:.1} s)", n - 1, t.elapsed().as_secs_f64());
}

fn main() {
    let o = parse_args();
    let Some(path) = o.model.clone() else { usage() };

    let model = match Model::open(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            exit(2);
        }
    };
    model.prefetch();
    if o.mlock {
        let t = Instant::now();
        match model.lock_in_memory() {
            Ok(()) => eprintln!("[llm-rs] model locked in RAM ({} MiB, {:.1} s)", model.bytes().len() >> 20, t.elapsed().as_secs_f64()),
            Err(e) => eprintln!(
                "warning: --mlock failed: {e} (needs root, CAP_IPC_LOCK or `ulimit -l` >= the model size); continuing unlocked"
            ),
        }
    }
    let threads = if o.threads == 0 { default_threads() } else { o.threads.min(MAX_THREADS) };
    let eng = match Engine::with_options(&model, o.ctx_len, threads, o.mode, Kernel::detect(), o.batch) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            exit(2);
        }
    };
    let mut s = Session {
        eng,
        tok: Tokenizer::new(&model),
        sampler: Sampler::new(o.temp, o.topp, o.seed),
        probs: vec![0.0; model.cfg.vocab_size],
        eos: model.cfg.eos,
        chat_pos: 0,
    };
    eprintln!("[llm-rs] weights: embed {}, layers {}", model.emb_type.name(), model.layer_type.name());

    if let Some(path) = &o.ppl {
        let text = std::fs::read(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read {}: {e}", path.display());
            exit(1)
        });
        perplexity(&mut s.eng, &s.tok, &text);
        return;
    }

    if !o.chat {
        let prompt = match &o.tokens_csv {
            Some(csv) => Prompt::raw(parse_csv(csv, model.cfg.vocab_size)),
            None => s.prompt(&o, &o.prompt),
        };
        if prompt.is_empty() {
            eprintln!("error: empty prompt");
            exit(3);
        }
        s.run_tokens(&o, &prompt);
        return;
    }

    // Interactive multi-turn chat
    eprintln!("Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)");
    let mut o = o;
    if o.has_prompt {
        let p = s.prompt(&o, &o.prompt);
        if !p.is_empty() {
            s.run_tokens(&o, &p);
        }
    }
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        eprint!("\nllm-rs> ");
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => break, // EOF / Ctrl-D
            Ok(_) => {}
        }
        let cmd = line.trim_end_matches(['\n', '\r']).trim_matches([' ', '\t']);
        match cmd {
            "" => continue,
            "/quit" | "/exit" | "exit" => break,
            "/clear" | "/new" | "/reset" => {
                s.chat_pos = 0;
                eprintln!("[chat] history cleared (ctx=0/{})", s.eng.max_seq());
            }
            "/think" => {
                o.think = true;
                eprintln!("[mode] think=1");
            }
            "/nothink" => {
                o.think = false;
                eprintln!("[mode] think=0");
            }
            text => {
                let p = s.prompt(&o, text);
                if !p.is_empty() {
                    s.run_tokens(&o, &p);
                }
            }
        }
    }
}
