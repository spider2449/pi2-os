# llm-rs

[llm.asm](https://github.com/alesha-pro/llm.asm) **phase 01（`01-qwen3-inference/` + `shared/`）的 Rust 改寫**：
Qwen3（0.6B / 1.7B / 4B 等 tied-embedding 版本）Q8_0 推論引擎，另外擴充了 Q4 權重格式（見〈Q4 量化〉）。

- 讀取原專案 `scripts/export_weights.py` 產生的 **同一個 `.asmbin` 檔**（v2 FP16 block scale 與 v1 FP32 block scale 皆自動判別），以 `mmap` 零拷貝載入。
- 完整 Qwen3 架構：GQA、逐 head QK-Norm、split-half NeoX RoPE、SwiGLU、tied LM head、跨回合保留 KV-cache 的 `--chat`。
- 內建 byte-level BPE：直接使用 `.asmbin` 中預先建好的 2^19 槽 Fibonacci hash merge table，演算法與 asm 相同（最低 rank 優先、同 rank 取最左）。
- 兩種 matmul 模式，對應 asm 的編譯期 `FAST_Q8`：
  - 預設 **INT8×INT8**（`FAST_Q8=1`）：activation 每次 matmul 先量化成 Q8_0，x86-64 有 AVX2+FMA 時用與 asm 相同的 `vpsignb`/`vpmaddubsw`/`vpmaddwd` 配方，32-bit ARM 有 NEON 時用 inline asm NEON kernel（見下方 Pi 2 一節），否則走可攜 scalar kernel。
  - `--exact`：Q8_0 權重 × FP32 activation（`FAST_Q8=0`）。
- **批次 prefill**：prompt 每 `-b`（預設 16）個 token 一起過每一層，每列權重讀一次就套用到整批；每列內積與逐 token 的計算完全相同，所以結果和一次一個 token **逐位元相同**（有測試）。decode 就是 batch = 1。
- 常駐 thread pool（spin 後 condvar 休眠，聊天閒置時 0% CPU），矩陣列以 4 列對齊靜態切分：**結果與執行緒數無關、逐位元相同**。
- 相依：`memmap2`、`serde_json`（只有 `llm-rs-quant` 讀 safetensors header 用到，workspace 原本就有）；32-bit ARM Linux 另加 `libc`（偵測 NEON）。

## 與 asm 版的差異

| 項目 | asm | llm-rs |
|---|---|---|
| 平台 | Linux x86-64 static ELF，需 AVX2+FMA+F16C（或 AVX1 build） | 任何 Rust 支援的平台；執行期偵測 AVX2（x86-64）或 NEON（armv7），沒有就用 scalar |
| exp / sin / cos / log | 自寫多項式（無 libm） | Rust 標準函式庫 |
| fp16 scale 轉換 | F16C `vcvtph2ps` | 64K 查表（精確） |
| fused QKV / gate+up | 假設矩陣在檔案中相鄰 | 以「矩陣段」列表一次 dispatch，不需相鄰假設 |
| prefill | 一次一個 token（GEMV） | 每批最多 `-b` 個 token（同一份權重重用） |
| `--tokens` | 數字以外的字元都當分隔 | 以逗號分隔，非法或超出詞表的 id 直接報錯 |
| 統計輸出 | `[asm-llm] ...` | `[llm-rs] ...`，另附 `kernel=` |

數值上與 asm 不保證逐位元相同（f32 加總順序與數學函式不同），但模型、量化格式、取樣演算法一致。
注意：`--topp` 沿用 asm 的實作 —— 不是排序後的 nucleus，而是捨棄 `p < max_p × (1 − topp)` 的 token（min-p 式截尾）後在剩餘機率上抽樣。

## 使用

```sh
# 1. 用原專案的 Python 工具匯出權重（只需做一次）
hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json --local-dir models/qwen3-0.6b-bf16
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin

# 2. 建置（建議加 target-cpu=native 讓 scalar 部分也用上 SIMD）
RUSTFLAGS="-C target-cpu=native" cargo build --release -p llm-rs

# 3. 執行
target/release/llm-rs -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128
target/release/llm-rs -m models/qwen3-0.6b-q8_0.asmbin --chat
target/release/llm-rs -m models/qwen3-0.6b-q8_0.asmbin -p "What is 17 * 23?" -n 512 --think
target/release/llm-rs -m models/qwen3-0.6b-q8_0.asmbin -p "..." --temp 0.6 --topp 0.95 --seed 1337
```

| 參數 | 預設 | 說明 |
|---|---:|---|
| `-m <path>` | 必填 | `.asmbin` 模型 |
| `-p <text>` | `Hello!` | 使用者 prompt（UTF-8；超過 8192 bytes 只取最後 8192） |
| `-n <int>` | `128` | 最多產生的 token 數（上限 8192） |
| `-t <int>` | 自動 | 執行緒數，預設 `min(32, max(1, 可用 CPU − 1))`，上限 64 |
| `-c <int>` | `2048` | KV-cache 長度（0 或超過檔頭上限則用檔頭的 `max_seq_len`） |
| `-b <int>` | `16` | prefill 每批 token 數；1 = 與 asm 相同的一次一個。暫存記憶體約隨它線性成長 |
| `--chat` | 關 | 互動多回合聊天：`/clear`（`/new`、`/reset`）、`/think`、`/nothink`、`/quit`（`/exit`、Ctrl-D） |
| `--think` | 關 | Qwen3 `<think>` 推理模式 |
| `--raw` | 關 | 不套 chat template，直接編碼 prompt |
| `--tokens <csv>` | — | 直接餵 token id |
| `--temp <float>` | `0.0` | 溫度（0 = greedy argmax） |
| `--topp <float>` | `0.95` | 見上方說明 |
| `--seed <uint>` | `42` | xorshift64* 種子 |
| `--exact` | 關 | Q8_0 × FP32 matmul |
| `--mlock` | 關 | 把模型 mlock 在 RAM（需 root / `CAP_IPC_LOCK`），失敗只警告 |
| `--dump-logits <path>` | — | 輸出 prefill 後的 FP32 logits |
| `--print-tokens` | 關 | 在 stderr 印出 `PROMPT_TOKENS:` / `GEN_TOKENS:` |
| `--ppl <file>` | — | 計算文字檔的 perplexity（不套 template，最多 `-c` 個 token）後結束；用來比較量化品質 |

離開碼：1 用法錯誤、2 模型載入失敗、3 空 prompt。不認得的參數會警告後忽略（asm 是直接忽略）。

**prompt 太長**：context 會先保留 `min(-n, ctx/4)` 個 token 給回覆，prompt 放不下時印出警告，並丟掉使用者文字**開頭**的 token；chat template 的頭尾（`<|im_start|>user`、`<|im_end|>…assistant`）一律保留，所以模型仍會回答，而且看得到文字最後面（通常是問題所在）。`--raw` / `--tokens` 沒有 template，就保留最後的 token。

## Q4 量化（llm-rs 擴充，原版沒有）

decode 受記憶體頻寬限制，每個 token 要把所有權重讀一遍；Q4 讓每個權重從 1.06 byte 降到 0.56 byte。

```sh
# 從原始 BF16 safetensors 量化（不是從 Q8 再量化）；tokenizer、norm 與預設的 Q8 embedding 從 v2 檔複製
target/release/llm-rs-quant --from models/qwen3-0.6b-q8_0.asmbin --weights models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q4.asmbin            # 加 --embed q4 連 embedding / LM head 也用 Q4
target/release/llm-rs -m models/qwen3-0.6b-q4.asmbin -p "..."   # 格式自動判別
```

- **格式**：`.asmbin` v3（版面同 v2；檔頭 flag `8` = 層矩陣 Q4、`16` = embedding Q4）。每 32 個權重一個 fp16 scale，權重是 4-bit 二補數（-8..7），低半位元組是第 j 個、高半位元組是第 j+16 個。原版 asm 與舊版 llm-rs 只認 v1/v2，會拒絕 v3 而不是讀錯。
- **量化方式**：每個 block 試多個候選 scale（最大值對應到 -8.5..-6 或 6..7.5），每個候選先取整、再用最小平方法重算 scale、轉成 fp16、重新取整，選平方誤差最小的。0.6B 全部層約 7 秒（12 執行緒）。
- **kernel**：AVX2 與 NEON（`neon-x4`）都有 Q4 版本，載入時把 4-bit 展開成 int8，之後和 Q8 kernel 相同；CPU 沒有 VFPv4 的 ARM 走 scalar。
- **品質**（Qwen3-0.6B，PC，INT8 activation，1023 token；perplexity 越低越好）：

  | 模型 | 大小 | 英文（`LICENSE-APACHE`） | 中文（根目錄 `README.md`） |
  |---|---:|---:|---:|
  | Q8（v2） | 614 MiB | 7.82 | 45.93 |
  | Q4 層 + Q8 embedding（預設） | 404 MiB | 9.64（+23%） | 53.16（+16%） |
  | 全 Q4（`--embed q4`） | 329 MiB | 9.96（+27%） | 54.27（+18%） |

  生成的文字仍然通順，但細節會不同（例如中文回答從繁體變成簡體）。0.6B 這種小模型對 4-bit 特別敏感。
- **Pi 2 實測**（4 執行緒、`--mlock`；decode 為 64 token，prefill 為 204 token、`-b 16`）：

  | 模型 | decode | prefill | `--mlock` 載入 |
  |---|---:|---:|---:|
  | Q8（v2） | 1.71 tok/s | 4.28 tok/s | 27.0 秒 |
  | Q4 層 + Q8 embedding | **2.41 tok/s**（+41%） | 4.17 tok/s | 17.1 秒 |
  | 全 Q4 | **2.83 tok/s**（+65%） | 4.17 tok/s | 14.5 秒 |

  decode 受頻寬限制，所以跟著位元組數變快；prefill 受運算限制，Q4 要多做展開，不會變快。kbench（K=1024）：4 核讀 DRAM 時 Q4 kernel 1.96 GMAC/s，Q8 1.19 GMAC/s。

## 在 Raspberry Pi 2（pios，armv7）上跑

```sh
# 交叉編譯（用 rust-lld 連結 musl static binary；RUSTFLAGS 會蓋掉 .cargo/config.toml，所以 cortex-a7 要重寫一次）
RUSTFLAGS="-C target-cpu=cortex-a7 -C target-feature=+crt-static -C linker=rust-lld -C link-self-contained=yes" \
  cargo build --release -p llm-rs --target armv7-unknown-linux-musleabihf

# 在 Pi 上：縮小 context、4 執行緒、把模型鎖在 RAM（需 root 或 CAP_IPC_LOCK）
llm-rs -m /data/qwen3-0.6b-q8_0.asmbin -p "What is the capital of France?" -n 64 -t 4 -c 256 --mlock
```

- **NEON kernel**：armv7 的 NEON intrinsics 在 stable Rust 不可用，所以 `q8.rs` 用 inline asm，只用 d0–d15（任何 armv7 編譯設定都能組譯）。執行期以 `getauxval(AT_HWCAP)` 選 kernel：
  - `neon-x4`（NEON + VFPv4，Pi 2 走這個）：每圈 4 個 block、交錯排程；`vmull.s8` + `vmlal.s8` 先在 int16 累加兩個乘積（2 × 127² < 32767），4 個 block 的整數和共用一次 `vcvt` 與 `vmla`；fp16 scale 在迴圈裡用 `vcvt.f32.f16` 轉換。
  - `neon-x1`：有 NEON 但沒有 VFPv4 且模型是 fp16 scale 時的備援（每次 1 個 block，scale 在 Rust 端換算）。
  - 都沒有就走 scalar。`--exact` 模式一律 scalar。
  - attention 的 f32 dot / axpy：LLVM 不會把 armv7 的 f32 迴圈向量化成 NEON（NEON 不完全符合 IEEE），所以另寫 NEON kernel；同一個 KV head 的 query head 一起算，K/V 只讀一次。Pi 2 上 ~750 token context 時 decode 1.41 → 1.89 tok/s、731 token prefill 245 → 190 秒，產生的 token 不變。
- **kernel 微基準**：`examples/kbench.rs` 比較所有可用 kernel 在 L1 / L2 / DRAM 工作集、單核與多核下的 GMAC/s，並先驗證結果與 scalar 一致：`cargo run --release -p llm-rs --example kbench -- 1024 4`（交叉編譯時加 `--target armv7-unknown-linux-musleabihf --example kbench`，再把 binary 複製到 Pi 執行）。
- **`--mlock`**：每個 token 都要把模型整份讀過；一旦被擠出 page cache 就得從 SD 卡重讀（每 token 數十秒）。`--mlock` 把整份 mmap 鎖在 RAM，失敗時（權限或 `ulimit -l` 不足）只警告並繼續。不論有沒有 `--mlock`，載入時都會 `madvise(MADV_WILLNEED)` 預讀。
- **記憶體**：模型 614 MB（v2）；KV-cache = `2 × n_layers × ctx × kv_dim × 4` B，0.6B 在 `-c 256` 為 59 MB、`-c 512` 為 117 MB、`-c 2048` 為 470 MB。1 GB 的 Pi 2 請用 `-c 512` 以下。
- **Pi 2 實測**（4 執行緒、`--mlock`，模型已在 RAM；`neon-x4` kernel）：
  | | 舊 kernel（`neon-x1`） | `neon-x4` |
  |---|---:|---:|
  | decode | 1.13 tok/s | **1.73 tok/s** |
  | prefill 204 token，`-b 1` | 1.52 tok/s（134 秒） | 2.17 tok/s（94 秒） |
  | prefill 204 token，`-b 16` | 2.12 tok/s（96 秒） | **4.37 tok/s（47 秒）** |

  所有組合產生的 token 完全相同。kbench：4 核讀 DRAM 約 1.19 GMAC/s（≈ 每秒 1.2 GB 權重），decode 1.73 tok/s × 614 MB ≈ 1.06 GB/s，已接近 Pi 2 的記憶體頻寬上限；再改 kernel 對 decode 幫助有限，prefill（運算瓶頸）仍有空間。
- **qemu 驗證**（`qemu-arm -cpu cortex-a7`，不是真機，速度不代表 Pi 2）：真實 Qwen3-0.6B 回答正確、`kernel=neon`、以 root 執行時 `--mlock` 成功。和 x86 版比，`--exact` logits 最大誤差 2.2e-5；INT8 模式產生的 token 相同，logits 差 0.6，這是 INT8 重新量化放大浮點差異所致，和 asm 的 AVX1/AVX2 build 間的差異同類。

## 測試

```sh
cargo test -p llm-rs --release
```

不需要真實權重：`tests/synthetic.rs` 依 exporter 的版面造出一個小型 `.asmbin`（v1、v2，以及 Q4 的 v3），
將引擎輸出與一份 f64 的直譯參考實作比對（`--exact` 模式 logits 最大誤差 < 1e-3、INT8 模式 cosine > 0.999），
並檢查 1/2/3/5 執行緒結果逐位元相同、AVX2（或 NEON）與 scalar kernel 一致、tokenizer merge 與 chat template、以及壞檔的錯誤訊息。

armv7 版可以用 qemu user-mode 跑同一套測試（例如 WSL 裡的 `qemu-arm-static -cpu cortex-a7 <test binary>`），NEON kernel 會實際被執行。

## 程式結構

| 檔案 | 對應 asm | 內容 |
|---|---|---|
| `src/main.rs` | `01-qwen3-inference/main.asm` | CLI、prefill/decode 迴圈、聊天模式、統計 |
| `src/model.rs` | `transformer.asm` `model_init` / `model_check` | 檔頭解析、所有邊界檢查、各層 tensor 位移 |
| `src/engine.rs` | `transformer.asm`、`threads.asm` | forward pass、KV-cache（head-major）、平行 GQA、fused matmul dispatch |
| `src/q8.rs` | `matmul.asm` | 權重格式（Q8 / Q4）、dequant、activation 量化、scalar / AVX2 / NEON kernel |
| `src/quant.rs` | — | 匯出端的 Q4 / Q8 權重量化 |
| `src/bin/llm-rs-quant.rs` | — | 從 safetensors 寫出 `.asmbin` v3 |
| `examples/kbench.rs` | — | kernel 微基準 |
| `src/math.rs` | `math.asm` | RMSNorm、softmax、SiLU、RoPE、argmax |
| `src/sampler.rs` | `math.asm` `sample_top_p` | 溫度取樣、xorshift64* |
| `src/tokenizer.rs` | `tokenizer.asm` | BPE、chat template、token bytes |
| `src/pool.rs` | `threads.asm` | thread pool |
| `src/f16.rs` | — | fp16 ↔ f32 |
