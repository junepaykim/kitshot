<img src="src/kitshot/web/static/kitshot.svg" alt="Kitshot logo" width="84" align="right">

# Kitshot

**Local AI portrait pipeline for Football Manager 27.**

Kitshot reads a copy of your FM27 save, ranks who matters from your league's own structure, generates club-kit portraits locally on a consumer GPU (photo or anime), runs automated content and framing checks, and publishes a graphics pack FM27 loads directly. It runs as a multi-process Windows desktop app (tray + WebView2 + loopback FastAPI) with an optional Rust/PyO3 image extension.

<p align="center">
  <img src="docs/images/hero.jpg" alt="Four generated portraits of made-up players in football kits: two photos of men, then two anime women" width="760">
  <br>
  <sub>Four made-up test players: photos by Z-Image-Turbo and RealVisXL V5.0, then anime by Animagine XL 4.0.</sub>
</p>

<p align="center">
  <a href="https://github.com/junepaykim/kitshot/releases/latest"><strong>Download for Windows</strong></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#engineering-decisions">Engineering</a> ·
  <a href="#development-and-verification">Development</a> ·
  <a href="#known-limitations">Limitations</a>
</p>

## Quick start

**Requirements:** 64-bit Windows 10/11, FM27, an NVIDIA Turing+ GPU (GTX 16 / RTX 20 or newer, 6 GB+ VRAM; [experimental AMD Radeon](#installation-and-troubleshooting)), and ~20 GB free disk space for a fresh installation with one portrait model and its dependencies.

1. Download and run `Kitshot-setup-<version>.exe` from the [latest Windows release](https://github.com/junepaykim/kitshot/releases/latest).
2. First launch sets up Python and PyTorch. The setup guide checks your GPU and preselects Z-Image-Turbo on eligible new installations. You can choose any of the three portrait models before reviewing the missing files, download size and applicable model license and use terms. Downloading requires confirmation. Cached files are reused. The model choice is separate from applying the suggested picture-quality settings.
3. Kitshot copies your latest save, queues portraits, and publishes to `graphics/kitshot/`. Choose **Reload Skin** in FM27 when ready.

| Portrait model (selector order) | Recommended use | Fresh model download (including required dependencies) |
|---|---|---:|
| **Photo (Z-Image-Turbo)** | Standard realistic portraits on eligible GPUs. Generation is slower than with RealVisXL, and face-reference redraws are unavailable. | ~9.3 GB |
| **Photo · Low-spec (RealVisXL)** | Realistic portraits on lower-spec GPUs, with face-reference redraws. | ~11.6 GB |
| **Anime (Animagine XL)** | Anime portraits, with face-reference redraws. | ~9.4 GB |

These fresh download estimates assume the pre-quantized variants are enabled. Animagine uses compact INT8 UNet weights, while Z-Image-Turbo uses compact NF4 transformer and INT8 Qwen3 text encoder weights. Both reuse the applicable upstream components and auxiliary models. RealVisXL continues to use its original files. A complete upstream model cache is preferred when present, so existing installations can keep using it without a forced replacement download, deletion or model-setting change. Missing dependencies can still be downloaded with confirmation.

The default Z-Image-Turbo recommendation requires a supported NVIDIA GPU with CUDA compute capability 8.0 or newer, native BF16 and 12 GB+ VRAM. With 12 GB+ VRAM and at least 8 GiB free, it recommends normal mode. The 10–11 GB tier and larger cards under memory pressure can use reduced mode with at least 5.5 GiB free. Below that free-memory threshold, generation waits for memory. The 8–9 GB tier requires explicit opt-in and sufficient free VRAM. RealVisXL is the fallback for unknown or ineligible hardware. Physical 8 GB and 10 GB rollout hardware remains unverified.

If there is insufficient space during setup, select another model folder with enough free space. The guide asks for permission before downloading any missing model files.

## Engineering at a glance

| Challenge | Implementation & measured evidence |
|---|---|
| **[GPU & RAM budgets](#1-gpu-inference-under-memory-constraints)** | Pure-PyTorch weight-only INT8 (SDXL 3:4: **10.95 → 6.88 GiB** VRAM; 1:1 default: **7.76 GiB**) & streamed NF4 (Z-Image-Turbo: **12.2 → 4.3 GiB** load RAM). |
| **[Multi-process isolation](#3-process-isolation-ipc-and-fault-recovery)** | Ephemeral sync child + decoupled GPU worker & CPU companion over bounded RGB slots. Players p90 **1,272 → 77 ms** during a 320 MB sync. |
| **[FM27 binary formats](#2-reverse-engineering-fm27-data-and-upgrade-parity)** | Fail-closed Zstd kit DB reader (**64,990 clubs** in 27.2.1; **89/89** Big-4 coverage) & 27.2.1 upgrade replay parity across **197,268 people**. |
| **[Rust/PyO3 native path](#4-rust-and-pyo3-acceleration-with-pixel-parity)** | Pillow-13 fixed-point bit-exact bicubic resampler & Rayon parallel PNG publishing (**57.0 → 6.4 s** for 58 portraits, **8.9×**). |
| **[SQLite & WebView2 perf](#5-sqlite-and-webview2-performance)** | Partial indexes (**25.8 → 0.37 ms** live snapshot), revision cache (Dashboard FCP **112 → 24 ms** on 230k synthetic people), **0** hidden-window SSE polls. |
| **[Verification discipline](#development-and-verification)** | **3,300+ Python test functions** across 240 modules, AST-enforced pure `core/`, **144** cross-process deterministic golden cases, and data-driven rejections. |

<sub>Measurements span separate workloads on an RTX 4080 Windows/WSL2 PC. Each section below specifies hardware, dataset, configuration and caveats.</sub>

## Architecture

Kitshot isolates every failure domain and memory spike in its own OS process. SQLite (WAL mode) holds roster state, portrait history, retention state and the job queue; the desktop supervisor coordinates child processes over JSON-line pipes while large RGB frames cross a bounded file-slot handoff.

```mermaid
flowchart TB
    FM["FM27 save<br/>(read-only source)"] -->|"snapshot copy"| S["Short-lived sync process<br/>(exits to free parse RAM)"]
    S --> DB[("SQLite (WAL)")]

    T["Desktop supervisor<br/>Tray + FastAPI (127.0.0.1)"]
    W["WebView2 window<br/>(hidden-state bridge)"] <-->|"Loopback HTTP / SSE"| T
    T <-->|"JSON Lines"| S
    T <-->|"JSON Lines"| G["Restartable GPU worker<br/>(sole torch / diffusers import)"]
    T <-->|"RPC"| C["CPU companion<br/>(I/O, cutout, DB commit, publish)"]

    G -->|"RGB write (lease + backpressure)"| P["Bounded pixel slots<br/>(2 candidate + 1 master)"]
    P -->|"read-only mmap"| C

    DB <--> C
    DB <--> T
    C -->|"Rust/PyO3 PNG + config.xml"| FM2["FM27 graphics/kitshot/"]
```

- **Ephemeral sync child** ([`sync_process.py`](src/kitshot/runtime/sync_process.py)): Copies the save to `data/snapshots/`, reads it in two passes, updates SQLite and exits — returning ~1.9 GB of parse memory directly to the OS.
- **Restartable GPU worker** ([`worker_process.py`](src/kitshot/runtime/worker_process.py)): The only process that imports `torch` or `diffusers`. It frees all VRAM after 5 idle minutes or when `fm.exe` starts, and restarts cleanly on CUDA faults without touching the UI or database.
- **CPU companion** ([`companion.py`](src/kitshot/runtime/companion.py)): Owns job claims, candidate/master disk I/O, BiRefNet background matting, SQLite commits and FM pack publishing across dedicated lanes while the GPU immediately starts the next render.
- **Loopback web UI & WebView2 host** ([`shell.py`](src/kitshot/desktop/shell.py), [`app_window.py`](src/kitshot/desktop/app_window.py)): FastAPI + Jinja2 + vanilla JS/CSS on `127.0.0.1` (`SelectorEventLoop` on Windows to avoid Proactor accept failures). On minimized tray start, WebView2 host creation is deferred until first Open, cutting idle app-tree private commit from **270.67 to 63.93 MiB** (trade-off: first Open FCP moves from 303 to 1,866 ms).

## Engineering decisions

### 1. GPU inference under memory constraints

**Constraint:** Fit every full Group A job (3 candidates + 1.5× detail pass + QC) under **8 GiB** of PyTorch reserved VRAM on a shared 16 GB desktop GPU (Windows reserves ~3 GB; FM27 and a browser share the rest), with **zero external CUDA/Triton kernel dependencies** that break Windows packaging.

- **Pure-PyTorch weight-only INT8 & NF4** ([`quantise.py`](src/kitshot/render/quantise.py)):
  - **SDXL (`Animagine XL 4.0`, `RealVisXL V5.0`)**: 700 transformer-block `Linear` layers store per-output-channel INT8 weights (`4.78 → 2.75 GiB`), unpacked to fp16 one layer at a time with `allow_fp16_accumulation` enabled only inside the image pipeline (fp32 preserved for encoders and tagger). On RTX 4080 (3:4 `896×1152 → 1344×1728`), Group A peak reserved VRAM fell from **10.95 → 6.88 GiB** (no ref) and **11.82 → 7.70 GiB** (IP-Adapter reference). Under the current **1:1 default** (`1024² → 1536²`), both SDXL models peak at **7.76 GiB** reserved (`7.08 GiB` allocated, ~21–23 s/job).
  - **Z-Image-Turbo (6B DiT, 9 steps)**: 238 transformer `Linear` layers use 4-bit NormalFloat (QLoRA 16-value codebook, block size 64, 2 codes/byte) unpacked via a **256-entry `F.embedding` byte-pair LUT** — **3.4× faster** than nibble indexing (`2.2 → 0.65 ms` on a `10240×3840` layer, near parity with `bitsandbytes` without `bitsandbytes`). [`zimage.py`](src/kitshot/render/zimage.py) builds the transformer tensor-by-tensor straight from its 24.6 GB legacy upstream fp32 shards onto CUDA, cutting load private RAM from **12.2 → 4.3 GiB** and load time from **20.3 → 13.0–13.8 s** with byte-identical outputs (**6.24 GiB** reserved in both 3:4 and 1:1).
- **Late CFG Skip** ([`renderer.py`](src/kitshot/render/renderer.py), [`test_sdxl_cfg.py`](tests/parity/test_sdxl_cfg.py)): Drops negative conditioning for the final `floor(N/4)` denoising steps (default on, `sdxl_late_cfg_skip = true`). On RTX 4080 (3:4, 3 synthetic players/model): Animagine **18.61 → 17.03 s** (**1.09×**, detail SSIM `0.9513`), RealVisXL **20.89 → 18.38 s** (**1.14×**, detail SSIM `0.9684`), 6/6 EVA02 QC pass, 0 VRAM cost.
- **Encoder lifetime, batched lookahead & tagger residency** ([`worker.py`](src/kitshot/pipeline/worker.py), [`prompt_cache.py`](src/kitshot/render/prompt_cache.py)): On a cache miss, the worker loads text encoders on demand, encodes up to **32 same-model upcoming jobs** (Qwen3-4B mini-batches of ≤8 run **5.8×** faster: `0.662 → 0.115 s`, halving batch size on recoverable OOM), caches up to 128 embeddings, and **immediately releases the text encoders** — cutting WSL warm-cache `RssAnon` while drawing from **2.84 → 1.31 GiB** (Animagine) and **5.50 → 1.34 GiB** (Z-Image-Turbo). On default / 10 GB+ presets, the EVA02 quality tagger stays GPU-resident (`0.273 → 0.066 s`/3-image batch, ~0.6 GiB); 6–9 GB presets offload it between checks and add tiled VAE / UNet offload (targeting down to **3.66 GiB** no-ref / **4.92 GiB** with ref on the `low_6gb` preset under a 5 GiB RTX 4080 cap; physical 6–10 GB cards unverified).
- **Isolated Windows ROCm SDPA probing *(experimental)*** ([`rocm_probe.py`](src/kitshot/render/rocm_probe.py)): Probes Flash and Efficient attention in disposable child processes bound to Windows Job Objects (15 s budget, finite + softmax checks) per exact `(batch, heads, q_len, k_len)` shape before admitting a kernel; untested shapes fall back to ~32 MiB sliced attention.

| Inference approach | Measured trade-off (RTX 4080, 3:4 unless noted) | Decision |
|---|---|---|
| **Weight-only INT8 + fp16 acc** | UNet **4.78 → 2.75 GiB**; 25.9 dB PSNR vs fp16 (> bf16's 24.9 dB); 0 s warm-up; 20/20 QC | **Adopted** |
| **Streamed NF4 (256-entry LUT)** | Z-Image load RAM **12.2 → 4.3 GiB**; **6.24 GiB** peak VRAM; zero kernel deps | **Adopted** |
| **Late CFG Skip (last 25%)** | **1.09×** (Animagine) / **1.14×** (RealVisXL); detail SSIM **0.951–0.968**; 0 VRAM cost | **Adopted** |
| **FP8 + `torch.compile`** | 192 s warm-up on every worker restart; 20.8 dB PSNR; **18/20** QC (lost hair colour) | **Rejected** |
| **DeepCache (`interval=2/3`)** | Up to **2.20×** faster, but detail SSIM **0.68–0.75** with visible pose/anatomy drift | **Rejected** |
| **`torch.compile` (disk cache)** | **281 s** warm-up for **1.04×** over INT8 + fp16acc — unrecoverable across FM27 restarts | **Rejected** |

<sub>Rows come from separate controlled bake-offs (`10-player` quantization study vs `3-player` Late CFG/DeepCache/compile study); speed multipliers are relative to each study's own baseline, not directly cross-comparable.</sub>

<details>
<summary>FP16 vs INT8 visual comparison, full quantization bake-off & Z-Image kernel benchmarks</summary>

| Plain fp16 | Weight-only INT8 + fp16 accumulation |
|---|---|
| <img src="docs/images/fp16-910008.jpg" width="190" alt="Test player drawn in plain fp16"> | <img src="docs/images/int8-910008.jpg" width="190" alt="The same test player drawn with INT8 weights"> |
| <img src="docs/images/fp16-910010.jpg" width="190" alt="Second test player drawn in plain fp16"> | <img src="docs/images/int8-910010.jpg" width="190" alt="The second test player drawn with INT8 weights"> |

**SDXL quantization bake-off (Animagine XL 4.0, 10 synthetic players, identical prompts & seeds):**

| Option | Speed-up (Group A) | PSNR vs fp16 | UNet weights | Start-up wait | QC passed |
|---|---:|---:|---:|---:|---:|
| Plain fp16 | 1.00× | baseline | 4.78 GiB | none | 20/20 |
| bf16 (yardstick) | — | 24.9 dB | 4.78 GiB | none | 20/20 |
| fp16 accumulation | 1.24× | 30.9 dB | 4.78 GiB | none | 20/20 |
| + `torch.compile` | 1.26× | 31.7 dB | 4.78 GiB | 112 s | 20/20 |
| + SageAttention | 1.30× | 22.5 dB | 4.78 GiB | none | 20/20 |
| FP8 + `torch.compile` | 1.36× | 20.8 dB | 2.75 GiB | 192 s | 18/20 |
| INT8 W+A + `torch.compile` | 1.38× | 23.4 dB | 2.75 GiB | 184 s | 20/20 |
| **INT8 weights + fp16 acc (chosen)** | **1.16×** | **25.9 dB** | **2.75 GiB** | **none** | **20/20** |

**Z-Image-Turbo external kernel comparison (interleaved A/B, <1% GPU drift, isolated env):**
- Pure-PyTorch NF4 LUT + SDPA: **35.72 s** (6.24 GiB) vs `bitsandbytes` fused NF4: **35.12 s** (1.02×, 6.51 GiB) vs `bitsandbytes` NF4 + SageAttention 1.0.6: **31.91 s** (1.12×). External kernels were not added because `SageAttention` requires Triton (unbundled on Windows PyTorch) or `nvcc` builds, and `torchao` INT4 requires `mslk`.

**VRAM presets measured on RTX 4080 (3:4 Group A, PyTorch reserved [allocated] GiB):**
- `high` (≥12 GB): `6.88 (6.23)` no-ref / `7.70 (7.03)` ref
- `medium` (10–11 GB, `1152×1472` detail): `5.84 (5.34)` / `6.66 (6.13)`
- `low` (8–9 GB, 2 candidates, no detail, tiled VAE): `4.54 (4.45)` / `5.00 (4.91)`
- `low_6gb` (6–7 GB, + alternating UNet CPU offload, 5 / 5.5 GiB cap): `3.66` / `4.92` (`3.66 GiB` also confirmed on native Windows `1024×1024`)

</details>

### 2. Reverse-engineering FM27 data and upgrade parity

- **Fail-closed club kit reader** ([`game_kits.py`](src/kitshot/datasource/game_kits.py)): Reads FM27's Zstandard-compressed `client_db.dat`, joins the 100,432-row club table with 27-byte kit records by row position, converts RGB555 colours, and translates 30 of 57 shirt templates into prompt vocabulary (stripes, hoops, sash, cross, halves, contrasting sleeves). Any out-of-place byte, duplicate UID or trailing mismatch disables the DB source cleanly and falls back down the priority chain (**My Club custom kits → hand-tuned config table → FM27 DB → image-probe catalog → neutral fallback**). In FM 27.2.1 this resolves **64,990 clubs** (`64,953` in 27.0.0); across a deduplicated 2-season Big-4 league sample, kit coverage rose from **58 to 89 of 89** (patterned shirts **2 → 46**). Nothing from the game ships with Kitshot.
- **Competition rules & media/support parsers** ([`league_rules.py`](src/kitshot/datasource/league_rules.py), [`people.py`](src/kitshot/datasource/people.py)): Parses FM27's reversed 4-byte ASCII tagged competition-rule format (depth capped at 32, 16 KiB backward scan; 0.26–0.69 s on 120–462 MB `game_db`, **88/88** nested verification agreement across 4 saves, ambiguous links left unresolved rather than guessed) plus journalists, press officers, player liaison officers and supporter spokespersons via role cross-references and strict UID validation.
- **Verified FM 27.2.1 upgrade replay** ([`sync.py`](src/kitshot/pipeline/sync.py), [`sync_ingest.py`](src/kitshot/pipeline/sync_ingest.py)): After an FM27 patch broke rival-manager and league reads, re-syncing an existing pre-fix database was regression-checked against a clean fresh import of the same save via bidirectional SQL `EXCEPT` across **197,268 people, 49,248 club records and 739 queued jobs** — **0 differences** on compared fields (recovering 23 rival managers without misclassifying them as newgens).

### 3. Process isolation, IPC and fault recovery

- **Bounded RGB pixel slots** ([`pixel_slots.py`](src/kitshot/runtime/pixel_slots.py)): Control traffic stays on JSON-line pipes while raw RGB frames transfer through companion-owned files (2 candidate + 1 master slot, UUID-prefixed per generation so an orphaned GPU child can never clobber a new lease, with lease backpressure and read-only `mmap` on the CPU side). The GPU writes via `posix_fallocate` + `write()` (after `fstat` verifies a private regular file with `st_nlink == 1`) rather than dirtying an `mmap`, turning disk-full conditions into catchable `ENOSPC` instead of `SIGBUS`.
- **Overlapped CPU cutout & memory reclamation**: Offloading BiRefNet matting and publishing to the CPU companion hides ~12.5 s/person of CPU cutout time behind the next GPU render (**36.0 s serial → 19.8 s interval**, ~1.5× throughput on Windows Animagine). After 300 s idle, a warmed CPU companion retires cleanly: across 3 real-time Windows cycles, private commit dropped from **3,210–3,401 MiB → 30–31 MiB** (next mask cold-start including reload: **16.55–18.48 s**).
- **Fault backoff & clean cancellation** ([`supervision.py`](src/kitshot/runtime/supervision.py), [`sync_process.py`](src/kitshot/runtime/sync_process.py)): Sticky CUDA faults trigger worker replacement with **5 s → 30 s → 120 s** backoff, halting after 3 faults within 30 minutes and routing any job that hits 2 faults to Review. Aborting a sync child mid-read or mid-transaction terminated in **0.15–0.20 s** with intact SQLite row hashes.

### 4. Rust and PyO3 acceleration with pixel parity

The optional Rust crate ([`native/`](native/)) owns zero business logic — Python computes boxes, sizes and thresholds, and Rust runs pixel loops with the GIL released; every call has an identical-API Python fallback.

- **Pillow-13 bit-exact resampler** ([`native/src/resample.rs`](native/src/resample.rs)): Ports Pillow 13.0.0's `Resample.c` (f64 weights, 22-bit fractional fixed-point coefficients, half-away-from-zero rounding, intermediate 8-bit clipping, exact horizontal/vertical pass ordering) onto a dedicated 8-thread Rayon pool (faster than the 20-thread global pool on an i5-13600KF). Verified **byte-identical** to Pillow on 150 random sizes + 149 masters for figure-scan bicubic, cutting end-to-end scan time from **8.4–8.7 ms → 2.8–2.9 ms**.
- **Parallel PNG pack encoder** ([`native/src/portrait.rs`](native/src/portrait.rs)): Decodes, crops, Lanczos-3 resizes (`fast_image_resize`), and optimizes 8-bit PNGs (`oxipng`) across cores. Republishing 58 copied masters fell from **57.0 → 6.4 s** (**8.9×**, output `43 → 41 MB`) with identical `config.xml` mappings. RGB Lanczos parity is enforced in CI (`KITSHOT_REQUIRE_NATIVE=1` in [`.github/workflows/wheels.yml`](.github/workflows/wheels.yml)) at ≤0.1% pixels differing by ≥2 channel levels ([`test_native.py`](tests/parity/test_native.py)).

### 5. SQLite and WebView2 performance

- **Partial indexes over broad indexes** ([`db.py`](src/kitshot/persistence/db.py), [`player_queries.py`](src/kitshot/persistence/player_queries.py)): Benchmarking on a 181,315-person career showed broad `career_id`-led indexes slowed sync writes by **30–70%**. Instead, `/players` selects the 100 page IDs before joining details (first-page median **136 → 52 ms**; Review filter **155 → 23 ms**), and narrow partial indexes (`players_present_staff`, `images_visible_current`) cut live snapshot queries on a 120k-person / 20k-image Windows DB from **25.775 → 0.373 ms** and logical reads from **29.238 → 0.188 MiB** (~2–4% write VM overhead).
- **Revision-aware dashboard cache** ([`dashboard.py`](src/kitshot/web/queries/dashboard.py)): Tracking transactional career and photo revisions eliminated 14 redundant full-roster aggregations during worker progress on a 230,516-person synthetic Windows career — Dashboard TTFB **93.5 → 7.7 ms**, FCP **112 → 24 ms**, `/status` **89.27 → 4.74 ms**.
- **Hidden-window SSE suspension** ([`app_window.py`](src/kitshot/desktop/app_window.py), [`app-live.js`](src/kitshot/web/static/app-live.js)): WebView2 reports `document.visibilityState === "visible"` even when hidden to the Windows tray. Bridging native hide/show signals to the EventSource stream dropped hidden-window live snapshots from **60 → 0/min** and cutout status polls from **20 → 0/min** while keeping tray notifications and separate browser tabs live.
- **Lock-free thumbnail cache & short publish transactions** ([`thumb_cache.py`](src/kitshot/web/thumb_cache.py), [`publish.py`](src/kitshot/pipeline/publish.py)): Derived WebP/PNG thumbnails live in two 64 MiB content-addressed generations — hits take **no lock and zero SQLite writes**, bytes are reserved before writing, and Windows open-handle deletes retry cleanly. Staging PNG writes outside SQLite's write transaction reduced concurrent writer max wait during a 40-master publish from **4.94 → 0.01 s** (**484** concurrent writes vs **1**).

## Benchmark methodology and rejected optimizations

Shared Windows GPU load caused up to 40% timing drift across sequential runs, so performance comparisons alternate baseline and candidate runs (`A → B → B → A`) using medians and verify output equivalence (PSNR/SSIM, SHA-256 snapshot/DB hashes, or SQL row parity) before counting any speedup.

> **An optimization we didn't ship ([`sync_benchmark.py`](scripts/spikes/sync_benchmark.py)):**
> Across 3 save copies × 5 alternating pairs (**90 measured child processes**) with full normalized Snapshot/DB/XML equivalence verification, raising Python's Gen-0 GC threshold inside the sync child cut long-career GC collections from **23,764 → 5,925**. Reader time improved by only **3.64%** on first import and **2.44%** on repeat (and slowed a smaller save's first sync by 6.98%), falling short of the **5%** adoption bar. Kitshot kept Python's default GC policy. Similarly, tearing down Review comparison image `src` attributes on modal close (`DEBT-026`) flipped renderer memory direction with run order across paired WebView2 trials and was rejected.

## Portrait continuity and selection

Instead of brute-forcing 20,000+ players or asking for static CA/PA cutoffs that break after promotion, Kitshot runs a four-stage loop:

1. **Snapshot & read** — Copies the newest save (local, Steam Cloud or Epic Cloud) and reads league rules, clubs, players, staff, and media.
2. **Relative league shares** — Ranks each league's candidates into CA/PA histograms and picks the top N% of your league, the divisions above/below, and continental competitions, automatically following promotion and relegation.
3. **Character sheet + gentle face reference** — Seeds hair, eyes, skin, build, facial hair and personality-weighted expression from `(career, unique_id, version)` (incorporating FM27's in-game hair and skin colours where supported). On age-band or transfer redraws for RealVisXL and Animagine XL, a face crop of the current portrait conditions **IP-Adapter plus-face** at strength **0.1** (tested 0.1–0.8; ≥0.4 degraded kit accuracy by 5–10 points). Z-Image-Turbo carries the character sheet forward without face-reference conditioning.
4. **QC gate & publish** — Every generated portrait must pass EVA02 content/subject/head-framing checks before publishing as studio, transparent cutout (optional BiRefNet), or card output. Existing FM27 and external facepack photos are protected by default; custom uploaded portraits stay locked through redraws.

| Age 22 | Age 27 | Age 31 |
|---|---|---|
| <img src="docs/images/age-22.jpg" width="165" alt="Test character at age 22"> | <img src="docs/images/age-27.jpg" width="165" alt="The same character at age 27"> | <img src="docs/images/age-31.jpg" width="165" alt="The same character at age 31"> |

<sub>One made-up player drawn at three ages from the same character sheet with her initial portrait as the IP-Adapter reference. Players can use Z-Image-Turbo, RealVisXL or Animagine XL. Staff and Journalists inherit the player model by default and can each select a different model. The UI supports English and Korean.</sub>

<details>
<summary>Default selection tiers (Detailed / Standard / Light)</summary>

| Tier | Who qualifies by default | Tries | Detail pass | Published height |
|---|---|---:|:---:|---:|
| **Detailed (A)** | Your first team & first-team staff, regular club journalists, top 2.5% of your league (CA or PA), CA 165+ or PA 180+ | best of 3 | yes | 1024 px |
| **Standard (B)** | Youth & loaned-out players, youth-only coaches, academy alumni, top 12% of your league, top 15% of the league above, top 30% of your continental cup, CA 145+ / PA 160+, local journalists & club support contacts | 1 | no | 768 px |
| **Light (C)** | Top 60% of your league by CA, top 25% of the league above, same-league rival managers without a photo | 1 | no | 512 px |

Real players without an existing photo can optionally qualify (`no_photo.enabled`, off by default). Every tier renders at full model resolution so quality does not degrade on smaller outputs.

</details>

## Reliability, privacy and data integrity

- **Save & FM27 write boundaries** ([`pack_files.py`](src/kitshot/pipeline/pack_files.py)): Kitshot never modifies FM27's `games/` folder — saves are only copied to `data/snapshots/`. All pack writes are confined to `<FM27 user dir>/graphics/kitshot/` with symlink/junction checks and atomic `os.replace`.
- **Local privacy** — Inference runs on your PC. Saves, player records and portraits stay local. Setup, confirmed model downloads and optional update checks use the network.
- **Bug reports** — Open **Report a bug** from Log or the bottom of the sidebar. Review the text before sending. Only **Send report** shares your description, optional contact and diagnostics via Cloudflare with the developer’s private GitHub repository. Home folders are masked, but recent logs can include other paths, player and career names and save filenames. You can also copy the report to share it manually.
- **Loopback security** ([`security.py`](src/kitshot/web/security.py)): Enforces loopback `Host` (DNS-rebinding guard), strict `Origin` scheme/host/port matching, `Sec-Fetch-Site` cross-site rejection, per-instance CSRF tokens (`secrets.compare_digest`), `X-Frame-Options` and `no-store` HTML — verified dynamically across every mutating route.
- **Retention & crash-recoverable updates** ([`retention.py`](src/kitshot/core/retention.py), [`install_transaction.py`](src/kitshot/setup/install_transaction.py)): Superseded unprotected masters archive to verified WebP or clean up after a 30-day grace window via a resumable SQLite cleanup queue. In-place app updates hold an installation lock, back up replaced files, stage a standalone recovery bundle in `data/update-recovery/`, replace files atomically, and write `pyproject.toml` last so interrupted updates roll back idempotently.

## Installation and troubleshooting

Download `Kitshot-setup-<version>.exe` from the [latest Windows release](https://github.com/junepaykim/kitshot/releases/latest) (SHA-256 checksum published alongside; installer is unsigned).

- **Disk space** — Allow ~3 GB for Python + CUDA PyTorch on NVIDIA, plus ~9.4 GB for compact Animagine XL, ~9.3 GB for compact Z-Image-Turbo, or ~11.6 GB for RealVisXL, including required model dependencies. Allow additional space for saves, portraits and caches. For multiple models, the download preview counts shared files once. Original upstream (legacy) download totals were ~11.6 GB for Animagine XL and ~34.1 GB for Z-Image-Turbo (~51.4 GB for all three original model sets with shared files counted once). Existing caches may therefore occupy more space. Optional Cutout background removal adds ~89 MB.
- **Updates:** Daily update check (configurable under **Settings → Advanced → System**); **Update now** preserves portraits, database and settings. Eligible existing RealVisXL users receive a one-time optional invitation to switch their player model to Z-Image-Turbo. Dismissal is remembered across restarts and careers. Confirming the switch requires permission for the missing files shown in the download preview, and the previous model remains active until the required files are ready. The switch applies to future drawings for players and roles inheriting their model. Existing portraits and explicit Staff and Journalist model choices are preserved.
- **Uninstall:** Remove **Kitshot** from **Windows Settings → Apps**. The uninstaller removes the app and `.venv`, then offers a single checklist (with sizes) for `data/`, FM27's `graphics/kitshot/`, Kitshot's Hugging Face model repos, and `uv`'s cache.

### Standard database upgrade and recovery

Before updating, Quit Kitshot from its tray, including every other installation sharing
its data folder. Wait for workers and syncs to exit. Record the installed application
version and retain its original installer or source and runtime. Copy your local
configuration, portraits and other user files to another folder outside FM27. The database lives in the
configured `data_dir` (see `config/local.toml`), as `facegen.db`. This can be an external
folder even when the application itself is installed on another drive.

An upgrade of an existing supported schema creates a standalone, verified SQLite
backup beside that database, in `facegen.db.before-v<schema>-<unique>/facegen.db`, before
changing its schema. If the database is a symbolic link, the backup uses the actual
target filename and folder. It includes committed WAL transactions. Allow free space for the
backup **and** the migration. If the backup fails, correct the problem and retry.
An interrupted copy may leave a file ending in `.incomplete`. Use only the final
database file inside a verified backup directory.
Each successful numbered migration commits independently, so a retry may create a
second backup at an intermediate version. Keep the earliest backup and the app that
originally used it. Application rollback folders under the installation's `data/update/`
contain replaced application files and can be pruned by later updates. Store the matching
application and database backup together separately from that folder.

#### One-time bridge for Standard schemas 18-39

The minimum supported Standard schema is 40, covering v0.6.2 and all current 1.x
releases. Schemas 40–42 migrate directly to 43. Schema 43 opens directly, and fresh
databases start at 43. The following offline bridge is required for schemas 18–39
even if an older updater installed the latest app directly. For schemas 1–17, retain
the database and its matching application. Use this procedure only for Standard
databases. Personal installations have their own recovery requirements.

1. Close all Kitshot installations using the source data folder. In PowerShell, from the
   **current** installed Kitshot folder, run the following using its existing Python
   environment. If you normally specify a custom defaults file, put `--config C:\path\to\default.toml`
   before `recovery-backup`. This command reads the configured path, takes a verified
   SQLite snapshot including committed WAL pages, and prints its full path without
   migrating the database. It works independently of the normal startup schema floor.

   ```powershell
   .\.venv\Scripts\python.exe -m kitshot.cli recovery-backup --standard
   ```

2. Obtain the local **Standard v1.3.0** source archive pinned to commit
   [`a7f0a1db9a62c788ed4793102575ce837dddb673`](https://github.com/junepaykim/kitshot/tree/a7f0a1db9a62c788ed4793102575ce837dddb673).
   Retain an archive of that exact commit from the official repository (the
   [commit source ZIP](https://github.com/junepaykim/kitshot/archive/a7f0a1db9a62c788ed4793102575ce837dddb673.zip)
   is available independently of the latest-release updater). Extract it into a new
   folder outside your app, data folder and FM27. If using a local Git checkout, verify
   `git rev-parse HEAD` equals the pinned commit before proceeding. Use an independent
   local Python 3.12 or newer interpreter. No GPU packages, models or network access
   are needed for this conversion.

3. Edit the example paths below to point to the printed backup, the extracted pinned
   source, a separate Python executable, and a new disposable work folder. The
   migration module is checked against its pinned SHA-256 before it is imported. The
   `-I -S` flags isolate Python from the current app and site packages. Only the pinned
   source runs on the new copy. The program checks the source schema, integrity and
   foreign keys before migration, then verifies schema 43 and the resulting database.
   Stop if any command fails. Keep the verified source backup untouched.

   ```powershell
   $ErrorActionPreference = 'Stop'
   $backup = 'D:\KitshotData\facegen.db.before-v39-example\facegen.db'
   $pinned = 'D:\Recovery\kitshot-a7f0a1db9a62c788ed4793102575ce837dddb673'
   $python = 'D:\Recovery\Python312\python.exe'
   $work = 'D:\Recovery\bridge-work'
   New-Item -ItemType Directory -Path $work | Out-Null
   $copy = Join-Path $work 'facegen.db'
   $item = Get-Item -LiteralPath $backup
   if (-not $item.Directory.Name.StartsWith("$($item.Name).before-v")) {
       throw 'Select the verified backup printed in step 1'
   }
   Copy-Item -LiteralPath $backup -Destination $copy
   $convert = @'
   import hashlib, sqlite3, sys
   from pathlib import Path
   from contextlib import closing
   source = Path(sys.argv[1]).resolve() / "src"
   migration_file = source / "kitshot/persistence/db.py"
   digest = hashlib.sha256(migration_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
   assert digest == "c4881d554c6313c6ccbcc65160be2393ae6989fb470975b1a8641b1f990ebb5c"
   sys.path.insert(0, str(source))
   from kitshot.persistence import db
   assert Path(db.__file__).resolve().is_relative_to(source)
   assert db.LATEST_VERSION == 43
   copy = Path(sys.argv[2]).resolve()
   with closing(sqlite3.connect(copy.as_uri() + "?mode=rw", uri=True)) as conn:
       conn.execute("PRAGMA foreign_keys=ON")
       assert 18 <= db.schema_version(conn) <= 39
       assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
       assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
       assert db.migrate(conn) == 43
       assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
       assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
   print("Verified converted Standard schema 43:", copy)
   '@
   $script = Join-Path $work 'convert.py'
   Set-Content -LiteralPath $script -Value $convert -Encoding UTF8
   & $python -I -S $script $pinned $copy
   if ($LASTEXITCODE -ne 0) { throw 'Conversion failed; retain the original backup' }
   ```

4. With every app still closed, create a separate recovery data folder and copy the
   original user files (portraits, snapshots and settings) there. Use the verified
   converted `facegen.db` as its database. Exclude the original database and its
   `-wal`, `-shm`, `-journal` siblings, migration locks and old backup folders from
   that copy. Point a separate current Standard installation's local configuration
   at this recovery folder. Run `.\.venv\Scripts\python.exe -m kitshot.cli status`
   in that installation to check careers
   and queue history before starting the dashboard. This conversion only upgrades
   SQLite; it has no publication step.
   Retain the unmodified source data folder and its matching application.

#### Restoring a matched application and database

For interrupted upgrades or rollback, close all apps sharing the data folder. Keep the
failed database and any WAL/SHM/journal files together in their existing folder for
recovery. Use a **new** data folder with copies of the original user files and the
verified backup `facegen.db` at the matching schema. Do not mix a backup with WAL or
journal files from another database. Use a separate installation of the application
version that originally used that backup, with `config/local.toml` pointing to the
new folder. Use a read-only SQLite connection to the restored database and run
`PRAGMA user_version` (match the version recorded in the backup directory),
`PRAGMA integrity_check` (one `ok` row), and `PRAGMA foreign_key_check` (zero rows).
The following Python script can be saved as `verify.py` in your recovery work folder
and run with the independent Python from step 3, passing the restored database path.

```python
import sqlite3, sys
from pathlib import Path
from contextlib import closing

with closing(sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
    print("Schema", conn.execute("PRAGMA user_version").fetchone()[0])
    assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
```

```powershell
& $python -I -S 'D:\Recovery\verify.py' 'D:\Recovery\restored-data\facegen.db'
```

Check careers and portrait histories with the matching app before normal use. No
recovery command deletes or resets existing databases, automatically downgrades an
app, or publishes portraits. Never edit SQLite headers to change schema versions.

<details>
<summary>Experimental: AMD Radeon on Windows (unverified on Radeon hardware)</summary>

**Experimental — unverified on Radeon hardware.** Requires a current AMD Adrenalin driver matching [AMD's Windows ROCm compatibility list](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html).

| Radeon RX series | Target |
|---|---|
| 9070 / 9060 | `gfx1201` / `gfx1200` |
| 7900 / 7800 & 7700 / 7600 | `gfx1100` / `gfx1101` / `gfx1102` |

On first run, `Start.bat` offers the experimental AMD setup (~1.7 GB) when a listed Radeon is detected with no NVIDIA GPU. To switch manually, quit Kitshot from the tray and run `Start.bat --amd` or `Start.bat --nvidia` in the install folder. Try RealVisXL first, and include your GPU, Adrenalin driver, ROCm/torch versions from the Hardware page and Copy report when reporting results.

</details>

## Pre-quantized model components and licenses

The compact variants are component packages for Kitshot's compatible loader and require the original dependencies, including the upstream tokenizer, scheduler and VAE. The model licenses and use terms apply separately from Kitshot's MIT license.

- [junpyungk/Animagine-XL-4.0-INT8](https://huggingface.co/junpyungk/Animagine-XL-4.0-INT8) — Derived from cagliostrolab's Animagine XL 4.0 under CreativeML Open RAIL++-M. junpyungk converted 700 UNet transformer-block Linear weights from FP16 to per-output-channel INT8 for storage, kept the other UNet weights in FP16 and did no retraining. The original text encoders and IP-Adapter dependencies are also required. Review the license, including Attachment A use restrictions. Downstream users must be notified of these restrictions, and enforceable distribution and use terms must include them.
- [junpyungk/Z-Image-Turbo-NF4-INT8](https://huggingface.co/junpyungk/Z-Image-Turbo-NF4-INT8) — Derived from Tongyi-MAI's Z-Image-Turbo under Apache-2.0, with NF4 transformer weights and per-output-channel INT8 Qwen3 text encoder weights. Review the license and applicable attribution and notice requirements.

## Development and verification

See [`AGENTS.md`](AGENTS.md) for local setup (`uv sync --locked --no-group gpu --no-group native` for a light environment without multi-GB GPU downloads).

- **Enforced architecture boundaries:** `src/kitshot/core/` may import only Python's standard library and `kitshot.core` — verified by AST traversal (including lazy and type-only imports) and isolated subprocess import checks ([`test_di.py`](tests/integration/contracts/test_di.py)).
- **Deterministic regression matrix:** [`test_determinism_golden.py`](tests/integration/contracts/test_determinism_golden.py) checks **144** `(model × gender × role × framing × appearance)` cases across independent Python processes with different `PYTHONHASHSEED` and locale settings against SHA-256 golden digests.
- **Test suite & CI:** **3,374** Python `test_*` functions across 240 modules (unit, integration, parity, architecture contracts), **18** Rust `#[test]`s, **15** Node.js frontend scripts, and C# fixture tests. GitHub Actions runs [CI](.github/workflows/ci.yml) (Ruff and offline pytest on Linux and Windows, plus required `ty` checks for the entire `core/` tree and `runtime/contracts.py` on Ubuntu), [native wheels](.github/workflows/wheels.yml) (`cargo test`, `clippy`, `rustfmt`, `abi3` wheels + mandatory native parity), and [Windows releases](.github/workflows/release.yml) (Inno Setup + `SHA256SUMS`).

```bash
# Default offline verification suite (matches CI)
env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync pytest -ra
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync ty check src/kitshot/core src/kitshot/runtime/contracts.py
cargo test --locked --manifest-path native/Cargo.toml
cargo clippy --locked --manifest-path native/Cargo.toml --all-targets -- -D warnings
```

| Path | Contents |
|---|---|
| [`src/kitshot/`](src/kitshot/) | Pure `core/`, `datasource/`, `persistence/`, `pipeline/`, `render/`, `runtime/`, `desktop/`, `web/`, `setup/` |
| [`native/`](native/) | Optional Rust/PyO3 extension (`fast_image_resize`, `oxipng`, `rayon`, Pillow-13 resampler) |
| [`scripts/spikes/`](scripts/spikes/) | Paired benchmark harnesses and experiments ([`sync_benchmark.py`](scripts/spikes/sync_benchmark.py), [`sqlite_indexes.py`](scripts/spikes/sqlite_indexes.py)) |
| [`tests/`](tests/) | Unit, integration, parity, architecture contract and opt-in GPU/save/Windows suites |
| [`installer/`](installer/) | Windows Inno Setup script, payload staging and experimental C# plugin source |

<details>
<summary>Opt-in GPU, real-save and Windows tests</summary>

With cached models on a CUDA GPU, opt-in tests verify rendering, reference faces, prompt-encoding equivalence and the `< 8 GiB` VRAM budget (run one file at a time):

```bash
KITSHOT_TEST_GPU=1 uv run --no-sync pytest tests/opt_in/test_gpu_square.py
```

</details>

<details>
<summary>Optional FM27 manager portrait plugin</summary>

Kitshot bundles version 1.2.0 for offline installation from Settings on Windows x64 Steam FM27. You supply BepInEx 6 IL2CPP and choose whether to install the plugin. Any loader that Kitshot detects as ready is eligible, including bleeding-edge and stable builds. Automatic plugin updates require separate opt-in.

The plugin checks the local FM27 build, loader, interop and portrait binding before applying a local picture. If a compatibility check fails, the plugin falls back to vanilla FM27 portraits and quarantines that exact game, loader and plugin combination until it changes or you request a recheck. Automatic rollback also requires a compatible backup. Version 1.1.x requires its original pinned BepInEx build. The [build and QA notes](installer/plugin/manager-portrait/README.md) describe the tested environments and remaining in-game checks.

</details>

## Known limitations

- **Hardware & storefront coverage:** Measured on one RTX 4080 PC (native Windows + WSL2) with Steam FM27. Physical 6–10 GB NVIDIA cards, AMD Radeon hardware, Epic/Game Pass editions and fresh third-party installs are unverified. Pre-Turing NVIDIA GPUs are unsupported.
- **Save format dependency:** Game patches can change FM27's binary layout. Kitshot pins [`fmsave==0.26.1`](https://pypi.org/project/fmsave/0.26.1/), reports unreadable builds without touching existing portraits, and leaves unsupported records unguessed.
- **Portrait & kit fidelity:** 27 of FM27's 57 shirt templates fall back to colours without a layout pattern; shorts and in-save kit edits are not read; non-hair/skin 3D facial geometry is not read from the save.
- **Validation gaps:** League ladders were checked on English, Spanish, Italian and German pyramids; continental cup rules are verified on synthetic fixtures only. Automatic save watching, age/transfer redraws and Windows file-lock retention edge cases await final in-game acceptance.
- **Installer signing:** Windows releases ship with `SHA256SUMS` for integrity verification, not an Authenticode code-signing certificate.

---

Released under the [MIT License](LICENSE).

<sub>Not affiliated with Sports Interactive or SEGA. Model weights are not included; each model carries its own licence.</sub>
