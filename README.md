<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg">
  <img alt="Muhammed Emin Çelik — LLM Systems & GPU Runtime Engineer" src="./assets/header-dark.svg" width="100%">
</picture>

<br/>

<p>
  <a href="./README.md"><img src="https://img.shields.io/badge/LANG-EN-0369A1?style=flat-square&labelColor=0B1220" alt="English"></a>
  <a href="./README_TR.md"><img src="https://img.shields.io/badge/D%C4%B0L-TR-334155?style=flat-square&labelColor=0B1220" alt="Türkçe"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/zwaan-labs/zwaan-inference"><img src="https://img.shields.io/badge/FLAGSHIP-Zwaan_Inference-047857?style=flat-square&labelColor=0B1220" alt="Zwaan Inference"></a>
  <a href="https://github.com/Zwannfrederick/DryOS"><img src="https://img.shields.io/badge/OS-DryOS-334155?style=flat-square&labelColor=0B1220" alt="DryOS"></a>
  <a href="https://github.com/zwaan-labs/zwaan-inference/releases"><img src="https://img.shields.io/badge/PYPI-zwaan--inference-0369A1?style=flat-square&labelColor=0B1220" alt="Zwaan Inference Releases"></a>
</p>

<sub><i>Building measurable, hardware-aware AI and systems software — from kernel constraints to real-world interaction.</i></sub>

</div>

---

## `$ whoami`

Computer Engineering student focused on LLM runtime engineering, GPU memory and kernel optimization, local inference, and low-level systems software in **Rust**, **C++/CUDA**, **Triton**, **Python**, and **Go**.

Most of my work sits between a model demo and software that holds up under tight hardware budgets (including 4 GB VRAM targets), real concurrency, and reproducible benchmarks.

---

## Open-Source Contributions

### Merged Upstream (8)

| Repo | PR | Summary |
| :--- | :--- | :--- |
| **`unslothai/unsloth`** | [`#22465`](https://github.com/unslothai/unsloth/pull/22465) | Cache frozen DoRA base row norms across optimizer steps |
| **`unslothai/unsloth`** | [`#22841`](https://github.com/unslothai/unsloth/pull/22841) | Skip redundant inline recall on replayed summaries in Studio |
| **`unslothai/unsloth`** | [`#23844`](https://github.com/unslothai/unsloth/pull/23844) | Ignore zombie launcher children in Strata server test |
| **`unslothai/unsloth`** | [`#23341`](https://github.com/unslothai/unsloth/pull/23341) | Prevent sticky boundary erosion after cloud summary trim |
| **`unslothai/unsloth`** | [`#23712`](https://github.com/unslothai/unsloth/pull/23712) | Handle non-contiguous inputs in SwiGLU and GEGLU kernels |
| **`unslothai/unsloth`** | [`#23710`](https://github.com/unslothai/unsloth/pull/23710) | Guard non-contiguous out buffers in NF4 `fast_gemv` and `dequantize_nf4` |
| **`unslothai/unsloth`** | [`#23711`](https://github.com/unslothai/unsloth/pull/23711) | Invalidate `int4_packed` metadata caches and guard strided tensors |
| **`unslothai/unsloth`** | [`#22840`](https://github.com/unslothai/unsloth/pull/22840) | Detect ROCm in Muon via `_is_rocm_torch` instead of raw `torch.version.hip` |

### Credited & Incorporated Upstream

- **`ollama/ollama`** — **[`#20883`](https://github.com/ollama/ollama/pull/20883)** *(in review)*: `@jmorganca` credited `@Zwannfrederick (#20313)` for skipping CPU-only runners when checking VRAM fit on discrete GPUs.
- **`ggml-org/llama.cpp`** — **[`#33923`](https://github.com/ggml-org/llama.cpp/pull/33923)** *(superseded)*: per-device Vulkan pinned host buffers verified on dual AMD GPUs by `@sigmaSd`; closed after [`#35935`](https://github.com/ggml-org/llama.cpp/pull/35935) (`fcce4079c`) landed the same approach on `master`.

### Active Upstream PRs & Reports (37 PRs · 4 Issues)

| Project | Focus & Verification Notes | Links |
| :--- | :--- | :--- |
| **[`unslothai`](https://github.com/unslothai)** · `unsloth` / `zoo` / `notebooks` | FP8 LoRA in-place epilogue, vectorized NVFP4 I/O, MoE Triton routing, GRPO sync guards, DoRA, Studio `gpu_arbiter`/unload, NF4/int8/`bnb_shim`/`rmsnorm`/8-bit optim (`#27953` HW-verified on RTX 3050 by `@debojyoti-dev`) | [`#22466`](https://github.com/unslothai/unsloth/pull/22466) · [`#22467`](https://github.com/unslothai/unsloth/pull/22467) · [`#22837`](https://github.com/unslothai/unsloth/pull/22837) · [`#23339`](https://github.com/unslothai/unsloth/pull/23339) · [`#23340`](https://github.com/unslothai/unsloth/pull/23340) · [`#27952`](https://github.com/unslothai/unsloth/pull/27952)–[`#27956`](https://github.com/unslothai/unsloth/pull/27956) · [`#3523`](https://github.com/unslothai/unsloth-zoo/pull/3523)–[`#3526`](https://github.com/unslothai/unsloth-zoo/pull/3526) · [`#466`](https://github.com/unslothai/notebooks/pull/466) |
| **[`huggingface/candle`](https://github.com/huggingface/candle)** | Quantized non-contiguous `QMatMul`, cuBLAS padded leading-dimension GEMM, zero-sized CUDA workloads, Metal `QMetalStorage` bug report (linked fix PR [`#4231`](https://github.com/huggingface/candle/pull/4231)) | [`#4227`](https://github.com/huggingface/candle/pull/4227)–[`#4229`](https://github.com/huggingface/candle/pull/4229) · [`#4230`](https://github.com/huggingface/candle/issues/4230) |
| **[`vllm-project/vllm`](https://github.com/vllm-project/vllm)** | Mamba CPU `NULL_BLOCK_ID` no-op enforcement, NVFP4 KV-cache layout (`#72772` 74/74 tests on RTX 5090 by `@OOsemka`), SWA block reclamation, PP hybrid KV compaction | [`#72771`](https://github.com/vllm-project/vllm/pull/72771)–[`#72774`](https://github.com/vllm-project/vllm/pull/72774) · [`#72789`](https://github.com/vllm-project/vllm/pull/72789) |
| **[`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust)** | Capture-safe stream-ordered allocation retirement, primary-context stream pool lifetime, `cuda-oxide` MIR lowering (`memset`, `black_box`, `bool` transmute) | [`#1943`](https://github.com/NVIDIA/cuda-rust/pull/1943) · [`#1945`](https://github.com/NVIDIA/cuda-rust/pull/1945) · [`#1947`](https://github.com/NVIDIA/cuda-rust/pull/1947)–[`#1949`](https://github.com/NVIDIA/cuda-rust/pull/1949) · [`#1944`](https://github.com/NVIDIA/cuda-rust/issues/1944) |
| **[`NVIDIA/open-gpu-kernel-modules`](https://github.com/NVIDIA/open-gpu-kernel-modules)** | RM GPU lock leak fix in ISR BH + nonfatal AER permanent-failure fencing (`#1558`, verified on RTX 5070 Ti Laptop GPU by `@orium`) | [`#1647`](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1647) |
| **[`triton-lang/triton`](https://github.com/triton-lang/triton)** | Membar barrier deferral closer to consumers; backend epilogue `scf.if` scheduling | [`#13180`](https://github.com/triton-lang/triton/pull/13180) · [`#13181`](https://github.com/triton-lang/triton/pull/13181) |
| **[`ollama/ollama`](https://github.com/ollama/ollama)** | Scheduler lock contention, plain-text embedding batching, VRAM recovery, lightweight memory refresh (`#20313` credited in [`#20883`](https://github.com/ollama/ollama/pull/20883)) | [`#20312`](https://github.com/ollama/ollama/pull/20312)–[`#20317`](https://github.com/ollama/ollama/pull/20317) |
| **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** | Vulkan async transfer queue race report | [`#34002`](https://github.com/ggml-org/llama.cpp/issues/34002) |

---

## Featured Project — [Zwaan Inference](https://github.com/zwaan-labs/zwaan-inference) *(formerly ARGUS)*

Hardware-adaptive LLM inference engine built with **Rust, C++, and CUDA** — runs native GGUF inference directly over unmodified `libggml` with **zero `libllama` dependency** (`46` `zwaan_*` C99 ABI symbols). Pairs a Rust CLI / OpenAI-compatible daemon (`zwaan`, `zwaand`), a C++17 runtime (contiguous and opt-in paged KV cache, BPE tokenizer, seeded sampling, batched multi-sequence execution), and a zero-dependency Python SDK. *Apache-2.0 core · zero telemetry.*

<p align="center">
  <a href="https://github.com/zwaan-labs/zwaan-inference">
    <img src="https://raw.githubusercontent.com/zwaan-labs/zwaan-inference/main/assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput and Peak VRAM chart" width="840">
  </a>
</p>

| Hardware | Model & Quant | Zwaan Native Decode | Upstream `llama.cpp 1579b02` | Peak VRAM (`1579b02` → Zwaan) |
| :--- | :--- | ---: | ---: | ---: |
| Tesla T4 `16 GB` (SM 7.5) | `Gemma-4-26B` `Q4_0` (warm, `n=3`) | **`20.86 tok/s`** | `12.80` (`oo=0`) / `14.27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5) | `Qwen4-35B-A3B` `UD-Q4_K_XL` (warm, `n=3`) | **`20.15 tok/s`** | `14.33` (`oo=0`) / `15.76` (`oo=1`) | — |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` (warm, `n=5`) | **`331.8 tok/s`** (`+11.5%`) | `297.5 tok/s` | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` (warm, `n=5`) | **`291.9 tok/s`** (`+9.5%`) | `266.4 tok/s` | `718` → **`450 MiB`** |

<sub><i>Matched medians (<code>gen=64</code>). First-call warm prefill on <code>Qwen2.5-0.5B</code> trails <code>1579b02</code> by <code>3.7%–11.9%</code>; the <code>~268 MiB</code> VRAM drop scales with <code>n_vocab</code> (<code>n_outputs=1</code> logits vs. <code>n_ubatch=512</code>). Full caveats and cold runs live in <a href="https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/benchmarks/README.md">docs/benchmarks</a>.</i></sub>

---

## Other Selected Projects

| Project | Domain | Summary |
| :--- | :--- | :--- |
| **[DryOS](https://github.com/Zwannfrederick/DryOS)** | `no_std` Rust · OS | Capability-based `x86_64` microkernel desktop OS with Ring-3 isolated Linux v6.18 driver islands, a DRY Glass vector compositor, and a bootable UEFI Live USB image. |
| **[OncoTwin](https://github.com/Zwannfrederick/oncotwin)** | ML · Research | Empirical evaluation of budget-constrained *ex vivo* drug panel selection and patient-level conformal shortlists in primary AML (Beat AML 2.0 & FIMM/Malani; research use only). |
| **[RoboTeach](https://github.com/Mahmut-OZTURK/roboteach)** | LLM · Robotics | Graduation project linking LLM reasoning with policy-based robot control in PyBullet across separated simulation, planner, perception, skills, and evaluation modules. |
| **Applied AI & Products** | Production | Multi-tenant restaurant order assistant (Özsüt, Taşocak, Simit Sarayı), technical mentorship on a GPU-backed real-time speech/lip-sync avatar, children's reading-analysis pipeline, press-covered accessibility assistant for visually impaired students, and a UAV YOLO vision pipeline. |

---

## Systems Focus & Workflow

- **LLM runtime & GPU optimization:** KV-cache behavior, quantization (GGUF, FP8, NVFP4), paging, memory pressure, CUDA/Triton/Vulkan kernel correctness, and controlled A/B/A benchmarking.
- **OS & systems programming:** Rust (`std` and `no_std`), C/C++, lock lifetimes, driver/runtime boundaries, and explicit failure-mode testing.
- **RAG, agents & applied AI:** grounded retrieval, tool-using workflows, evaluation harnesses, and real-time speech/vision/robotics integration.

I use coding agents heavily for implementation, refactoring, test generation, and exploration, while keeping architecture, invariants, measurement discipline, and upstream review standards human-directed. Every patch is verified locally on real hardware with regression tests, sanitizers where applicable, and honest disclosure of untested targets.

---

## Core Stack

| Area | Tools |
| :--- | :--- |
| **Systems & GPU** | `Rust (std / no_std)` · `C` · `C++` · `CUDA` · `Triton` · `Vulkan` |
| **AI & Inference** | `Python` · `PyTorch` · `vLLM` · `llama.cpp` · `Candle` · `Unsloth` · `Transformers` |
| **Backend & Agents** | `Go` · `LangGraph` · `FastAPI` · `PostgreSQL` · `Redis` · `SQL` |
| **Vision & Robotics** | `OpenCV` · `YOLO` · `PyBullet` |
| **Product & Infra** | `TypeScript / JavaScript` · `React` · `Flutter` · `Docker` · `Linux` |

<div align="center">

<br/>

<p>
  <img src="https://img.shields.io/badge/English-Advanced-0369A1?style=flat-square&labelColor=0B1220" alt="English — Advanced">
  <img src="https://img.shields.io/badge/T%C3%BCrk%C3%A7e-Native-047857?style=flat-square&labelColor=0B1220" alt="Turkish — Native">
  <img src="https://img.shields.io/badge/Espa%C3%B1ol-Familiar-334155?style=flat-square&labelColor=0B1220" alt="Spanish — Familiar">
  <img src="https://img.shields.io/badge/Fran%C3%A7ais-Familiar-334155?style=flat-square&labelColor=0B1220" alt="French — Familiar">
  <img src="https://img.shields.io/badge/Deutsch-Familiar-334155?style=flat-square&labelColor=0B1220" alt="German — Familiar">
</p>

<sub>Curious by default. Comfortable picking up a new language or stack when the system problem calls for it.</sub>

</div>
