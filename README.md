<div align="center">

# Muhammed Emin Çelik

### LLM Systems & GPU Runtime Engineer

**LLM Runtime · CUDA / Triton · Rust & C++ Systems · Inference & Fine-Tuning · Agents & Robotics**

<p>
  <a href="./README.md"><img src="https://img.shields.io/badge/EN-English-1f6feb?style=for-the-badge" alt="English"></a>
  <a href="./README_TR.md"><img src="https://img.shields.io/badge/TR-T%C3%BCrk%C3%A7e-e30a17?style=for-the-badge" alt="Türkçe"></a>
</p>

<i>Building measurable, hardware-aware AI and systems software from kernel constraints to real-world interaction.</i>

</div>

---

## `$ whoami`

Computer Engineering student focused on LLM runtime engineering, GPU memory and kernel optimization, local inference, and low-level systems software in Rust, C++/CUDA, Triton, Python, and Go.

Most of my work sits in the engineering layer between a model demo and software that holds up under tight hardware budgets (including 4 GB VRAM targets), real concurrency, and reproducible benchmarks.

## Open-Source Contributions

### Merged (8)
- **[unslothai/unsloth](https://github.com/unslothai/unsloth):**
  - Cached frozen DoRA base row norms across optimizer steps ([#22465](https://github.com/unslothai/unsloth/pull/22465))
  - Skipped redundant inline recall on replayed summaries in Studio ([#22841](https://github.com/unslothai/unsloth/pull/22841))
  - Prevented sticky boundary erosion after cloud summary trim ([#23341](https://github.com/unslothai/unsloth/pull/23341))
  - Ignored zombie launcher children in Strata server test ([#23844](https://github.com/unslothai/unsloth/pull/23844))
  - Guarded non-contiguous out buffers in NF4 `fast_gemv` and `dequantize_nf4` ([#23710](https://github.com/unslothai/unsloth/pull/23710))
  - Invalidated `int4_packed` metadata caches and guarded strided tensors ([#23711](https://github.com/unslothai/unsloth/pull/23711))
  - Handled non-contiguous inputs in SwiGLU and GEGLU kernels ([#23712](https://github.com/unslothai/unsloth/pull/23712))
  - Detected ROCm in Muon via `_is_rocm_torch` instead of raw `torch.version.hip` ([#22840](https://github.com/unslothai/unsloth/pull/22840))

### Active Upstream PRs & Reports (In Review)
| Project | Focus | Links |
|---|---|---|
| **[unslothai/unsloth](https://github.com/unslothai/unsloth)**, **[unsloth-zoo](https://github.com/unslothai/unsloth-zoo)** & **[notebooks](https://github.com/unslothai/notebooks)** | FP8 LoRA in-place epilogue, vectorized NVFP4 I/O, MoE Triton routing, GRPO sync guards, DoRA, Studio `gpu_arbiter`/unload, NF4/int8/`bnb_shim`/`rmsnorm`/8-bit optim fixes | [#22466](https://github.com/unslothai/unsloth/pull/22466) · [#22467](https://github.com/unslothai/unsloth/pull/22467) · [#22837](https://github.com/unslothai/unsloth/pull/22837) · [#23339](https://github.com/unslothai/unsloth/pull/23339) · [#23340](https://github.com/unslothai/unsloth/pull/23340) · [#27952](https://github.com/unslothai/unsloth/pull/27952)–[#27956](https://github.com/unslothai/unsloth/pull/27956) · [#3523](https://github.com/unslothai/unsloth-zoo/pull/3523)–[#3526](https://github.com/unslothai/unsloth-zoo/pull/3526) · [#466](https://github.com/unslothai/notebooks/pull/466) |
| **[huggingface/candle](https://github.com/huggingface/candle)** | Quantized non-contiguous `QMatMul`, cuBLAS padded leading-dimension GEMM, zero-sized CUDA workloads, Metal `QMetalStorage` bug report | [#4227](https://github.com/huggingface/candle/pull/4227) · [#4228](https://github.com/huggingface/candle/pull/4228) · [#4229](https://github.com/huggingface/candle/pull/4229) · [#4230](https://github.com/huggingface/candle/issues/4230) |
| **[vllm-project/vllm](https://github.com/vllm-project/vllm)** | Mamba CPU `NULL_BLOCK_ID` no-op enforcement, NVFP4 KV-cache layout, SWA block reclamation, PP hybrid KV-cache compaction | [#72771](https://github.com/vllm-project/vllm/pull/72771)–[#72774](https://github.com/vllm-project/vllm/pull/72774) · [#72789](https://github.com/vllm-project/vllm/pull/72789) |
| **[NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust)** | Capture-safe stream-ordered allocation retirement, primary-context stream pool lifetime, `cuda-oxide` MIR lowering (`memset`, `black_box`, `bool` transmute) | [#1943](https://github.com/NVIDIA/cuda-rust/pull/1943) · [#1945](https://github.com/NVIDIA/cuda-rust/pull/1945) · [#1947](https://github.com/NVIDIA/cuda-rust/pull/1947)–[#1949](https://github.com/NVIDIA/cuda-rust/pull/1949) · [#1944](https://github.com/NVIDIA/cuda-rust/issues/1944) |
| **[NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)** | Releasing RM GPU lock in ISR bottom half without HW access when GPU is inaccessible | [#1647](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1647) |
| **[triton-lang/triton](https://github.com/triton-lang/triton)** | Membar barrier deferral closer to consumers; backend epilogue `scf.if` scheduling | [#13180](https://github.com/triton-lang/triton/pull/13180) · [#13181](https://github.com/triton-lang/triton/pull/13181) |
| **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** | Vulkan async transfer queue race report (per-device pinned-buffer PR [#33923](https://github.com/ggml-org/llama.cpp/pull/33923) superseded by [#35935](https://github.com/ggml-org/llama.cpp/pull/35935)) | [#34002](https://github.com/ggml-org/llama.cpp/issues/34002) |
| **[ollama/ollama](https://github.com/ollama/ollama)** | Scheduler lock contention, plain-text embedding batching, VRAM recovery & discovery refresh | [#20312](https://github.com/ollama/ollama/pull/20312)–[#20317](https://github.com/ollama/ollama/pull/20317) |

## Selected Projects

- **[Zwaan Inference](https://github.com/zwaan-labs/zwaan-inference) *(formerly ARGUS)* — Hardware-adaptive LLM inference engine:** native Rust, C++, and CUDA runtime with zero `libllama` dependency (`46` `zwaan_*` C99 ABI symbols directly over isolated `libggml`). Owns its GGUF loader, contiguous and opt-in paged KV cache (prefix forking, COW, `Host<->Gpu` migration), BPE tokenizer, seeded sampling, and single-graph batched multi-sequence execution. Reaches `331.8 tok/s` (`+11.5%` decode vs. vanilla `llama.cpp` `1579b02`, `~268 MiB` lower peak VRAM, `1.30–1.55×` faster warm load) on RTX 3050 Ti 4 GB (`Qwen2.5-0.5B-Instruct`, `Q4_0`, `7/7` greedy hash parity). Prebuilt Linux `x86_64` wheels on PyPI (`zwaan-inference` + disjoint `zwaan-inference-cuda` plugin, Apache-2.0).
- **[DryOS](https://github.com/Zwannfrederick/DryOS) — `no_std` Rust x86_64 microkernel OS:** capability-based desktop microkernel with Ring-3 isolated Linux v6.18 driver islands, a DRY Glass vector compositor, and a bootable UEFI Live USB image.
- **[OncoTwin](https://github.com/Zwannfrederick/oncotwin) — Conformal AML drug panel selection:** empirical evaluation of budget-constrained *ex vivo* drug panel selection and patient-level conformal shortlists in primary AML (Beat AML 2.0 & FIMM/Malani; research use only).
- **[RoboTeach](https://github.com/Mahmut-OZTURK/roboteach) — LLM-controlled robotics:** graduation project linking LLM reasoning with policy-based robot control in PyBullet, cleanly separating simulation, planner, perception, skills, and evaluation modules.
- **Applied AI & Product Systems:** multi-tenant restaurant order assistant (Özsüt, Taşocak, Simit Sarayı), technical mentorship on a GPU-backed real-time speech/lip-sync avatar, children's reading-analysis pipeline, press-covered accessibility assistant for visually impaired students, and a UAV YOLO vision pipeline.

## Systems Focus

- **LLM runtime & GPU optimization:** KV-cache behavior, quantization (GGUF, FP8, NVFP4), paging, memory pressure, CUDA/Triton/Vulkan kernel correctness, and controlled A/B/A benchmarking.
- **OS & systems programming:** Rust (`std` and `no_std`), C/C++, lock lifetimes, driver/runtime boundaries, and explicit failure-mode testing.
- **RAG, agents & applied AI:** grounded retrieval, tool-using workflows, evaluation harnesses, and real-time speech/vision/robotics integration.

## Engineering Workflow

I use coding agents heavily for implementation, refactoring, test generation, and exploration, while keeping architecture, invariants, measurement discipline, and upstream review standards human-directed. Every patch is verified locally on real hardware with regression tests, sanitizers where applicable, and honest disclosure of untested targets.

<div align="center">

<sub><code>Build -> Measure -> Break -> Fix -> Benchmark -> Ship</code></sub>

</div>

## Core Stack

| Area | Tools |
|---|---|
| **Systems & GPU** | Rust (`std` / `no_std`) · C · C++ · CUDA · Triton · Vulkan |
| **AI & Inference** | Python · PyTorch · vLLM · llama.cpp · Candle · Unsloth · Transformers |
| **Backend & Agents** | Go · LangGraph · FastAPI · PostgreSQL · Redis · SQL |
| **Vision & Robotics** | OpenCV · YOLO · PyBullet |
| **Product & Infra** | TypeScript / JavaScript · React · Flutter · Docker · Linux |

<div align="center">

## Languages

<p>
  <img src="https://img.shields.io/badge/English-Advanced-1f6feb?style=for-the-badge" alt="English — Advanced">
  <img src="https://img.shields.io/badge/T%C3%BCrk%C3%A7e-Native-e30a17?style=for-the-badge" alt="Turkish — Native">
</p>
<p>
  <img src="https://img.shields.io/badge/Espa%C3%B1ol-Familiar-f1c40f?style=flat-square" alt="Spanish — Familiar">
  <img src="https://img.shields.io/badge/Fran%C3%A7ais-Familiar-3498db?style=flat-square" alt="French — Familiar">
  <img src="https://img.shields.io/badge/Deutsch-Familiar-555555?style=flat-square" alt="German — Familiar">
</p>

<sub>Curious by default. Comfortable picking up a new language or stack when the system problem calls for it.</sub>

</div>
