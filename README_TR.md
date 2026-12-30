<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg">
  <img alt="Muhammed Emin Çelik — LLM Sistemleri & GPU Runtime Mühendisi" src="./assets/header-dark.svg" width="100%">
</picture>

<br/>

<p>
  <a href="./README.md"><img src="https://img.shields.io/badge/LANG-EN-334155?style=flat-square&labelColor=0B1220" alt="English"></a>
  <a href="./README_TR.md"><img src="https://img.shields.io/badge/D%C4%B0L-TR-0369A1?style=flat-square&labelColor=0B1220" alt="Türkçe"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/zwaan-labs/zwaan-inference"><img src="https://img.shields.io/badge/PROJE-Zwaan_Inference-047857?style=flat-square&labelColor=0B1220" alt="Zwaan Inference"></a>
  <a href="https://github.com/Zwannfrederick/DryOS"><img src="https://img.shields.io/badge/OS-DryOS-334155?style=flat-square&labelColor=0B1220" alt="DryOS"></a>
  <a href="https://github.com/zwaan-labs/zwaan-inference/releases"><img src="https://img.shields.io/badge/PYPI-zwaan--inference-0369A1?style=flat-square&labelColor=0B1220" alt="Zwaan Inference Sürümleri"></a>
</p>

<sub><i>Kernel kısıtlarından gerçek dünya etkileşimine uzanan, ölçülebilir ve donanım farkındalıklı AI ve sistem yazılımları geliştiriyorum.</i></sub>

</div>

---

## `$ whoami`

LLM runtime mühendisliği, GPU bellek ve kernel optimizasyonu, yerel inference ve düşük seviyeli sistem yazılımları (**Rust**, **C++/CUDA**, **Triton**, **Python**, **Go**) üzerine çalışan bir Bilgisayar Mühendisliği öğrencisiyim.

Çalışmalarımın merkezi, etkileyici bir model demosu ile sıkı donanım bütçeleri (4 GB VRAM hedefleri dahil), gerçek eşzamanlılık ve tekrarlanabilir benchmark’lar altında ayakta kalan yazılım arasındaki mühendislik katmanı.

---

## Açık Kaynak Katkıları

### Merge Edilenler (8)

| Repo | PR | Özet |
| :--- | :--- | :--- |
| **`unslothai/unsloth`** | [`#22465`](https://github.com/unslothai/unsloth/pull/22465) | DoRA dondurulmuş temel satır normlarını optimizer adımları boyunca önbellekleme |
| **`unslothai/unsloth`** | [`#22841`](https://github.com/unslothai/unsloth/pull/22841) | Studio’da tekrar oynatılan özetlerde gereksiz satır içi recall’ı atlama |
| **`unslothai/unsloth`** | [`#23844`](https://github.com/unslothai/unsloth/pull/23844) | Strata server testinde zombie launcher alt süreçlerini yoksayma |
| **`unslothai/unsloth`** | [`#23341`](https://github.com/unslothai/unsloth/pull/23341) | Cloud özet kırpması sonrası sticky sınır aşınmasını önleme |
| **`unslothai/unsloth`** | [`#23712`](https://github.com/unslothai/unsloth/pull/23712) | SwiGLU ve GEGLU kernel’larında non-contiguous girdi desteği |
| **`unslothai/unsloth`** | [`#23710`](https://github.com/unslothai/unsloth/pull/23710) | NF4 `fast_gemv` ve `dequantize_nf4` içinde non-contiguous çıkış buffer koruması |
| **`unslothai/unsloth`** | [`#23711`](https://github.com/unslothai/unsloth/pull/23711) | `int4_packed` metadata önbellek geçersizleştirme ve strided tensor koruması |
| **`unslothai/unsloth`** | [`#22840`](https://github.com/unslothai/unsloth/pull/22840) | Muon içinde ROCm algılamasını ham `torch.version.hip` yerine `_is_rocm_torch` ile yapma |

### Upstream’de Atıf Alan / Kapsanan Çalışmalar

- **`ollama/ollama`** — **[`#20883`](https://github.com/ollama/ollama/pull/20883)** *(incelemede)*: `@jmorganca`, ayrık GPU’larda VRAM sığma kontrolünde CPU-only runner’ları atlama değişikliği için `@Zwannfrederick (#20313)` hesabına atıf yaptı.
- **`ggml-org/llama.cpp`** — **[`#33923`](https://github.com/ggml-org/llama.cpp/pull/33923)** *(kapsandı)*: cihaz bazlı Vulkan pinned host buffer yaması çift AMD GPU’da `@sigmaSd` tarafından doğrulandı; [`#35935`](https://github.com/ggml-org/llama.cpp/pull/35935) (`fcce4079c`) aynı yaklaşımı `master`’a aldığı için kapatıldı.

### Aktif Upstream PR ve Hata Raporları (37 PR · 4 Issue)

| Proje | Odak ve Doğrulama Notları | Bağlantılar |
| :--- | :--- | :--- |
| **[`unslothai`](https://github.com/unslothai)** · `unsloth` / `zoo` / `notebooks` | FP8 LoRA in-place epilogue, vektörleştirilmiş NVFP4 I/O, MoE Triton routing, GRPO sync korumaları, DoRA, Studio `gpu_arbiter`/unload, NF4/int8/`bnb_shim`/`rmsnorm`/8-bit optim (`#27953`, `@debojyoti-dev` tarafından RTX 3050’de doğrulandı) | [`#22466`](https://github.com/unslothai/unsloth/pull/22466) · [`#22467`](https://github.com/unslothai/unsloth/pull/22467) · [`#22837`](https://github.com/unslothai/unsloth/pull/22837) · [`#23339`](https://github.com/unslothai/unsloth/pull/23339) · [`#23340`](https://github.com/unslothai/unsloth/pull/23340) · [`#27952`](https://github.com/unslothai/unsloth/pull/27952)–[`#27956`](https://github.com/unslothai/unsloth/pull/27956) · [`#3523`](https://github.com/unslothai/unsloth-zoo/pull/3523)–[`#3526`](https://github.com/unslothai/unsloth-zoo/pull/3526) · [`#466`](https://github.com/unslothai/notebooks/pull/466) |
| **[`huggingface/candle`](https://github.com/huggingface/candle)** | Non-contiguous `QMatMul`, cuBLAS padded leading-dimension GEMM, zero-sized CUDA tensor yolları, Metal `QMetalStorage` hata raporu (bağlı PR [`#4231`](https://github.com/huggingface/candle/pull/4231)) | [`#4227`](https://github.com/huggingface/candle/pull/4227)–[`#4229`](https://github.com/huggingface/candle/pull/4229) · [`#4230`](https://github.com/huggingface/candle/issues/4230) |
| **[`vllm-project/vllm`](https://github.com/vllm-project/vllm)** | Mamba CPU `NULL_BLOCK_ID` no-op zorunluluğu, NVFP4 KV-cache layout (`#72772`, `@OOsemka` tarafından RTX 5090’da 74/74 geçti), SWA blok geri kazanımı, PP hibrit KV sıkıştırma | [`#72771`](https://github.com/vllm-project/vllm/pull/72771)–[`#72774`](https://github.com/vllm-project/vllm/pull/72774) · [`#72789`](https://github.com/vllm-project/vllm/pull/72789) |
| **[`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust)** | Capture-safe stream-ordered bellek bırakma, primary-context stream pool yaşam döngüsü, `cuda-oxide` MIR lowering (`memset`, `black_box`, `bool` transmute) | [`#1943`](https://github.com/NVIDIA/cuda-rust/pull/1943) · [`#1945`](https://github.com/NVIDIA/cuda-rust/pull/1945) · [`#1947`](https://github.com/NVIDIA/cuda-rust/pull/1947)–[`#1949`](https://github.com/NVIDIA/cuda-rust/pull/1949) · [`#1944`](https://github.com/NVIDIA/cuda-rust/issues/1944) |
| **[`NVIDIA/open-gpu-kernel-modules`](https://github.com/NVIDIA/open-gpu-kernel-modules)** | ISR BH içinde RM GPU kilit sızıntısı ve fatal olmayan AER kalıcı arıza çitleme düzeltmesi (`#1558`, `@orium` tarafından RTX 5070 Ti Laptop GPU’da doğrulandı) | [`#1647`](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1647) |
| **[`triton-lang/triton`](https://github.com/triton-lang/triton)** | Membar bariyerlerini tüketicilere yaklaştırma; backend epilogue `scf.if` zamanlaması | [`#13180`](https://github.com/triton-lang/triton/pull/13180) · [`#13181`](https://github.com/triton-lang/triton/pull/13181) |
| **[`ollama/ollama`](https://github.com/ollama/ollama)** | Scheduler kilit çekişmesi, düz metin embedding batching, VRAM toparlama, hafif bellek tazeleme (`#20313`, [`#20883`](https://github.com/ollama/ollama/pull/20883) içinde atıf aldı) | [`#20312`](https://github.com/ollama/ollama/pull/20312)–[`#20317`](https://github.com/ollama/ollama/pull/20317) |
| **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** | Vulkan async transfer queue yarışı hata raporu | [`#34002`](https://github.com/ggml-org/llama.cpp/issues/34002) |

---

## Öne Çıkan Proje — [Zwaan Inference](https://github.com/zwaan-labs/zwaan-inference) *(eski adıyla ARGUS)*

**Rust, C++ ve CUDA** ile yazılmış donanım uyarlamalı LLM inference motoru — **sıfır `libllama` bağımlılığıyla** doğrudan değiştirilmemiş `libggml` üzerinde yerel GGUF inference çalıştırır (`46` `zwaan_*` C99 ABI sembolü). Rust CLI / OpenAI uyumlu daemon (`zwaan`, `zwaand`), C++17 runtime (contiguous ve opt-in paged KV cache, BPE tokenizer, tohumlanmış sampling, batched çoklu dizi yürütme) ve bağımlılıksız Python SDK içerir. *Apache-2.0 çekirdek · sıfır telemetri.*

<p align="center">
  <a href="https://github.com/zwaan-labs/zwaan-inference">
    <img src="https://raw.githubusercontent.com/zwaan-labs/zwaan-inference/main/assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput ve Tepe VRAM grafiği" width="840">
  </a>
</p>

| Donanım | Model & Quant | Zwaan Native Decode | Upstream `llama.cpp 1579b02` | Tepe VRAM (`1579b02` → Zwaan) |
| :--- | :--- | ---: | ---: | ---: |
| Tesla T4 `16 GB` (SM 7.5) | `Gemma-4-26B` `Q4_0` (warm, `n=3`) | **`20.86 tok/s`** | `12.80` (`oo=0`) / `14.27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5) | `Qwen4-35B-A3B` `UD-Q4_K_XL` (warm, `n=3`) | **`20.15 tok/s`** | `14.33` (`oo=0`) / `15.76` (`oo=1`) | — |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` (warm, `n=5`) | **`331.8 tok/s`** (`+11.5%`) | `297.5 tok/s` | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` (warm, `n=5`) | **`291.9 tok/s`** (`+9.5%`) | `266.4 tok/s` | `718` → **`450 MiB`** |

<sub><i>Eşleştirilmiş medyanlar (<code>gen=64</code>). <code>Qwen2.5-0.5B</code> üzerinde ilk warm prefill <code>1579b02</code>’nin <code>%3.7–%11.9</code> gerisindedir; <code>~268 MiB</code> VRAM düşüşü <code>n_vocab</code> ile ölçeklenir (<code>n_ubatch=512</code> yerine <code>n_outputs=1</code> logits). Tüm kısıtlar ve cold koşular <a href="https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/benchmarks/README.md">docs/benchmarks</a> sayfasındadır.</i></sub>

---

## Diğer Seçili Projeler

| Proje | Alan | Özet |
| :--- | :--- | :--- |
| **[DryOS](https://github.com/Zwannfrederick/DryOS)** | `no_std` Rust · OS | Ring-3 izole Linux v6.18 sürücü adaları, DRY Glass vektör kompozitörü ve boot edilebilir UEFI Live USB imajına sahip capability tabanlı `x86_64` microkernel masaüstü işletim sistemi. |
| **[OncoTwin](https://github.com/Zwannfrederick/oncotwin)** | ML · Araştırma | Primer AML’de (Beat AML 2.0 & FIMM/Malani) bütçe kısıtlı *ex vivo* ilaç paneli seçimi ve hasta düzeyinde conformal kısa liste değerlendirmesi (yalnızca araştırma amaçlı). |
| **[RoboTeach](https://github.com/Mahmut-OZTURK/roboteach)** | LLM · Robotik | LLM muhakemesini PyBullet simülasyonunda policy tabanlı robot kontrolüne bağlayan; simulation, planner, perception, skills ve evaluation modüllerini ayıran bitirme projesi. |
| **Uygulamalı AI & Ürünler** | Üretim | Multi-tenant restoran sipariş asistanı (Özsüt, Taşocak, Simit Sarayı), GPU destekli gerçek zamanlı konuşma/lip-sync avatarına teknik mentörlük, çocuk okuma analizi hattı, görme engelli öğrenciler için basına yansıyan erişilebilirlik asistanı ve İHA YOLO görü hattı. |

---

## Sistem Odağı & Mühendislik Akışı

- **LLM runtime & GPU optimizasyonu:** KV cache davranışı, quantization (GGUF, FP8, NVFP4), paging, bellek baskısı, CUDA/Triton/Vulkan kernel doğruluğu ve kontrollü A/B/A benchmark’lar.
- **İşletim sistemi & sistem programlama:** Rust (`std` ve `no_std`), C/C++, kilit yaşam döngüleri, sürücü/runtime sınırları ve açık hata-modu testleri.
- **RAG, agent & uygulamalı AI:** kaynaklı retrieval, araç kullanan akışlar, değerlendirme suit’leri ve gerçek zamanlı ses/görü/robotik entegrasyonu.

Coding agent’ları implementasyon, refactoring, test yazımı ve keşifte yoğun kullanırken mimariyi, değişmezleri, ölçüm disiplinini ve upstream inceleme standartlarını kendim yönetiyorum. Her yama gerçek donanımda regresyon testleri, uygun yerlerde sanitizer çıktıları ve test edilmeyen hedeflerin açık bildirimiyle doğrulanır.

---

## Temel Stack

| Alan | Araçlar |
| :--- | :--- |
| **Sistem & GPU** | `Rust (std / no_std)` · `C` · `C++` · `CUDA` · `Triton` · `Vulkan` |
| **AI & Inference** | `Python` · `PyTorch` · `vLLM` · `llama.cpp` · `Candle` · `Unsloth` · `Transformers` |
| **Backend & Agent** | `Go` · `LangGraph` · `FastAPI` · `PostgreSQL` · `Redis` · `SQL` |
| **Görü & Robotik** | `OpenCV` · `YOLO` · `PyBullet` |
| **Ürün & Altyapı** | `TypeScript / JavaScript` · `React` · `Flutter` · `Docker` · `Linux` |

<div align="center">

<br/>

<p>
  <img src="https://img.shields.io/badge/T%C3%BCrk%C3%A7e-Ana_Dil-047857?style=flat-square&labelColor=0B1220" alt="Türkçe — Ana dil">
  <img src="https://img.shields.io/badge/English-Advanced-0369A1?style=flat-square&labelColor=0B1220" alt="İngilizce — İleri">
  <img src="https://img.shields.io/badge/Espa%C3%B1ol-Familiar-334155?style=flat-square&labelColor=0B1220" alt="İspanyolca — Aşinalık">
  <img src="https://img.shields.io/badge/Fran%C3%A7ais-Familiar-334155?style=flat-square&labelColor=0B1220" alt="Fransızca — Aşinalık">
  <img src="https://img.shields.io/badge/Deutsch-Familiar-334155?style=flat-square&labelColor=0B1220" alt="Almanca — Aşinalık">
</p>

<sub>Merak varsayılan ayarım. Sistem problemi gerektirdiğinde yeni bir dil veya stack öğrenmekten çekinmem.</sub>

</div>
