<div align="center">

# Muhammed Emin Çelik

### LLM Sistemleri & GPU Runtime Mühendisi

**LLM Runtime · CUDA / Triton · Rust & C++ Sistemleri · Inference & Fine-Tuning · Agent & Robotik**

<p>
  <a href="./README.md"><img src="https://img.shields.io/badge/EN-English-1f6feb?style=for-the-badge" alt="English"></a>
  <a href="./README_TR.md"><img src="https://img.shields.io/badge/TR-T%C3%BCrk%C3%A7e-e30a17?style=for-the-badge" alt="Türkçe"></a>
</p>

<i>Kernel kısıtlarından gerçek dünya etkileşimine uzanan, ölçülebilir ve donanım farkındalıklı AI ve sistem yazılımları geliştiriyorum.</i>

</div>

---

## `$ whoami`

LLM runtime mühendisliği, GPU bellek ve kernel optimizasyonu, yerel inference ve düşük seviyeli sistem yazılımları (Rust, C++/CUDA, Triton, Python, Go) üzerine çalışan bir Bilgisayar Mühendisliği öğrencisiyim.

Çalışmalarımın merkezi, etkileyici bir model demosu ile sıkı donanım bütçeleri (4 GB VRAM hedefleri dahil), gerçek eşzamanlılık ve tekrarlanabilir benchmark’lar altında ayakta kalan yazılım arasındaki mühendislik katmanı.

## Açık Kaynak Katkıları

### Merge Edilenler (8)
- **[unslothai/unsloth](https://github.com/unslothai/unsloth):**
  - DoRA dondurulmuş temel satır normlarını optimizer adımları boyunca önbellekleme ([#22465](https://github.com/unslothai/unsloth/pull/22465))
  - Studio’da tekrar oynatılan özetlerde gereksiz satır içi recall’ı atlama ([#22841](https://github.com/unslothai/unsloth/pull/22841))
  - Cloud özet kırpması sonrası sticky sınır aşınmasını önleme ([#23341](https://github.com/unslothai/unsloth/pull/23341))
  - Strata server testinde zombie launcher alt süreçlerini yoksayma ([#23844](https://github.com/unslothai/unsloth/pull/23844))
  - NF4 `fast_gemv` ve `dequantize_nf4` içinde non-contiguous çıkış buffer koruması ([#23710](https://github.com/unslothai/unsloth/pull/23710))
  - `int4_packed` metadata önbellek geçersizleştirme ve strided tensor koruması ([#23711](https://github.com/unslothai/unsloth/pull/23711))
  - SwiGLU ve GEGLU kernel’larında non-contiguous girdi desteği ([#23712](https://github.com/unslothai/unsloth/pull/23712))
  - Muon içinde ROCm algılamasını ham `torch.version.hip` yerine `_is_rocm_torch` ile yapma ([#22840](https://github.com/unslothai/unsloth/pull/22840))

### Aktif Upstream PR ve Hata Raporları (İncelemede)
| Proje | Odak | Bağlantılar |
|---|---|---|
| **[unslothai/unsloth](https://github.com/unslothai/unsloth)**, **[unsloth-zoo](https://github.com/unslothai/unsloth-zoo)** & **[notebooks](https://github.com/unslothai/notebooks)** | FP8 LoRA in-place epilogue, vektörleştirilmiş NVFP4 I/O, MoE Triton routing, GRPO sync korumaları, DoRA, Studio `gpu_arbiter`/unload, NF4/int8/`bnb_shim`/`rmsnorm`/8-bit optim düzeltmeleri | [#22466](https://github.com/unslothai/unsloth/pull/22466) · [#22467](https://github.com/unslothai/unsloth/pull/22467) · [#22837](https://github.com/unslothai/unsloth/pull/22837) · [#23339](https://github.com/unslothai/unsloth/pull/23339) · [#23340](https://github.com/unslothai/unsloth/pull/23340) · [#27952](https://github.com/unslothai/unsloth/pull/27952)–[#27956](https://github.com/unslothai/unsloth/pull/27956) · [#3523](https://github.com/unslothai/unsloth-zoo/pull/3523)–[#3526](https://github.com/unslothai/unsloth-zoo/pull/3526) · [#466](https://github.com/unslothai/notebooks/pull/466) |
| **[huggingface/candle](https://github.com/huggingface/candle)** | Non-contiguous `QMatMul`, cuBLAS padded leading-dimension GEMM, zero-sized CUDA tensor yolları, Metal `QMetalStorage` hata raporu | [#4227](https://github.com/huggingface/candle/pull/4227) · [#4228](https://github.com/huggingface/candle/pull/4228) · [#4229](https://github.com/huggingface/candle/pull/4229) · [#4230](https://github.com/huggingface/candle/issues/4230) |
| **[vllm-project/vllm](https://github.com/vllm-project/vllm)** | Mamba CPU `NULL_BLOCK_ID` no-op zorunluluğu, NVFP4 KV-cache layout, SWA blok geri kazanımı, PP hibrit KV-cache sıkıştırma | [#72771](https://github.com/vllm-project/vllm/pull/72771)–[#72774](https://github.com/vllm-project/vllm/pull/72774) · [#72789](https://github.com/vllm-project/vllm/pull/72789) |
| **[NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust)** | Capture-safe stream-ordered bellek bırakma, primary-context stream pool yaşam döngüsü, `cuda-oxide` MIR lowering (`memset`, `black_box`, `bool` transmute) | [#1943](https://github.com/NVIDIA/cuda-rust/pull/1943) · [#1945](https://github.com/NVIDIA/cuda-rust/pull/1945) · [#1947](https://github.com/NVIDIA/cuda-rust/pull/1947)–[#1949](https://github.com/NVIDIA/cuda-rust/pull/1949) · [#1944](https://github.com/NVIDIA/cuda-rust/issues/1944) |
| **[NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)** | Erişilemeyen GPU durumunda ISR bottom half içinde donanım erişimi olmadan RM GPU kilidini bırakma | [#1647](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1647) |
| **[triton-lang/triton](https://github.com/triton-lang/triton)** | Membar bariyerlerini tüketicilere yaklaştırma; backend epilogue `scf.if` zamanlaması | [#13180](https://github.com/triton-lang/triton/pull/13180) · [#13181](https://github.com/triton-lang/triton/pull/13181) |
| **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** | Vulkan async transfer queue yarışı hata raporu (per-device pinned-buffer PR [#33923](https://github.com/ggml-org/llama.cpp/pull/33923), [#35935](https://github.com/ggml-org/llama.cpp/pull/35935) ile kapsandı) | [#34002](https://github.com/ggml-org/llama.cpp/issues/34002) |
| **[ollama/ollama](https://github.com/ollama/ollama)** | Scheduler kilit çekişmesi, embedding batching, VRAM toparlama ve hafif bellek tazeleme | [#20312](https://github.com/ollama/ollama/pull/20312)–[#20317](https://github.com/ollama/ollama/pull/20317) |

## Seçili Projeler

- **[Zwaan Inference](https://github.com/zwaan-labs/zwaan-inference) *(eski adıyla ARGUS)* — Donanım uyarlamalı LLM inference motoru:** sıfır `libllama` bağımlılığıyla (`libggml` üzerinde doğrudan `46` `zwaan_*` C99 ABI sembolü) çalışan Rust, C++ ve CUDA tabanlı yerel runtime. Kendi GGUF yükleyicisi, contiguous ve opt-in paged KV cache’i (prefix forking, COW, `Host<->Gpu` geçişi), BPE tokenizer’ı, tohumlanmış sampling ve tek-graf batched çoklu dizi yürütme katmanına sahip. RTX 3050 Ti 4 GB üzerinde (`Qwen2.5-0.5B-Instruct`, `Q4_0`, `7/7` greedy hash eşitliği) `331.8 tok/s` (`llama.cpp` `1579b02`’ye göre `+11.5%` decode, `~268 MiB` daha düşük tepe VRAM, `1.30–1.55×` daha hızlı warm load). PyPI’da hazır Linux `x86_64` wheel’leri (`zwaan-inference` + ayrık `zwaan-inference-cuda` eklentisi, Apache-2.0).
- **[DryOS](https://github.com/Zwannfrederick/DryOS) — `no_std` Rust x86_64 microkernel OS:** Ring-3 izole Linux v6.18 sürücü adaları, DRY Glass vektör kompozitörü ve boot edilebilir UEFI Live USB imajına sahip capability tabanlı masaüstü işletim sistemi.
- **[OncoTwin](https://github.com/Zwannfrederick/oncotwin) — Conformal AML ilaç paneli seçimi:** Primer AML’de (Beat AML 2.0 & FIMM/Malani) bütçe kısıtlı *ex vivo* ilaç paneli seçimi ve hasta düzeyinde conformal kısa liste değerlendirmesi (yalnızca araştırma amaçlı).
- **[RoboTeach](https://github.com/Mahmut-OZTURK/roboteach) — LLM kontrollü robotik:** LLM muhakemesini PyBullet simülasyonunda policy tabanlı robot kontrolüne bağlayan; simulation, planner, perception, skills ve evaluation modüllerini ayıran bitirme projesi.
- **Uygulamalı AI & Ürün Sistemleri:** multi-tenant restoran sipariş asistanı (Özsüt, Taşocak, Simit Sarayı), GPU destekli gerçek zamanlı konuşma/lip-sync avatarına teknik mentörlük, çocuk okuma analizi hattı, görme engelli öğrenciler için basına yansıyan erişilebilirlik asistanı ve İHA YOLO görü hattı.

## Sistem Odağı

- **LLM runtime & GPU optimizasyonu:** KV cache davranışı, quantization (GGUF, FP8, NVFP4), paging, bellek baskısı, CUDA/Triton/Vulkan kernel doğruluğu ve kontrollü A/B/A benchmark’lar.
- **İşletim sistemi & sistem programlama:** Rust (`std` ve `no_std`), C/C++, kilit yaşam döngüleri, sürücü/runtime sınırları ve açık hata-modu testleri.
- **RAG, agent & uygulamalı AI:** kaynaklı retrieval, araç kullanan akışlar, değerlendirme suit’leri ve gerçek zamanlı ses/görü/robotik entegrasyonu.

## Mühendislik Akışı

Coding agent’ları implementasyon, refactoring, test yazımı ve keşifte yoğun kullanırken mimariyi, değişmezleri, ölçüm disiplinini ve upstream inceleme standartlarını kendim yönetiyorum. Her yama gerçek donanımda regresyon testleri, uygun yerlerde sanitizer çıktıları ve test edilmeyen hedeflerin açık bildirimiyle doğrulanır.

<div align="center">

<sub><code>Build -> Measure -> Break -> Fix -> Benchmark -> Ship</code></sub>

</div>

## Temel Stack

| Alan | Araçlar |
|---|---|
| **Sistem & GPU** | Rust (`std` / `no_std`) · C · C++ · CUDA · Triton · Vulkan |
| **AI & Inference** | Python · PyTorch · vLLM · llama.cpp · Candle · Unsloth · Transformers |
| **Backend & Agent** | Go · LangGraph · FastAPI · PostgreSQL · Redis · SQL |
| **Görü & Robotik** | OpenCV · YOLO · PyBullet |
| **Ürün & Altyapı** | TypeScript / JavaScript · React · Flutter · Docker · Linux |

<div align="center">

## Diller

<p>
  <img src="https://img.shields.io/badge/T%C3%BCrk%C3%A7e-Ana_Dil-e30a17?style=for-the-badge" alt="Türkçe — Ana dil">
  <img src="https://img.shields.io/badge/English-Advanced-1f6feb?style=for-the-badge" alt="İngilizce — İleri">
</p>
<p>
  <img src="https://img.shields.io/badge/Espa%C3%B1ol-Familiar-f1c40f?style=flat-square" alt="İspanyolca — Aşinalık">
  <img src="https://img.shields.io/badge/Fran%C3%A7ais-Familiar-3498db?style=flat-square" alt="Fransızca — Aşinalık">
  <img src="https://img.shields.io/badge/Deutsch-Familiar-555555?style=flat-square" alt="Almanca — Aşinalık">
</p>

<sub>Merak varsayılan ayarım. Sistem problemi gerektirdiğinde yeni bir dil veya stack öğrenmekten çekinmem.</sub>

</div>
