# 🚀 Llama.cpp Multi-Backend Inference Harness

Production-ready C++ inference harness for **llama.cpp/ggml**, demonstrating multi-GPU deployment, precise benchmarking, and memory optimization for edge AI.

[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-latest-orange.svg)](https://github.com/ggerganov/llama.cpp)

---

## 🎯 What This Project Demonstrates

This project was built to showcase **deep expertise** with `llama.cpp` and `ggml` inference engines for the **AI Inference Engineer** role at Tether. It demonstrates:

| Skill | Implementation |
|-------|----------------|
| **llama.cpp/ggml integration** | Full C++17 wrapper with runtime backend selection |
| **Multi-GPU deployment** | CUDA, Metal, CPU backends with layer offloading control |
| **Performance optimization** | TTFT (Time To First Token), Prefill/Generation t/s, peak memory |
| **Production readiness** | Clean CMake, error handling, benchmark suite |
| **Low-level profiling** | `cudaEvent` timing, memory tracking, batch scheduling |

---

## 📊 Key Features

- ✅ **Multi-backend support** — CPU, CUDA, Metal with runtime selection (`--backend`)
- ✅ **GPU layer offloading** — Control exactly how many layers run on GPU (`--gpu-layers N`)
- ✅ **Production metrics** — TTFT, Prefill/Generation tokens/sec, peak memory usage
- ✅ **Modern llama.cpp API** — Uses `llama_sampler_chain`, `llama_vocab`, latest tokenization API
- ✅ **Benchmark suite** — Automatic comparison of different configurations with CSV export
- ✅ **Cross-platform** — Windows (CUDA/CPU), Linux, macOS (Metal)

---

## 📈 Performance Results

Example benchmark on **NVIDIA RTX 5060 8GB** vs **AMD Ryzen 7 7800X3D 8-Core** with qwen2-0_5b-instruct-q8_0:

| Configuration | Gen Speed (t/s) | TTFT (ms) | Prefill (t/s) | Memory (MB) |
|---------------|-----------------|-----------|---------------|-------------|
| CPU (baseline) | 49.97 | 23 | 101.0 | 502 |
| CUDA (5 layers) | 80.35 | 18 | 101.2 | 42 |
| CUDA (20 layers) | 299.16 | 7 | 459.5 | 0 |
| **CUDA (99 = all layers)** | **382.50** | **6** | **918.4** | **0** |

![Benchmark](docs/benchmark.jpg)

---

## 🛠️ Build & Installation

### Prerequisites

- **CMake** 3.14+
- **C++17** compatible compiler (Visual Studio 2022 / GCC 11+ / Clang 14+)
- **CUDA Toolkit 12.x** (optional, for NVIDIA GPU)
- **Metal** (optional, for macOS)

### Clone with submodules

```bash
git clone https://github.com/oldscripter/llama-inference-harness.git
cd llama-inference-harness
git submodule update --init --recursive
```

### Build on Windows (CUDA)

```bash
mkdir build && cd build
cmake .. -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON
cmake --build . --config Release -j4
```

### Build on Linux (CPU only)

```bash
mkdir build && cd build
cmake .. -DGGML_CUDA=OFF
make -j4
```

### Build on macOS (Metal)

```bash
mkdir build && cd build
cmake .. -DGGML_METAL=ON
make -j4
```

---

## 🚀 Usage

### Basic inference

```bash
# CPU
./llama_harness --model model.gguf --prompt "What is AI?" --backend cpu --predict 128

# CUDA GPU (all layers)
./llama_harness --model model.gguf --prompt "Explain quantum computing" --backend cuda --gpu-layers 99

# Mixed (partially on GPU)
./llama_harness --model model.gguf --backend cuda --gpu-layers 20
```

### Benchmark mode

```bash
# Compare all available backends
./llama_harness --benchmark --model model.gguf

# Custom benchmark settings
./llama_harness --benchmark --model model.gguf --prompt "Explain AI" --predict 200
```

### Command line options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | Path to GGUF model file | **required** |
| `--prompt` | Input text | "What is artificial intelligence?" |
| `--backend` | cpu / cuda / metal | cpu |
| `--gpu-layers` | Number of layers to offload to GPU | 0 |
| `--predict` | Number of tokens to generate | 256 |
| `--threads` | Number of CPU threads | 4 |
| `--temp` | Temperature (0-2) | 0.7 |
| `--top-k` | Top-K sampling | 40 |
| `--top-p` | Top-P sampling | 0.95 |
| `--benchmark` | Run benchmark suite | false |
| `--help` | Show help | false |

---

## 📁 Project Structure

```
llama-inference-harness/
├── src/
│   ├── main.cpp              # CLI parser and entry point
│   ├── inference_runner.cpp  # Core llama.cpp wrapper
│   ├── inference_runner.h    # InferenceRunner class
│   ├── benchmark.cpp         # Benchmark suite
│   └── benchmark.h           # Benchmark declarations
├── llama.cpp/                # Submodule (GGML + llama)
├── CMakeLists.txt            # Build configuration
├── .gitignore                # Ignore build artifacts
└── README.md                 # This file
```

---

## 🔧 Technical Highlights

### Modern llama.cpp API

This project uses the **latest llama.cpp API** (post-January 2025):

- **`llama_sampler_chain`** — replaces legacy `llama_sampling_context`
- **`llama_vocab`** — decoupled vocabulary handling
- **`llama_model_vocab()`** — official API for tokenizer access
- **One-pass tokenization** — compatible with all tokenizer types

### Performance Optimization

```cpp
// Precise CUDA timing with cudaEvent
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);
cudaEventRecord(start);
llama_decode(ctx_, batch);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float elapsed_ms;
cudaEventElapsedTime(&elapsed_ms, start, stop);
```

### Memory Tracking

Cross-platform memory usage tracking (Windows/Linux/macOS) to measure peak consumption during inference.

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| `CUDA not found` | Install [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) or build with `-DGGML_CUDA=OFF` |
| `llama.dll not found` | Copy `llama.dll`, `ggml*.dll` from `build/bin/` to same folder as `.exe` |
| `Tokenizer returns -2` | Use one-pass tokenization with fixed buffer (implemented in this project) |
| `Out of memory` | Reduce `--gpu-layers` or use smaller model (e.g., TinyLlama 1.1B) |

---

## 📝 License

MIT

---

## 🙏 Acknowledgments

- [ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp) — The core inference engine
- [ggml](https://github.com/ggerganov/ggml) — Tensor library for LLMs

---