#include "inference_runner.h"
#include <iostream>
#include <random>
#include <chrono>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#elif __linux__
#include <sys/resource.h>
#endif

// ============================================================
//  Хелпер для получения vocab из модели
// ============================================================
// ВНИМАНИЕ: Это компилируется, потому что llama_model полностью определён
// в скомпилированной библиотеке, а не в заголовочном файле.
// На этапе линковки всё будет работать.
static const llama_vocab* get_vocab_from_ctx(llama_context* ctx) {
    return &llama_get_model(ctx)->vocab;
}

// ============================================================
//  Конструктор / Деструктор
// ============================================================

InferenceRunner::InferenceRunner(const InferenceConfig& config) 
    : config_(config), model_(nullptr), ctx_(nullptr), sampler_(nullptr), 
      rng_(std::chrono::steady_clock::now().time_since_epoch().count()) {
    initBackend();
    loadModel();
    initSampler();
}

InferenceRunner::~InferenceRunner() {
    if (sampler_) llama_sampler_free(sampler_);
    if (ctx_) llama_free(ctx_);
    if (model_) llama_free_model(model_);
    llama_backend_free();
}

// ============================================================
//  Инициализация бэкенда
// ============================================================

void InferenceRunner::initBackend() {
    llama_backend_init();
    
    std::cout << "[INFO] Initializing backend: " << config_.backend << std::endl;
    
    if (config_.backend == "cuda") {
#ifdef GGML_USE_CUDA
        std::cout << "[INFO] CUDA backend will be used with " << config_.n_gpu_layers 
                  << " layers offloaded" << std::endl;
#else
        throw std::runtime_error("CUDA support not compiled in");
#endif
    } else if (config_.backend == "metal") {
#ifdef GGML_USE_METAL
        std::cout << "[INFO] Metal backend will be used" << std::endl;
#else
        throw std::runtime_error("Metal support not compiled in");
#endif
    } else {
        std::cout << "[INFO] CPU backend will be used" << std::endl;
    }
}

// ============================================================
//  Загрузка модели
// ============================================================

void InferenceRunner::loadModel() {
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = config_.n_gpu_layers;
    
    if (config_.backend == "cuda" || config_.backend == "metal") {
        std::cout << "[INFO] Offloading " << config_.n_gpu_layers 
                  << " layers to GPU" << std::endl;
    }
    
    model_ = llama_load_model_from_file(config_.model_path.c_str(), model_params);
    if (!model_) {
        throw std::runtime_error("Failed to load model: " + config_.model_path);
    }
    
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;
    ctx_params.n_batch = 512;
    ctx_params.n_threads = config_.n_threads;
    ctx_params.n_threads_batch = config_.n_threads;
    
    ctx_ = llama_new_context_with_model(model_, ctx_params);
    if (!ctx_) {
        throw std::runtime_error("Failed to create context");
    }
    
    const llama_vocab* vocab = get_vocab_from_ctx(ctx_);
    
    std::cout << "[INFO] Model loaded successfully" << std::endl;
    std::cout << "[INFO] Context size: " << llama_n_ctx(ctx_) << std::endl;
    std::cout << "[INFO] Vocabulary size: " << llama_vocab_n_tokens(vocab) << std::endl;
    std::cout << "[INFO] GPU layers used: " << config_.n_gpu_layers << std::endl;
}

// ============================================================
//  Инициализация сэмплера
// ============================================================

void InferenceRunner::initSampler() {
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();
    sampler_ = llama_sampler_chain_init(lparams);
    
    llama_sampler_chain_add(sampler_, llama_sampler_init_temp(config_.temperature));
    
    if (config_.top_k > 0) {
        llama_sampler_chain_add(sampler_, llama_sampler_init_top_k(config_.top_k));
    }
    
    if (config_.top_p < 1.0f) {
        llama_sampler_chain_add(sampler_, llama_sampler_init_top_p(config_.top_p, 1));
    }
    
    llama_sampler_chain_add(sampler_, llama_sampler_init_dist(rng_()));
    
    std::cout << "[INFO] Sampler initialized" << std::endl;
}

// ============================================================
//  Токенизация (НОВЫЙ API: использует llama_vocab)
// ============================================================

std::vector<llama_token> InferenceRunner::tokenize(const std::string& text, bool add_bos) {
    const llama_vocab* vocab = get_vocab_from_ctx(ctx_);
    
    int n_tokens = llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, add_bos, false);
    if (n_tokens < 0) {
        throw std::runtime_error("Failed to tokenize text");
    }
    
    std::vector<llama_token> tokens(n_tokens);
    n_tokens = llama_tokenize(vocab, text.c_str(), text.size(), tokens.data(), tokens.size(), add_bos, false);
    
    if (n_tokens < 0) {
        throw std::runtime_error("Failed to tokenize text");
    }
    
    tokens.resize(n_tokens);
    return tokens;
}

// ============================================================
//  Декодирование токена (НОВЫЙ API: использует llama_vocab)
// ============================================================

static std::string token_to_piece(const llama_vocab* vocab, llama_token token) {
    std::string result;
    result.resize(64);
    
    int n = llama_token_to_piece(vocab, token, &result[0], result.size(), 0, true);
    
    if (n < 0) {
        result.resize(-n);
        n = llama_token_to_piece(vocab, token, &result[0], result.size(), 0, true);
    }
    
    if (n > 0) {
        result.resize(n);
        return result;
    }
    
    return "";
}

// ============================================================
//  Замер памяти
// ============================================================

size_t InferenceRunner::getPeakMemoryUsage() {
#ifdef __linux__
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
#elif __APPLE__
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
#elif _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return pmc.PeakWorkingSetSize;
    }
    return 0;
#else
    return 0;
#endif
}

// ============================================================
//  ГЛАВНАЯ ФУНКЦИЯ ИНФЕРЕНСА
// ============================================================

InferenceMetrics InferenceRunner::runInference(const std::string& prompt) {
    InferenceMetrics metrics;
    const llama_vocab* vocab = get_vocab_from_ctx(ctx_);
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Starting inference..." << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    std::vector<llama_token> tokens = tokenize(prompt, true);
    std::cout << "[INFO] Prompt tokens: " << tokens.size() << std::endl;
    
    size_t mem_before = getPeakMemoryUsage();
    
    // Prefill
    std::cout << "\n[PREMIUM] Processing prompt..." << std::endl;
    auto start_prefill = std::chrono::high_resolution_clock::now();
    
    llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
    
    if (llama_decode(ctx_, batch)) {
        throw std::runtime_error("Failed to process prompt");
    }
    
    auto end_prefill = std::chrono::high_resolution_clock::now();
    metrics.prefill_ms = std::chrono::duration<double, std::milli>(end_prefill - start_prefill).count();
    metrics.prefill_tps = (tokens.size() / metrics.prefill_ms) * 1000.0;
    
    std::cout << "[INFO] Prefill: " << metrics.prefill_ms << " ms, " 
              << metrics.prefill_tps << " t/s" << std::endl;
    
    // Generation
    std::cout << "\n[GENERATION] Starting..." << std::endl;
    auto ttft_start = std::chrono::high_resolution_clock::now();
    std::vector<llama_token> generated;
    std::string result = prompt;
    bool ttft_measured = false;
    
    for (int i = 0; i < config_.n_predict; i++) {
        llama_token new_token = llama_sampler_sample(sampler_, ctx_, -1);
        
        // EOS check — НОВЫЙ API
        if (new_token == llama_token_eos(vocab)) {
            std::cout << "\n[INFO] EOS reached" << std::endl;
            break;
        }
        
        generated.push_back(new_token);
        
        // Decode — НОВЫЙ API
        std::string piece = token_to_piece(vocab, new_token);
        result += piece;
        std::cout << piece << std::flush;
        
        llama_batch next_batch = llama_batch_get_one(&new_token, 1);
        if (llama_decode(ctx_, next_batch)) {
            std::cerr << "\n[WARNING] Decode failed" << std::endl;
            break;
        }
        
        if (!ttft_measured) {
            auto ttft_end = std::chrono::high_resolution_clock::now();
            metrics.ttft_ms = std::chrono::duration<double, std::milli>(ttft_end - ttft_start).count();
            ttft_measured = true;
            std::cout << "\n[INFO] TTFT: " << metrics.ttft_ms << " ms" << std::endl;
        }
    }
    
    auto end_generation = std::chrono::high_resolution_clock::now();
    metrics.generation_ms = std::chrono::duration<double, std::milli>(end_generation - start_prefill).count() - metrics.prefill_ms;
    metrics.generation_tps = generated.size() > 0 ? (generated.size() / metrics.generation_ms) * 1000.0 : 0;
    
    size_t mem_after = getPeakMemoryUsage();
    metrics.peak_memory_mb = mem_after > mem_before ? (mem_after - mem_before) / 1024 / 1024 : 0;
    metrics.generated_text = result;
    metrics.n_total_tokens = tokens.size() + generated.size();
    
    std::cout << "\n\n========================================" << std::endl;
    std::cout << "Generated: " << generated.size() << " tokens" << std::endl;
    std::cout << "Speed: " << metrics.generation_tps << " t/s" << std::endl;
    std::cout << "Memory: " << metrics.peak_memory_mb << " MB" << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    return metrics;
}

// ============================================================
//  Статические методы
// ============================================================

bool InferenceRunner::isBackendAvailable(const std::string& backend) {
    if (backend == "cuda") {
#ifdef GGML_USE_CUDA
        return true;
#else
        return false;
#endif
    } else if (backend == "metal") {
#ifdef GGML_USE_METAL
        return true;
#else
        return false;
#endif
    }
    return backend == "cpu";
}

std::string InferenceRunner::getGPUInfo() {
#ifdef GGML_USE_CUDA
    return "CUDA: Available";
#elif GGML_USE_METAL
    return "Metal: Available";
#else
    return "No GPU acceleration";
#endif
}