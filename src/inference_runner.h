// @author Stanislav Talanov (oldscripter@gmail.com)

#pragma once

#include "llama.h"

#include <string>
#include <memory>
#include <vector>
#include <chrono>
#include <random>

struct InferenceConfig
{
    std::string model_path;
    std::string backend;    // cpu, cuda, metal
    int n_gpu_layers = 99;  // all layers - on GPU by default
    int n_threads = 4;
    int n_predict = 256;
    float temperature = 0.7f;
    int top_k = 40;
    float top_p = 0.95f;
    int seed = 1234;
};

struct InferenceMetrics
{
    double prefill_ms = 0;
    double generation_ms = 0;
    double ttft_ms = 0;
    double prefill_tps = 0;
    double generation_tps = 0;
    size_t peak_memory_mb = 0;
    std::string generated_text;
    int n_total_tokens = 0;
};

class InferenceRunner
{
public:
    InferenceRunner(const InferenceConfig& config);
    ~InferenceRunner();
    
    InferenceMetrics runInference(const std::string& prompt);
    
    static bool isBackendAvailable(const std::string& backend);
    static std::string getGPUInfo();

private:
    InferenceConfig config_;
    llama_model* model_;
    llama_context* ctx_;
    llama_sampler* sampler_;
    std::mt19937 rng_;
    
    void initBackend();
    void loadModel();
    void initSampler();
    std::vector<llama_token> tokenize(const std::string& text, bool add_bos);
    size_t getPeakMemoryUsage();
};