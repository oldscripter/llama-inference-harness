#include "inference_runner.h"
#include <iostream>
#include <iomanip>
#include <cxxopts.hpp>

int main(int argc, char** argv) 
{
    cxxopts::Options options("llama_harness", "Multi-backend LLM inference harness");
    
    options.add_options()
        ("model", "Path to GGUF model", cxxopts::value<std::string>())
        ("prompt", "Input prompt", cxxopts::value<std::string>()->default_value("What is artificial intelligence?"))
        ("backend", "Backend (cpu/cuda/metal)", cxxopts::value<std::string>()->default_value("cpu"))
        ("gpu-layers", "Number of layers to offload to GPU", cxxopts::value<int>()->default_value("0"))
        ("threads", "Number of CPU threads", cxxopts::value<int>()->default_value("4"))
        ("predict", "Number of tokens to generate", cxxopts::value<int>()->default_value("256"))
        ("help", "Print usage");
    
    auto result = options.parse(argc, argv);
    
    if (result.count("help"))
    {
        std::cout << options.help() << std::endl;
        return 0;
    }
    
    InferenceConfig config;
    config.model_path = result["model"].as<std::string>();
    config.backend = result["backend"].as<std::string>();
    config.n_gpu_layers = result["gpu-layers"].as<int>();
    config.n_threads = result["threads"].as<int>();
    config.n_predict = result["predict"].as<int>();
    
    std::cout << "\n🚀 Starting inference with:\n";
    std::cout << "   Model: " << config.model_path << "\n";
    std::cout << "   Backend: " << config.backend << "\n";
    std::cout << "   GPU layers: " << config.n_gpu_layers << "\n\n";
    
    try
    {
        InferenceRunner runner(config);
        auto metrics = runner.runInference(result["prompt"].as<std::string>());
        
        // Выводим результаты в красивом формате
        std::cout << "\n📊 METRICS:\n";
        std::cout << "   Prefill time: " << std::fixed << std::setprecision(2) << metrics.prefill_ms << " ms\n";
        std::cout << "   Prefill speed: " << std::setprecision(1) << metrics.prefill_tps << " t/s\n";
        std::cout << "   TTFT: " << metrics.ttft_ms << " ms\n";
        std::cout << "   Generation time: " << metrics.generation_ms << " ms\n";
        std::cout << "   Generation speed: " << metrics.generation_tps << " t/s\n";
        std::cout << "   Peak memory: " << metrics.peak_memory_mb << " MB\n";
        std::cout << "   Total tokens: " << metrics.n_total_tokens << "\n";
        
        std::cout << "\n💬 Generated text:\n" << metrics.generated_text << "\n\n";
        
    }
    catch (const std::exception& e)
    {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}