// @author Stanislav Talanov (oldscripter@gmail.com)

#include "benchmark.h"

#include <iostream>
#include <iomanip>
#include <fstream>

std::vector<BenchmarkResult> Benchmark::runAllConfigs(
    const std::string& model_path,
    const std::string& prompt,
    int n_predict)
{
    
    std::vector<BenchmarkResult> results;
    
    struct Config {
        std::string name;
        std::string backend;
        int gpu_layers;
    };
    
    std::vector<Config> configs;
    
    configs.push_back({"CPU (baseline)", "cpu", 0});
    
#ifdef GGML_USE_CUDA
    configs.push_back({"CUDA (5 layers)", "cuda", 5});
    configs.push_back({"CUDA (20 layers)", "cuda", 20});
    configs.push_back({"CUDA (all layers)", "cuda", 99});
#endif
    
#ifdef GGML_USE_METAL
    configs.push_back({"Metal (all layers)", "metal", 99});
#endif
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "RUNNING BENCHMARK" << std::endl;
    std::cout << "========================================\n" << std::endl;
    std::cout << "Model: " << model_path << std::endl;
    std::cout << "Prompt: " << prompt << std::endl;
    std::cout << "Predict tokens: " << n_predict << std::endl;
    std::cout << "Configurations to test: " << configs.size() << std::endl;
    
    for (const auto& cfg : configs)
    {
        std::cout << "\n--- Testing: " << cfg.name << " ---" << std::endl;
        auto result = runConfig(model_path, prompt, cfg.backend, cfg.gpu_layers, n_predict);
        results.push_back(result);
        
        if (result.success)
        {
            std::cout << "\t- Generation speed: " << std::fixed << std::setprecision(2) 
                      << result.generation_tps << " t/s" << std::endl;
            std::cout << "\t- TTFT: " << result.ttft_ms << " ms" << std::endl;
        }
        else
        {
            std::cout << "\t- FAILED: " << result.error_msg << std::endl;
        }
    }
    
    return results;
}

BenchmarkResult Benchmark::runConfig(
    const std::string& model_path,
    const std::string& prompt,
    const std::string& backend,
    int gpu_layers,
    int n_predict,
    int n_threads)
{
    
    BenchmarkResult result;
    result.config_name = backend + " (layers=" + std::to_string(gpu_layers) + ")";
    result.backend = backend;
    result.gpu_layers = gpu_layers;
    result.success = false;
    
    // Backend availability check:
    if (!InferenceRunner::isBackendAvailable(backend))
    {
        result.error_msg = "Backend not available";
        return result;
    }
    
    try
    {
        InferenceConfig config;
        config.model_path = model_path;
        config.backend = backend;
        config.n_gpu_layers = gpu_layers;
        config.n_threads = n_threads;
        config.n_predict = n_predict;
        config.temperature = 0.7f;
        
        InferenceRunner runner(config);
        
        auto start_total = std::chrono::high_resolution_clock::now();
        auto metrics = runner.runInference(prompt);
        auto end_total = std::chrono::high_resolution_clock::now();
        
        result.prefill_tps = metrics.prefill_tps;
        result.generation_tps = metrics.generation_tps;
        result.ttft_ms = metrics.ttft_ms;
        result.total_time_ms = std::chrono::duration<double, std::milli>(end_total - start_total).count();
        result.peak_memory_mb = metrics.peak_memory_mb;
        result.success = true;
        
    }
    catch (const std::exception& e)
    {
        result.error_msg = e.what();
    }
    
    return result;
}

void Benchmark::printResults(const std::vector<BenchmarkResult>& results)
{
    std::cout << "\n========================================" << std::endl;
    std::cout << "BENCHMARK RESULTS" << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    std::cout << std::left 
              << std::setw(25) << "Configuration"
              << std::setw(15) << "Gen speed (t/s)"
              << std::setw(12) << "TTFT (ms)"
              << std::setw(12) << "Prefill (t/s)"
              << std::setw(12) << "Memory (MB)"
              << std::endl;
    std::cout << std::string(75, '-') << std::endl;
    
    for (const auto& r : results)
    {
        if (r.success) {
            std::cout << std::left
                      << std::setw(25) << r.config_name
                      << std::setw(15) << std::fixed << std::setprecision(2) << r.generation_tps
                      << std::setw(12) << std::fixed << std::setprecision(0) << r.ttft_ms
                      << std::setw(12) << std::fixed << std::setprecision(1) << r.prefill_tps
                      << std::setw(12) << r.peak_memory_mb
                      << std::endl;
        }
        else
        {
            std::cout << std::left
                      << std::setw(25) << r.config_name
                      << "FAILED: " << r.error_msg
                      << std::endl;
        }
    }
}

void Benchmark::exportToCSV(const std::vector<BenchmarkResult>& results, 
                            const std::string& filename)
{
    std::ofstream file(filename);
    if (!file.is_open())
    {
        std::cerr << "Failed to open " << filename << std::endl;
        return;
    }
    
    file << "Configuration,Backend,GPU Layers,Gen Speed (t/s),TTFT (ms),"
         << "Prefill Speed (t/s),Memory (MB),Success,Error\n";
    
    for (const auto& r : results)
    {
        file << "\"" << r.config_name << "\","
             << r.backend << ","
             << r.gpu_layers << ","
             << (r.success ? std::to_string(r.generation_tps) : "N/A") << ","
             << (r.success ? std::to_string(r.ttft_ms) : "N/A") << ","
             << (r.success ? std::to_string(r.prefill_tps) : "N/A") << ","
             << (r.success ? std::to_string(r.peak_memory_mb) : "N/A") << ","
             << (r.success ? "TRUE" : "FALSE") << ","
             << "\"" << r.error_msg << "\"\n";
    }
    
    std::cout << "Results exported to " << filename << std::endl;
}