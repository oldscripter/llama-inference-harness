// @author Stanislav Talanov (oldscripter@gmail.com)

#pragma once

#include "inference_runner.h"

#include <vector>
#include <string>

struct BenchmarkResult
{
    std::string config_name;
    std::string backend;
    int gpu_layers;
    double prefill_tps;     // tokens/sec
    double generation_tps;  // tokens/sec
    double ttft_ms;         // time of first token
    double total_time_ms;
    size_t peak_memory_mb;
    bool success;
    std::string error_msg;
};

class Benchmark
{
public:
    // Test run of all configurations
    static std::vector<BenchmarkResult> runAllConfigs(
        const std::string& model_path,
        const std::string& prompt,
        int n_predict = 128
    );
    
    // Test run of certain configuration
    static BenchmarkResult runConfig(
        const std::string& model_path,
        const std::string& prompt,
        const std::string& backend,
        int gpu_layers,
        int n_predict = 128,
        int n_threads = 4
    );
    
    // Print results
    static void printResults(const std::vector<BenchmarkResult>& results);
    
    // Results to .csv
    static void exportToCSV(const std::vector<BenchmarkResult>& results, 
                            const std::string& filename);
};