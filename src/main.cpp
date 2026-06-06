// @author Stanislav Talanov (oldscripter@gmail.com)

#include "inference_runner.h"
#include "benchmark.h"

#include <iostream>
#include <iomanip>
#include <string>
#include <cstring>

void printUsage(const char* programName)
{
    std::cout << "Usage: " << programName << " [options]\n"
              << "\nOptions:\n"
              << "  --model <path>      Path to GGUF model file (required)\n"
              << "  --prompt <text>     Input prompt (default: 'What is artificial intelligence?')\n"
              << "  --backend <type>    Backend: cpu, cuda, metal (default: cpu)\n"
              << "  --gpu-layers <N>    Number of layers to offload to GPU (default: 0)\n"
              << "  --threads <N>       Number of CPU threads (default: 4)\n"
              << "  --predict <N>       Number of tokens to generate (default: 256)\n"
              << "  --temp <float>      Temperature (default: 0.7)\n"
              << "  --top-k <N>         Top-K sampling (default: 40)\n"
              << "  --top-p <float>     Top-P sampling (default: 0.95)\n"
              << "  --seed <N>          Random seed (default: 1234)\n"
              << "  --help, -h          Show this help message\n"
              << "\nExamples:\n"
              << "  " << programName << " --model model.gguf --prompt 'Hello' --backend cpu\n"
              << "  " << programName << " --model model.gguf --backend cuda --gpu-layers 99\n";
}

std::string getArgValue(int argc, char* argv[], const std::string& option, const std::string& defaultValue = "")
{
    for (int i = 1; i < argc - 1; ++i) {
        if (strcmp(argv[i], option.c_str()) == 0) {
            return argv[i + 1];
        }
    }
    return defaultValue;
}

bool hasArg(int argc, char* argv[], const std::string& option)
{
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], option.c_str()) == 0) {
            return true;
        }
    }
    return false;
}

int getIntArg(int argc, char* argv[], const std::string& option, int defaultValue)
{
    std::string value = getArgValue(argc, argv, option, "");
    if (value.empty()) return defaultValue;
    return std::stoi(value);
}

float getFloatArg(int argc, char* argv[], const std::string& option, float defaultValue)
{
    std::string value = getArgValue(argc, argv, option, "");
    if (value.empty()) return defaultValue;
    return std::stof(value);
}

int main(int argc, char* argv[])
{
    std::cout << "LLAMA_INFERENCE_HARNESS\n";
    // Help
    if (hasArg(argc, argv, "--help") || hasArg(argc, argv, "-h"))
    {
        printUsage(argv[0]);
        return 0;
    }

    // Benchmark test
    if (hasArg(argc, argv, "--benchmark"))
    {
        std::string modelPath = getArgValue(argc, argv, "--model");
        if (modelPath.empty()) {
            std::cerr << "[ERROR] '--model' required for benchmark\n";
            return 1;
        }
        std::string prompt = getArgValue(argc, argv, "--prompt", "What is the capital of France?");
        int n_predict = getIntArg(argc, argv, "--predict", 128);
        
        auto results = Benchmark::runAllConfigs(modelPath, prompt, n_predict);
        Benchmark::printResults(results);
        Benchmark::exportToCSV(results, "benchmark_results.csv");
        return 0;
    }
    
    std::string modelPath = getArgValue(argc, argv, "--model");
    if (modelPath.empty())
    {
        std::cerr << "[ERROR] '--model' parameter is required\n\n";
        printUsage(argv[0]);
        return 1;
    }
    
    InferenceConfig config;
    config.model_path = modelPath;
    config.backend = getArgValue(argc, argv, "--backend", "cpu");
    config.n_gpu_layers = getIntArg(argc, argv, "--gpu-layers", 0);
    config.n_threads = getIntArg(argc, argv, "--threads", 4);
    config.n_predict = getIntArg(argc, argv, "--predict", 256);
    config.temperature = getFloatArg(argc, argv, "--temp", 0.7f);
    config.top_k = getIntArg(argc, argv, "--top-k", 40);
    config.top_p = getFloatArg(argc, argv, "--top-p", 0.95f);
    config.seed = getIntArg(argc, argv, "--seed", 1234);
    
    std::string prompt = getArgValue(argc, argv, "--prompt", "What is artificial intelligence?");
    
    std::cout << "\n === Starting inference with:\n";
    std::cout << "\t- Model: " << config.model_path << "\n";
    std::cout << "\t- Prompt: " << prompt << "\n";
    std::cout << "\t- Backend: " << config.backend << "\n";
    std::cout << "\t- GPU layers: " << config.n_gpu_layers << "\n";
    std::cout << "\t- Threads: " << config.n_threads << "\n";
    std::cout << "\t- Predict: " << config.n_predict << "\n\n";
    
    // Backend check:
    if (!InferenceRunner::isBackendAvailable(config.backend)) 
    {
        std::cerr << "[ERROR] Backend '" << config.backend << "' is not available\n";
        std::cerr << "[INFO] Available backends: cpu";
#ifdef GGML_USE_CUDA
        std::cerr << ", cuda";
#endif
#ifdef GGML_USE_METAL
        std::cerr << ", metal";
#endif
        std::cerr << "\n";
        return 1;
    }
    
    try 
    {
        InferenceRunner runner(config);
        auto metrics = runner.runInference(prompt);
        
        // Results printing:
        std::cout << "\n === METRICS:\n";
        std::cout << "\t- Prefill time: " << std::fixed << std::setprecision(2) << metrics.prefill_ms << " ms\n";
        std::cout << "\t- Prefill speed: " << std::setprecision(1) << metrics.prefill_tps << " t/s\n";
        std::cout << "\t- Time to first token (TTFT): " << metrics.ttft_ms << " ms\n";
        std::cout << "\t- Generation time: " << metrics.generation_ms << " ms\n";
        std::cout << "\t- Generation speed: " << metrics.generation_tps << " t/s\n";
        std::cout << "\t- Peak memory delta: " << metrics.peak_memory_mb << " MB\n";
        std::cout << "\t- Total tokens: " << metrics.n_total_tokens << "\n";
        
        std::cout << "\nGenerated text:\n" << metrics.generated_text << "\n\n";
    } 
    catch (const std::exception& e)
    {
        std::cerr << "[ERROR] exception occured: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}