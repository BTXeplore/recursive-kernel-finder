// Single-device prefill probe for the patched b12774 tree. Linux, one inference thread.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int rkf_set_mode(int);
using Clock = std::chrono::steady_clock;

struct Trial {
    int hits = 0;
    double prefill = 0, ttft = 0;
    std::vector<llama_token> tokens;
    std::vector<float> logits;
};

static Trial run(llama_context *ctx, std::vector<llama_token> &prompt, int vocab, int mode, int steps) {
    Trial result;
    result.tokens.reserve(steps);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    rkf_set_mode(mode);
    auto batch = llama_batch_get_one(prompt.data(), int(prompt.size()));
    auto start = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    for (int i = 0; i < steps; ++i) {
        if (llama_decode(ctx, batch) != 0) throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
        float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw std::runtime_error("missing logits");
        if (!i) result.prefill = elapsed();
        result.tokens.push_back(int(std::max_element(logits, logits + vocab) - logits));
        if (!i) {
            result.ttft = elapsed();
            result.hits = rkf_set_mode(0); // compare native decoding from the resulting KV state
            if (!result.hits) throw std::runtime_error("no eligible Gemma prefill boundaries");
            result.logits.assign(logits, logits + vocab);
        }
        if (!std::all_of(logits, logits + vocab, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite logits");
        batch = llama_batch_get_one(&result.tokens.back(), 1);
    }
    return result;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2; // model, number of layers on GPU, number of balanced cycles
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    const int layers = std::stoi(argv[2]), cycles = std::stoi(argv[3]);
    if (cycles < 1) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = layers;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const auto *vocab = llama_model_get_vocab(model);
    const int count = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 768;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    const char *texts[] = {
        "A signal is sampled once per second. Explain how the sample rate affects the estimate. ",
        "The train stopped at a mountain station. Write a short account of the journey. ",
        "In a matrix product, each output entry is a dot product. Give a numerical example. "
    };
    for (int n : {128, 724}) {
        int prompt_id = 0;
        for (const char *text : texts) {
            std::string s;
            for (int i = 0; i < 96; ++i) s += text;
            std::vector<llama_token> prompt(s.size() + 128);
            if (llama_tokenize(vocab, s.c_str(), int(s.size()), prompt.data(), int(prompt.size()), true, true) < n)
                return 5;
            prompt.resize(n);
            // Retain an independent native self-repeat for logit and token comparisons.
            const Trial control = run(ctx, prompt, count, 0, 16);
            run(ctx, prompt, count, 1, 1);
            run(ctx, prompt, count, 2, 1);
            int round = 0;
            for (int cycle = 0; cycle < cycles; ++cycle) {
                std::array<int, 3> order = {0, 1, 2};
                do {
                    for (int mode : order) {
                        auto t = run(ctx, prompt, count, mode, round == 0 ? 16 : 1);
                        if (t.hits != control.hits) return 6;
                        double max_diff = 0;
                        for (int i = 0; i < count; ++i)
                            max_diff = std::max(max_diff, std::abs(double(t.logits[i]) - control.logits[i]));
                        bool same = std::equal(t.tokens.begin(), t.tokens.end(), control.tokens.begin());
                        std::printf("{\"rows\":%d,\"prompt\":%d,\"round\":%d,\"mode\":%d,"
                                    "\"gpu_layers\":%d,\"hits\":%d,\"prefill_ms\":%.6f,\"ttft_ms\":%.6f,"
                                    "\"max_abs_logit\":%.9g,\"match\":%s,\"tokens\":[",
                                    n, prompt_id, round, mode, layers, t.hits, t.prefill, t.ttft,
                                    max_diff, same ? "true" : "false");
                        for (size_t i = 0; i < t.tokens.size(); ++i)
                            std::printf("%s%d", i ? "," : "", t.tokens[i]);
                        std::puts("]}");
                        std::fflush(stdout);
                    }
                    ++round;
                } while (std::next_permutation(order.begin(), order.end()));
            }
            ++prompt_id;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
