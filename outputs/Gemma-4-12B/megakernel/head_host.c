/* Small adapter for the public llama.cpp b12774 and ggml C APIs.
 * Mode 0 returns native logits. Mode 1 returns the final normalized hidden
 * state via LAST pooling, which omits the native language-model head.
 */
#include <stdint.h>
#include "llama.h"

#define EXPORT __declspec(dllexport)
static struct llama_model *model;
static struct llama_context *context;
static const struct llama_vocab *vocab;
static int context_mode;

EXPORT int head_open(const char *weights, const char *runtime) {
    ggml_backend_load_all_from_path(runtime);
    llama_backend_init();
    struct llama_model_params cfg = llama_model_default_params();
    cfg.n_gpu_layers = 999;
    model = llama_model_load_from_file(weights, cfg);
    if (!model) return -1;
    vocab = llama_model_get_vocab(model);
    return llama_model_n_embd(model);
}

EXPORT int head_context(int use_custom) {
    if (context) llama_free(context);
    context = NULL;
    struct llama_context_params cfg = llama_context_default_params();
    cfg.n_ctx = 8192;
    cfg.n_batch = 512;
    cfg.n_ubatch = 256;
    cfg.n_threads = 8;
    cfg.n_threads_batch = 8;
    cfg.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    context_mode = use_custom;
    cfg.embeddings = use_custom != 0;
    cfg.pooling_type = use_custom == 1 ? LLAMA_POOLING_TYPE_LAST : LLAMA_POOLING_TYPE_NONE;
    context = llama_init_from_model(model, cfg);
    return context ? 0 : -1;
}

EXPORT void head_reset(void) {
    llama_memory_clear(llama_get_memory(context), false);
}

EXPORT void head_set_embeddings(int enabled) { llama_set_embeddings(context, enabled != 0); }

EXPORT int head_tokenize(const char *text, int bytes, int32_t *out, int cap, int bos) {
    return llama_tokenize(vocab, text, bytes, out, cap, bos != 0, true);
}

EXPORT int head_piece(int token, char *out, int cap) {
    return llama_token_to_piece(vocab, token, out, cap, 0, true);
}

EXPORT int head_is_end(int token) { return llama_vocab_is_eog(vocab, token); }

EXPORT int head_decode(int32_t *tokens, int count) {
    return llama_decode(context, llama_batch_get_one(tokens, count));
}

EXPORT float *head_hidden(void) {
    return context_mode == 1 ? llama_get_embeddings_seq(context, 0) : llama_get_embeddings_ith(context, -1);
}
EXPORT float *head_logits(void) { return llama_get_logits_ith(context, -1); }

EXPORT void head_close(void) {
    if (context) llama_free(context);
    if (model) llama_model_free(model);
    llama_backend_free();
    context = NULL;
    model = NULL;
    vocab = NULL;
}
