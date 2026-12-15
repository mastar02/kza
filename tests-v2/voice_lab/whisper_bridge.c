/* Minimal CPU-only adapter for the optional whisper.cpp benchmark (v1.9.6).
 * One process per model, no history, no global transcription buffers. */
#include "whisper.h"
#include <stddef.h>
#include <string.h>

struct whisper_context *lab_open(const char *path) {
    struct whisper_context_params params = whisper_context_default_params();
    params.use_gpu = false;
    return whisper_init_from_file_with_params(path, params);
}

int lab_decode(struct whisper_context *ctx, const float *pcm, int size, int threads,
               char *output, size_t capacity) {
    if (!ctx || !pcm || !output || !capacity || size < 1 || threads < 1 || threads > 4)
        return -1;
    struct whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    params.n_threads = threads;
    params.beam_search.beam_size = 5;
    params.language = "es";
    params.no_context = true;
    params.no_timestamps = true;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.temperature = 0;
    params.temperature_inc = 0;
    if (whisper_full(ctx, params, pcm, size)) return -1;
    size_t used = 0;
    int segments = whisper_full_n_segments(ctx);
    for (int i = 0; i < segments; ++i) {
        const char *text = whisper_full_get_segment_text(ctx, i);
        if (!text) return -1;
        size_t n = strlen(text);
        if (n >= capacity - used) return -1;
        memcpy(output + used, text, n);
        used += n;
    }
    output[used] = '\0';
    return 0;
}

void lab_free(struct whisper_context *ctx) {
    if (ctx) whisper_free(ctx);
}
