// Gemma 4 12B greedy output head. Each block quantizes the 3,840-element
// hidden state, then persistent warps score a disjoint series of vocab rows.
// The last block reduces the block winners without a spinning grid barrier.
constexpr int H = 3840;
constexpr int V = 262144;
constexpr int Q6_BYTES = 210;
constexpr int ROW_BYTES = (H / 256) * Q6_BYTES;

__device__ float from_half(unsigned short value) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
    return result;
}

__device__ float round_half(float value) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return from_half(result);
}

// Repack signed Q6 values exactly as int8 and combine the original superblock
// and 16-element group scales. This optional one-off layout costs extra VRAM.
extern "C" __global__ void pack_head(const unsigned char *raw, int *words, float *scales) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (V * (H/4))) return;
    int element = (i % 64) * 4;
    const unsigned char *q = raw + (unsigned long long)(i / 64) * Q6_BYTES;
    int half = element / 128, quadrant = (element % 128) / 32;
    unsigned packed = 0;
    for (int j = 0; j < 4; ++j) {
        int l = (element % 32) + j;
        int lo = q[half * 64 + (quadrant % 2) * 32 + l];
        int hi = q[128 + half * 32 + l];
        int code = ((lo >> (4 * (quadrant / 2))) & 15) | (((hi >> (2 * quadrant)) & 3) << 4);
        packed |= (unsigned)((code - 32) & 255) << (j * 8);
    }
    words[i] = (int)packed;
    if ((i % 4) == 0) {
        float d = from_half(*(const unsigned short *)(q + 208));
        scales[i / 4] = d * ((const signed char *)(q + 192))[element / 16];
    }
}

__device__ bool is_better(float score, int id, float current, int current_id) {
    return score > current || (score == current && id < current_id);
}

__device__ void warp_best(float &score, int &id) {
    for (int shift = 16; shift; shift >>= 1) {
        float s = __shfl_down_sync(0xffffffff, score, shift);
        int k = __shfl_down_sync(0xffffffff, id, shift);
        if (is_better(s, k, score, id)) { score = s; id = k; }
    }
}

extern "C" __global__ void greedy_head(
        const float *x, const unsigned char *raw, const int *weights, const float *scales,
        int expanded, float cap, float *block_scores, int *block_ids, unsigned *completed,
        int *answer, float *audit_logits, int audit) {
    __shared__ int activation_words[H/4];
    __shared__ float activation_scales[H/32];
    __shared__ float warp_scores[32];
    __shared__ int warp_ids[32], last;
    signed char *activation = (signed char *)activation_words;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int warps = blockDim.x / 32;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = x[i], amax = fabsf(v);
        for (int mask = 16; mask; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
        float d = amax / 127.0f;
        activation[i] = d == 0.0f ? 0 : (signed char)roundf(v / d);
        if (lane == 0) activation_scales[i / 32] = round_half(d);
    }
    __syncthreads();

    float best = -3.4028234e38f;
    int best_id = V;
    for (int row = blockIdx.x * warps + warp; row < V; row += gridDim.x * warps) {
        float dot = 0.0f;
        if (expanded) {
            const int *w = weights + (unsigned long long)row * (H / 4);
            const float *s = scales + (unsigned long long)row * (H / 16);
            for (int j = lane; j < H / 4; j += 32) {
                int sub = __dp4a(w[j], activation_words[j], 0);
                dot = fmaf((float)sub, s[j/4] * activation_scales[j/8], dot);
            }
        } else {
            const unsigned char *q = raw + (unsigned long long)row * ROW_BYTES;
            for (int b = 0; b < H / 256; ++b, q += Q6_BYTES) {
                float d = from_half(*(const unsigned short *)(q + 208));
                const signed char *s = (const signed char *)(q + 192);
                float part = 0.0f;
                for (int half = 0; half < 2; ++half) {
                    int hi = q[128 + half * 32 + lane];
                    for (int k = 0; k < 4; ++k) {
                        int lo = q[half*64 + (k%2)*32 + lane];
                        int code = ((lo >> (4*(k/2))) & 15) | (((hi >> (2*k)) & 3) << 4);
                        int group = b*8 + half*4 + k;
                        int value = (code-32) * s[half*8 + 2*k + lane/16] * activation[group*32+lane];
                        part = fmaf((float)value, activation_scales[group], part);
                    }
                }
                dot = fmaf(part, d, dot);
            }
        }
        for (int shift = 16; shift; shift >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, shift);
        if (lane == 0) {
            float score = cap * tanhf(dot / cap);
            if (audit) audit_logits[row] = score;
            if (is_better(score, row, best, best_id)) { best = score; best_id = row; }
        }
    }
    if (lane == 0) { warp_scores[warp] = best; warp_ids[warp] = best_id; }
    __syncthreads();
    if (warp == 0) {
        best = lane < warps ? warp_scores[lane] : -3.4028234e38f;
        best_id = lane < warps ? warp_ids[lane] : V;
        warp_best(best, best_id);
        if (lane == 0) {
            ((volatile float *)block_scores)[blockIdx.x] = best;
            ((volatile int *)block_ids)[blockIdx.x] = best_id;
            __threadfence();
            last = atomicInc(completed, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (last && warp == 0) {
        best = -3.4028234e38f; best_id = V;
        for (int k = lane; k < gridDim.x; k += 32) {
            float score = ((volatile float *)block_scores)[k];
            int id = ((volatile int *)block_ids)[k];
            if (is_better(score, id, best, best_id)) { best = score; best_id = id; }
        }
        warp_best(best, best_id);
        if (lane == 0) answer[0] = best_id;
    }
}
