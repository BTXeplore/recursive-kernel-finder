
__device__ float row_sum(float v) {
    __shared__ float scratch[64];
    unsigned lane = threadIdx.x;
    scratch[lane] = v;
    __syncthreads();
    for (unsigned span = 64 / 2; span; span /= 2) {
        if (lane < span) scratch[lane] += scratch[lane + span];
        __syncthreads();
    }
    v = scratch[0];
    __syncthreads();
    return v;
}
extern "C" __global__ void stage_0_1(const float* p0, float* p1) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) sum0 += p0[((0LL * 67 + j) * 13 + row)];
    sum0 = row_sum(sum0);
    const float v0 = (sum0 / 67.0f);
    if (threadIdx.x == 0) p1[(0LL * 13 + row)] = v0;
}
extern "C" __global__ void stage_0_2(const float* p0, float* p1) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) sum0 += p0[((0LL * 67 + j) * 13 + row)];
    sum0 = row_sum(sum0);
    const float v0 = (sum0 / 67.0f);
    float v1[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v1[k] = (p0[((0LL * 67 + j) * 13 + row)] - v0);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p1[((0LL * 13 + row) * 67 + j)] = v1[k];
}
extern "C" __global__ void stage_0_3(const float* p0, const float* p1, float* p2, float* p3) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) sum0 += p0[((0LL * 67 + j) * 13 + row)];
    sum0 = row_sum(sum0);
    const float v0 = (sum0 / 67.0f);
    float v1[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v1[k] = (p0[((0LL * 67 + j) * 13 + row)] - v0);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p2[((0LL * 13 + row) * 67 + j)] = v1[k];
    float v2[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v2[k] = (tanhf(v1[k]) * p1[(0LL * 67 + j)]);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p3[((0LL * 13 + row) * 67 + j)] = v2[k];
}
extern "C" __global__ void stage_1_2(const float* p0, const float* p1, float* p2) {
    const int row = blockIdx.x;
    float v0[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v0[k] = (p0[((0LL * 67 + j) * 13 + row)] - p1[(0LL * 13 + row)]);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p2[((0LL * 13 + row) * 67 + j)] = v0[k];
}
extern "C" __global__ void stage_1_3(const float* p0, const float* p1, const float* p2, float* p3, float* p4) {
    const int row = blockIdx.x;
    float v0[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v0[k] = (p0[((0LL * 67 + j) * 13 + row)] - p1[(0LL * 13 + row)]);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p3[((0LL * 13 + row) * 67 + j)] = v0[k];
    float v1[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v1[k] = (tanhf(v0[k]) * p2[(0LL * 67 + j)]);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p4[((0LL * 13 + row) * 67 + j)] = v1[k];
}
extern "C" __global__ void stage_2_3(const float* p0, const float* p1, float* p2) {
    const int row = blockIdx.x;
    float v0[2];
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) v0[k] = (tanhf(p0[((0LL * 13 + row) * 67 + j)]) * p1[(0LL * 67 + j)]);
    for (int k = 0, j = threadIdx.x; k < 2 && j < 67; ++k, j += 64) p2[((0LL * 13 + row) * 67 + j)] = v0[k];
}
