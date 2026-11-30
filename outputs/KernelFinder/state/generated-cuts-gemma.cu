
__device__ float row_sum(float v) {
    __shared__ float scratch[256];
    unsigned lane = threadIdx.x;
    scratch[lane] = v;
    __syncthreads();
    for (unsigned span = 256 / 2; span; span /= 2) {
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
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    if (threadIdx.x == 0) p1[(0LL * 724 + row)] = v0;
}
extern "C" __global__ void stage_0_2(const float* p0, const float* p1, float* p2) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * v0) * p1[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p2[((0LL * 724 + row) * 3840 + j)] = v1[k];
}
extern "C" __global__ void stage_0_3(const float* p0, const float* p1, const float* p2, float* p3) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * v0) * p1[(0LL * 3840 + j)]);
    float v2[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v2[k] = (v1[k] + p2[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p3[((0LL * 724 + row) * 3840 + j)] = v2[k];
}
extern "C" __global__ void stage_0_4(const float* p0, const float* p1, const float* p2, float* p3, float* p4) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * v0) * p1[(0LL * 3840 + j)]);
    float v2[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v2[k] = (v1[k] + p2[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p3[((0LL * 724 + row) * 3840 + j)] = v2[k];
    float sum1 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum1 += (v2[k] * v2[k]);
    sum1 = row_sum(sum1);
    const float v3 = rsqrtf(((sum1 / 3840.0f) + 9.99999999999999955e-07f));
    if (threadIdx.x == 0) p4[(0LL * 724 + row)] = v3;
}
extern "C" __global__ void stage_0_5(const float* p0, const float* p1, const float* p2, const float* p3, float* p4, float* p5) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * v0) * p1[(0LL * 3840 + j)]);
    float v2[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v2[k] = (v1[k] + p2[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p4[((0LL * 724 + row) * 3840 + j)] = v2[k];
    float sum1 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum1 += (v2[k] * v2[k]);
    sum1 = row_sum(sum1);
    const float v3 = rsqrtf(((sum1 / 3840.0f) + 9.99999999999999955e-07f));
    float v4[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v4[k] = ((v2[k] * v3) * p3[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p5[((0LL * 724 + row) * 3840 + j)] = v4[k];
}
extern "C" __global__ void stage_1_2(const float* p0, const float* p1, const float* p2, float* p3) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * p1[(0LL * 724 + row)]) * p2[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p3[((0LL * 724 + row) * 3840 + j)] = v0[k];
}
extern "C" __global__ void stage_1_3(const float* p0, const float* p1, const float* p2, const float* p3, float* p4) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * p1[(0LL * 724 + row)]) * p2[(0LL * 3840 + j)]);
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = (v0[k] + p3[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p4[((0LL * 724 + row) * 3840 + j)] = v1[k];
}
extern "C" __global__ void stage_1_4(const float* p0, const float* p1, const float* p2, const float* p3, float* p4, float* p5) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * p1[(0LL * 724 + row)]) * p2[(0LL * 3840 + j)]);
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = (v0[k] + p3[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p4[((0LL * 724 + row) * 3840 + j)] = v1[k];
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (v1[k] * v1[k]);
    sum0 = row_sum(sum0);
    const float v2 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    if (threadIdx.x == 0) p5[(0LL * 724 + row)] = v2;
}
extern "C" __global__ void stage_1_5(const float* p0, const float* p1, const float* p2, const float* p3, const float* p4, float* p5, float* p6) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * p1[(0LL * 724 + row)]) * p2[(0LL * 3840 + j)]);
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = (v0[k] + p3[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p5[((0LL * 724 + row) * 3840 + j)] = v1[k];
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (v1[k] * v1[k]);
    sum0 = row_sum(sum0);
    const float v2 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v3[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v3[k] = ((v1[k] * v2) * p4[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p6[((0LL * 724 + row) * 3840 + j)] = v3[k];
}
extern "C" __global__ void stage_2_3(const float* p0, const float* p1, float* p2) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = (p0[((0LL * 724 + row) * 3840 + j)] + p1[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p2[((0LL * 724 + row) * 3840 + j)] = v0[k];
}
extern "C" __global__ void stage_2_4(const float* p0, const float* p1, float* p2, float* p3) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = (p0[((0LL * 724 + row) * 3840 + j)] + p1[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p2[((0LL * 724 + row) * 3840 + j)] = v0[k];
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (v0[k] * v0[k]);
    sum0 = row_sum(sum0);
    const float v1 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    if (threadIdx.x == 0) p3[(0LL * 724 + row)] = v1;
}
extern "C" __global__ void stage_2_5(const float* p0, const float* p1, const float* p2, float* p3, float* p4) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = (p0[((0LL * 724 + row) * 3840 + j)] + p1[((0LL * 724 + row) * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p3[((0LL * 724 + row) * 3840 + j)] = v0[k];
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (v0[k] * v0[k]);
    sum0 = row_sum(sum0);
    const float v1 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v2[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v2[k] = ((v0[k] * v1) * p2[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p4[((0LL * 724 + row) * 3840 + j)] = v2[k];
}
extern "C" __global__ void stage_3_4(const float* p0, float* p1) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    if (threadIdx.x == 0) p1[(0LL * 724 + row)] = v0;
}
extern "C" __global__ void stage_3_5(const float* p0, const float* p1, float* p2) {
    const int row = blockIdx.x;
    float sum0 = 0.0f;
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) sum0 += (p0[((0LL * 724 + row) * 3840 + j)] * p0[((0LL * 724 + row) * 3840 + j)]);
    sum0 = row_sum(sum0);
    const float v0 = rsqrtf(((sum0 / 3840.0f) + 9.99999999999999955e-07f));
    float v1[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v1[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * v0) * p1[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p2[((0LL * 724 + row) * 3840 + j)] = v1[k];
}
extern "C" __global__ void stage_4_5(const float* p0, const float* p1, const float* p2, float* p3) {
    const int row = blockIdx.x;
    float v0[15];
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) v0[k] = ((p0[((0LL * 724 + row) * 3840 + j)] * p1[(0LL * 724 + row)]) * p2[(0LL * 3840 + j)]);
    for (int k = 0, j = threadIdx.x; k < 15 && j < 3840; ++k, j += 256) p3[((0LL * 724 + row) * 3840 + j)] = v0[k];
}
