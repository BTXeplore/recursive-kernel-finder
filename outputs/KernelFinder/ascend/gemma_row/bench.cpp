// FP32 Gemma row probe for CANN 8.5. Uses logical device 0 in a one-device process.
#include "acl/acl.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_add_rms_norm.h"
#include "aclnnop/aclnn_rms_norm.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "plans.inc"
extern "C" void launch_rkf(float *, float *, float *, float *, float *, float *, int, aclrtStream);

#define CHECK(call) do { const auto rc = (call); if (rc) { \
    std::fprintf(stderr, "line %d, status %d: %s\n", __LINE__, int(rc), #call); std::exit(2); } } while (0)
constexpr int width = 3840, rounds = 31;
constexpr double eps = 1e-6;
constexpr uint64_t capacity = 64u << 20;
using Vec = std::vector<float>;

struct Tensor {
    float *ptr = nullptr;
    aclTensor *desc = nullptr;
    size_t count;
    Tensor(int rows, int cols) : count(size_t(std::max(rows, 1)) * cols) {
        CHECK(aclrtMalloc((void **)&ptr, count * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
        int64_t dims[2] = {rows, cols}, strides[2] = {cols, 1};
        const int i = rows ? 0 : 1;
        desc = aclCreateTensor(dims+i, 2-i, ACL_FLOAT, strides+i, 0, ACL_FORMAT_ND, dims+i, 2-i, ptr);
        if (!desc) std::exit(3);
    }
    void upload(const Vec &data) {
        if (count != data.size()) std::exit(4);
        CHECK(aclrtMemcpy(ptr, count*4, data.data(), count*4, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    Vec read() {
        Vec result(count);
        CHECK(aclrtMemcpy(result.data(), count*4, ptr, count*4, ACL_MEMCPY_DEVICE_TO_HOST));
        return result;
    }
    ~Tensor() { aclDestroyTensor(desc); aclrtFree(ptr); }
};

void check_output(float actual, double expected, double &err) {
    double d = std::abs(actual - expected);
    if (!std::isfinite(actual) || d > 2e-5 + 1e-4 * std::abs(expected)) {
        std::fprintf(stderr, "FP64 parity failed %.9g vs %.9g\n", actual, expected);
        std::exit(5);
    }
    err = std::max(err, d);
}

void benchmark(int rows, aclrtStream stream, bool audit) {
    const int inner = audit ? 1 : 8;
    const std::vector<int> seeds = audit ? std::vector<int>{7013, 9011}
                                         : std::vector<int>{1009, 3011, 5011};
    Tensor x(rows,width), skip(rows,width), w1(0,width), w2(0,width);
    Tensor u(rows,width), r(rows,width), y(rows,width), s(rows,1), t(rows,1);
    void *workspace = nullptr;
    CHECK(aclrtMalloc(&workspace, capacity, ACL_MEM_MALLOC_HUGE_FIRST));
    float one = 1.f;
    auto *alpha = aclCreateScalar(&one, ACL_FLOAT);
    if (!alpha) std::exit(6);
    auto launch = [&](int arm) {
        for (int op : plans[arm]) {
            uint64_t bytes = 0;
            aclOpExecutor *exec = nullptr;
            if (op == FUSED) {
                launch_rkf(x.ptr, skip.ptr, w1.ptr, w2.ptr, r.ptr, y.ptr, rows, stream);
            } else if (op == ADD) {
                CHECK(aclnnAddGetWorkspaceSize(u.desc, skip.desc, alpha, r.desc, &bytes, &exec));
                if (bytes > capacity) std::exit(7);
                CHECK(aclnnAdd(workspace, bytes, exec, stream));
            } else if (op == ADD_RMS) {
                CHECK(aclnnAddRmsNormGetWorkspaceSize(u.desc, skip.desc, w2.desc, eps, y.desc,
                                                       t.desc, r.desc, &bytes, &exec));
                if (bytes > capacity) std::exit(7);
                CHECK(aclnnAddRmsNorm(workspace, bytes, exec, stream));
            } else if (op == RMS_1 || op == RMS_2) {
                const bool first = op == RMS_1;
                CHECK(aclnnRmsNormGetWorkspaceSize(first ? x.desc : r.desc, first ? w1.desc : w2.desc,
                    eps, first ? u.desc : y.desc, first ? s.desc : t.desc, &bytes, &exec));
                if (bytes > capacity) std::exit(7);
                CHECK(aclnnRmsNorm(workspace, bytes, exec, stream));
            } else std::exit(8);
        }
    };

    std::array<aclmdlRI, arms> graphs{};
    aclrtEvent start, stop;
    CHECK(aclrtCreateEventWithFlag(&start, ACL_EVENT_TIME_LINE));
    CHECK(aclrtCreateEventWithFlag(&stop, ACL_EVENT_TIME_LINE));
    for (int seed : seeds) {
        std::mt19937 rng(seed);
        auto input = [&](Tensor &buf, bool weights) {
            Vec v(buf.count);
            for (size_t i = 0; i < buf.count; ++i) {
                float a = float(rng() >> 8) / 16777216.f;
                v[i] = weights ? a + .25f : (2*a - 1) * (i < width ? .001f : 1.f);
            }
            buf.upload(v);
            return v;
        };
        auto a = input(x, false), b = input(skip, false), c = input(w1, true), d = input(w2, true);
        std::array<double, arms> err_r{}, err_y{};
        for (int arm = 0; arm < arms; ++arm) {
            if (seed == seeds.front()) {
                launch(arm);
                CHECK(aclrtSynchronizeStream(stream));
                CHECK(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
                for (int j=0; j<inner; ++j) launch(arm);
                CHECK(aclmdlRICaptureEnd(stream, &graphs[arm]));
            }
            for (auto *out : {&u, &s, &t, &r, &y})
                CHECK(aclrtMemset(out->ptr, out->count*4, 0xff, out->count*4));
            CHECK(aclmdlRIExecuteAsync(graphs[arm], stream));
            CHECK(aclrtSynchronizeStream(stream));
            if (a != x.read() || b != skip.read() || c != w1.read() || d != w2.read()) std::exit(9);
            auto residual = r.read(), normalized = y.read();
            for (int row=0; row<rows; ++row) {
                std::array<double, width> ref;
                int i = row*width;
                double sum = 0;
                for (int j=0; j<width; ++j) sum += double(a[i+j])*a[i+j];
                double scale = 1 / std::sqrt(sum/width + eps);
                sum = 0;
                for (int j=0; j<width; ++j) {
                    ref[j] = a[i+j]*scale*c[j]+b[i+j];
                    check_output(residual[i+j], ref[j], err_r[arm]);
                    sum += ref[j]*ref[j];
                }
                scale = 1 / std::sqrt(sum/width + eps);
                for (int j=0; j<width; ++j)
                    check_output(normalized[i+j], ref[j]*scale*d[j], err_y[arm]);
            }
        }
        std::array<int, arms> order{};
        for (int i=0; i<arms; ++i) order[i]=i;
        std::array<std::vector<double>, arms> samples;
        for (int round=-4; round<rounds; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int arm : order) {
                CHECK(aclmdlRIExecuteAsync(graphs[arm], stream));
                CHECK(aclrtRecordEvent(start, stream));
                CHECK(aclmdlRIExecuteAsync(graphs[arm], stream));
                CHECK(aclrtRecordEvent(stop, stream));
                CHECK(aclrtSynchronizeEvent(stop));
                float ms = 0;
                CHECK(aclrtEventElapsedTime(&ms, start, stop));
                if (!(ms > 0) || !std::isfinite(ms)) std::exit(10);
                if (round >= 0) samples[arm].push_back(ms * 1000.0 / inner);
            }
        }
        for (int arm=0; arm<arms; ++arm) {
            std::printf("{\"device\":\"%s\",\"rows\":%d,\"seed\":%d,\"inner\":%d,\"plan\":\"%s\","
                        "\"max_abs_r\":%.10g,\"max_abs_y\":%.10g,\"samples_us\":[",
                        aclrtGetSocName(), rows, seed, inner, names[arm], err_r[arm], err_y[arm]);
            for (int i=0; i<rounds; ++i) std::printf("%s%.9g", i ? "," : "", samples[arm][i]);
            std::puts("]}");
            std::fflush(stdout);
        }
    }
    for (auto g : graphs) CHECK(aclmdlRIDestroy(g));
    CHECK(aclrtDestroyEvent(start));
    CHECK(aclrtDestroyEvent(stop));
    aclDestroyScalar(alpha);
    CHECK(aclrtFree(workspace));
}

int main(int argc, char **argv) {
    const bool audit = argc == 2 && std::strcmp(argv[1], "--audit") == 0;
    if (argc != 1 && !audit) return 12;
    CHECK(aclInit(nullptr));
    uint32_t n = 0;
    CHECK(aclrtGetDeviceCount(&n));
    if (n != 1) return 11;
    CHECK(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    for (int rows : {1, 128, 724}) benchmark(rows, stream, audit);
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
}
