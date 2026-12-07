#pragma once
// C++17 reference executor for a plan emitted by finder.py mflashkv.
#include <mflashkv/batch.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(RKF_MFLASHKV_CUDA) && defined(RKF_MFLASHKV_ASCEND)
#error "Compile the CUDA and Ascend adapters in separate translation units (SDK dim3 declarations conflict)"
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#ifdef RKF_MFLASHKV_CUDA
#include <mflashkv/cuda.hpp>
#endif
#ifdef RKF_MFLASHKV_ASCEND
#include <mflashkv/ascend.hpp>
#endif

namespace rkf_mflashkv {
static_assert(mflashkv::kBlockBytes == 4096);
struct Copy {
    uint32_t slot, offset, length, reader;
    uint64_t destination;
};
struct Batch {
    uint32_t phase, rank;
    const uint64_t* blocks;
    uint32_t count;
    const Copy* copies;
    std::size_t copy_count;
};

// Borrowed on the device for this rank. pages covers capacity * 4096 registered
// bytes. requests and results have capacity elements, count and descriptor one.
struct Scratch {
    uint64_t namespace_blocks;
    uint32_t capacity, lkey;
    mflashkv::IoLinkDevice* link;
    uint8_t* pages;
    mflashkv::IoRequest* requests;
    uint32_t* count;
    mflashkv::IoStatus* results;
    mflashkv::IoBatch* descriptor;
};

inline void check(int code, const char* operation) {
    if (code != 0)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(code));
}

// The runtime copies are blocking. The owner retains the link and all its
// registrations through completion and performs upstream recovery on exceptions.
template<class Runtime>
void stage_pages(const Batch& batch, const Scratch& s, Runtime& runtime) {
    if (!batch.count || batch.count > s.capacity || !batch.blocks || !s.link || !s.pages ||
        !s.requests || !s.count || !s.results || !s.descriptor ||
        reinterpret_cast<std::uintptr_t>(s.results) % alignof(mflashkv::IoStatus))
        throw std::invalid_argument("invalid MFlashKV read scratch or batch");
    std::vector<mflashkv::IoRequest> requests;
    requests.reserve(batch.count);
    for (uint32_t i = 0; i < batch.count; ++i) {
        if (batch.blocks[i] >= s.namespace_blocks)
            throw std::out_of_range("block outside the open link's range");
        requests.push_back({batch.blocks[i], s.pages + std::size_t(i) * mflashkv::kBlockBytes,
                            runtime.payload_key(s.lkey)});
    }
    const mflashkv::IoBatch descriptor{s.link, {s.requests, s.count, batch.count}, s.results};
    runtime.upload(s.requests, requests.data(), requests.size() * sizeof(requests.front()));
    runtime.upload(s.count, &batch.count, sizeof(batch.count));
    runtime.upload(s.descriptor, &descriptor, sizeof(descriptor));
    runtime.read_and_wait(s.descriptor, s.link);

    std::vector<mflashkv::IoStatus> status(batch.count);
    runtime.download(status.data(), s.results, status.size() * sizeof(status.front()));
    for (uint32_t i = 0; i < batch.count; ++i) {
        if (status[i].code != mflashkv::IoCode::Success)
            throw std::runtime_error("MFlashKV read failed for block " +
                                     std::to_string(batch.blocks[i]) + ", code " +
                                     std::to_string(static_cast<uint32_t>(status[i].code)));
    }
}

template<class Runtime>
std::vector<uint8_t> read_pages(const Batch& batch, const Scratch& s, Runtime& runtime) {
    stage_pages(batch, s, runtime);
    std::vector<uint8_t> pages(std::size_t(batch.count) * mflashkv::kBlockBytes);
    runtime.download(pages.data(), s.pages, pages.size());
    return pages;
}

template<class Sizes, class Batches, class Read>
std::vector<std::vector<uint8_t>> gather(const Sizes& sizes, const Batches& batches, Read read) {
    std::vector<std::vector<uint8_t>> outputs;
    for (auto size : sizes)
        outputs.emplace_back(size);
    for (const auto& batch : batches) {
        const auto pages = read(batch);
        if (pages.size() != std::size_t(batch.count) * mflashkv::kBlockBytes)
            throw std::runtime_error("incomplete page batch");
        for (std::size_t i = 0; i < batch.copy_count; ++i) {
            const Copy& c = batch.copies[i];
            auto& out = outputs.at(c.reader);
            if (c.slot >= batch.count || c.offset > mflashkv::kBlockBytes ||
                c.length > mflashkv::kBlockBytes - c.offset ||
                c.destination > out.size() || c.length > out.size() - c.destination)
                throw std::out_of_range("invalid page scatter");
            std::copy_n(pages.data() + std::size_t(c.slot) * mflashkv::kBlockBytes + c.offset,
                        c.length, out.data() + c.destination);
        }
    }
    return outputs;
}

#ifdef __CUDACC__
// One block handles one contiguous consumer fragment. The compiler assigns
// disjoint output intervals, including when several readers request the same page.
static __global__ void scatter_spans(const uint8_t* pages, const Copy* copies,
                                     std::size_t count, uint8_t* const* outputs) {
    for (std::size_t i = blockIdx.x; i < count; i += gridDim.x) {
        const Copy c = copies[i];
        const auto* src = pages + std::size_t(c.slot) * mflashkv::kBlockBytes + c.offset;
        auto* dst = outputs[c.reader] + c.destination;
        for (uint32_t byte = threadIdx.x; byte < c.length; byte += blockDim.x)
            dst[byte] = src[byte];
    }
}

inline void enqueue_scatter(const uint8_t* pages, const Copy* device_copies,
                            std::size_t count, uint8_t* const* device_outputs, cudaStream_t stream) {
    if (!count) return;
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(65535, count));
    scatter_spans<<<grid, 128, 0, stream>>>(pages, device_copies, count, device_outputs);
    check(cudaGetLastError(), "CUDA page scatter");
}
#endif

#ifdef RKF_MFLASHKV_CUDA
struct CudaRead {
    cudaStream_t stream;
    mflashkv::cuda::ReadPolicy policy = mflashkv::cuda::ReadPolicy::Fused;
    std::function<void(cudaStream_t)> enqueue_independent{};
    uint32_t payload_key(uint32_t lkey) const { return lkey; }

    void copy(void* dst, const void* src, std::size_t n, cudaMemcpyKind kind) const {
        check(cudaMemcpyAsync(dst, src, n, kind, stream), "cudaMemcpyAsync");
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
    void upload(void* dst, const void* src, std::size_t n) const {
        copy(dst, src, n, cudaMemcpyHostToDevice);
    }
    void download(void* dst, const void* src, std::size_t n) const {
        copy(dst, src, n, cudaMemcpyDeviceToHost);
    }
    void read_and_wait(mflashkv::IoBatch* b, mflashkv::IoLinkDevice* link) const {
        check(mflashkv::cuda::submit_batches(b, 1, stream, mflashkv::Operation::Read), "CUDA submit");
        if (enqueue_independent) enqueue_independent(stream);
        check(mflashkv::cuda::finish_batches(b, 1, stream, policy), "CUDA finish");
        uint32_t fault = 0;
        download(&fault, &static_cast<mflashkv::cuda::DeviceLink*>(link)->state.fault, sizeof(fault));
        if (fault) throw std::runtime_error("MFlashKV CUDA link fault " + std::to_string(fault));
    }
};
#endif

#ifdef RKF_MFLASHKV_ASCEND
struct AscendRead {
    aclrtStream stream;
    std::function<void(aclrtStream)> enqueue_independent{};
    uint32_t payload_key(uint32_t lkey) const {
        if (lkey) throw std::invalid_argument("Ascend symmetric payloads require lkey zero");
        return 0;
    }
    void upload(void* dst, const void* src, std::size_t n) const {
        check(aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_HOST_TO_DEVICE), "ACL host-to-device copy");
    }
    void download(void* dst, const void* src, std::size_t n) const {
        check(aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_HOST), "ACL device-to-host copy");
    }
    void read_and_wait(mflashkv::IoBatch* b, mflashkv::IoLinkDevice*) const {
        check(mflashkv::ascend::submit_batches(b, 1, stream, mflashkv::Operation::Read), "Ascend submit");
        if (enqueue_independent) enqueue_independent(stream);
        check(mflashkv::ascend::finish_batches(b, 1, stream), "Ascend finish");
        check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    }
};
#endif
} // namespace rkf_mflashkv
