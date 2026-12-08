// Execute the exported plan against the upstream batch ABI in host memory.
// NVCC also checks the device scatter on the installed GPU with staged pages.
#include "plan.hpp"
#include "control.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace rkf_mflashkv;
namespace plan = rkf_mflashkv_plan;

struct MemoryLink {
    const std::vector<uint8_t>& image;
    bool fail = false;
    unsigned payload_downloads = 0;
    uint8_t* staging;
    uint32_t payload_key(uint32_t k) const { return k; }
    void upload(void* d, const void* s, size_t n) { std::memcpy(d, s, n); }
    void download(void* d, const void* s, size_t n) {
        if (s == staging) ++payload_downloads;
        std::memcpy(d, s, n);
    }
    void read_and_wait(mflashkv::IoBatch* b, mflashkv::IoLinkDevice* link) {
        if (b->link != link || *b->requests.count != b->requests.capacity)
            throw std::runtime_error("invalid device descriptor");
        for (uint32_t i = 0; i < *b->requests.count; ++i) {
            const auto req = b->requests.items[i];
            if (req.lkey != 39 || req.address != staging + size_t(i) * mflashkv::kBlockBytes ||
                req.block_id >= image.size() / mflashkv::kBlockBytes)
                throw std::runtime_error("invalid device request");
            std::memcpy(req.address, image.data() + req.block_id * mflashkv::kBlockBytes,
                        mflashkv::kBlockBytes);
            b->results[i].code = (fail && i + 1 == *b->requests.count)
                ? mflashkv::IoCode::NotCompleted : mflashkv::IoCode::Success;
        }
    }
};

#ifdef __CUDACC__
template<class T> struct DeviceArray {
    T* data = nullptr;
    explicit DeviceArray(size_t n) { check(cudaMalloc(&data, std::max<size_t>(n, 1)*sizeof(T)), "cudaMalloc"); }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};
#endif

int main(int argc, char** argv) {
    if (argc != 2) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) return 2;
    const std::vector<uint8_t> image{std::istreambuf_iterator<char>(f), {}};
    uint32_t slots = 1;
    for (const Batch& b : plan::batches) slots = std::max(slots, b.count);
    std::vector<uint8_t> pages(size_t(slots) * mflashkv::kBlockBytes);
    std::vector<mflashkv::IoRequest> requests(slots);
    std::vector<mflashkv::IoStatus> statuses(slots);
    uint32_t count = 0;
    mflashkv::IoLinkDevice link;
    mflashkv::IoBatch desc;
    Scratch scratch{image.size() / mflashkv::kBlockBytes, slots, 39, &link, pages.data(),
                    requests.data(), &count, statuses.data(), &desc};
    MemoryLink runtime{image, false, 0, pages.data()};
    auto read = [&](const Batch& b){ return read_pages(b, scratch, runtime); };
    const auto out = gather(plan::output_bytes, plan::batches, read);
    namespace control = rkf_mflashkv_plan_per_reader;
    if (out != gather(control::output_bytes, control::batches, read)) return 4;
    if (!plan::batches.empty()) {
        const unsigned before = runtime.payload_downloads;
        runtime.fail = true;
        bool rejected = false;
        try { read(plan::batches.front()); } catch (const std::runtime_error&) { rejected = true; }
        if (!rejected || runtime.payload_downloads != before) return 3;
        runtime.fail = false;
    }

#ifdef __CUDACC__
    size_t full_size = 0, max_copies = 0;
    for (auto n : plan::output_bytes) full_size += n;
    for (const Batch& b : plan::batches) max_copies = std::max(max_copies, b.copy_count);
    DeviceArray<uint8_t> d_out(full_size), d_pages(pages.size());
    DeviceArray<Copy> d_copies(max_copies);
    DeviceArray<uint8_t*> d_outputs(plan::output_bytes.size());
    std::vector<uint8_t*> addresses;
    size_t cursor = 0;
    for (auto n : plan::output_bytes) {
        addresses.push_back(d_out.data + cursor);
        cursor += n;
    }
    check(cudaMemset(d_out.data, 0xA5, full_size), "poison CUDA outputs");
    check(cudaMemcpy(d_outputs.data, addresses.data(), addresses.size()*sizeof(uint8_t*),
                     cudaMemcpyHostToDevice), "upload reader addresses");
    for (const Batch& b : plan::batches) {
        const auto data = read(b);
        check(cudaMemcpy(d_pages.data, data.data(), data.size(), cudaMemcpyHostToDevice), "stage pages");
        check(cudaMemcpy(d_copies.data, b.copies, b.copy_count*sizeof(Copy), cudaMemcpyHostToDevice),
              "upload scatter");
        enqueue_scatter(d_pages.data, d_copies.data, b.copy_count, d_outputs.data, nullptr);
    }
    std::vector<uint8_t> result(full_size);
    check(cudaMemcpy(result.data(), d_out.data, full_size, cudaMemcpyDeviceToHost), "download readers");
    std::cout.write(reinterpret_cast<const char*>(result.data()), result.size());
#else
    for (const auto& port : out)
        std::cout.write(reinterpret_cast<const char*>(port.data()), port.size());
#endif
    return std::cout ? 0 : 1;
}
