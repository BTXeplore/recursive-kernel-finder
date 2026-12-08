// Isolate D2D payload size at the five sends of the #224351 generated schedule.
#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

void checked(aclError code, const char* site) {
    if (code) throw std::runtime_error(std::string(site) + ": " + std::to_string(code));
}
#define CALL(expr) checked((expr), #expr)

struct Packet {
    void *src=nullptr, *dst=nullptr;
    std::vector<uint8_t> contents, sentinel;
    int used;
};

int main() {
    try {
        CALL(aclInit(nullptr)); CALL(aclrtSetDevice(0));
        aclrtStream stream; CALL(aclrtCreateStream(&stream));
        std::array<Packet,5> packets;
        for (size_t i=0;i<packets.size();i++) {
            auto& p=packets[i];
            p.used=i==4?256:512;
            size_t cap=i==4?256:1024;
            p.contents.resize(cap); p.sentinel.assign(cap,255);
            for (size_t j=0;j<cap;j++) p.contents[j]=(i+j)%251;
            CALL(aclrtMalloc(&p.src,cap,ACL_MEM_MALLOC_HUGE_FIRST));
            CALL(aclrtMalloc(&p.dst,cap,ACL_MEM_MALLOC_HUGE_FIRST));
            CALL(aclrtMemcpy(p.src,cap,p.contents.data(),cap,ACL_MEMCPY_HOST_TO_DEVICE));
        }
        auto timed=[&](bool padded) {
            for (auto& p:packets)
                CALL(aclrtMemcpy(p.dst,p.sentinel.size(),p.sentinel.data(),p.sentinel.size(),ACL_MEMCPY_HOST_TO_DEVICE));
            CALL(aclrtSynchronizeStream(stream));
            using clock=std::chrono::steady_clock;
            auto start=clock::now();
            for (const auto& p:packets) {
                size_t n=padded?p.contents.size():p.used;
                CALL(aclrtMemcpyAsync(p.dst,p.contents.size(),p.src,n,ACL_MEMCPY_DEVICE_TO_DEVICE,stream));
            }
            CALL(aclrtSynchronizeStream(stream));
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
            for (const auto& p:packets) {
                auto received=p.sentinel;
                CALL(aclrtMemcpy(received.data(),received.size(),p.dst,received.size(),ACL_MEMCPY_DEVICE_TO_HOST));
                size_t n=padded?p.contents.size():p.used;
                if (!std::equal(received.begin(),received.begin()+n,p.contents.begin()) ||
                    !std::equal(received.begin()+n,received.end(),p.sentinel.begin()+n))
                    throw std::runtime_error("payload or unused tail differs");
            }
            return ns;
        };
        for (int i=0;i<16;i++) { timed(i%2==0); timed(i%2!=0); }
        std::array<int,256> first{};
        std::fill(first.begin()+128,first.end(),1);
        std::mt19937 rng(224351); std::shuffle(first.begin(),first.end(),rng);
        std::ofstream out("copy-timings.tsv");
        out<<"pair\tfirst\tbytes2304_ns\tbytes4352_ns\n";
        for (size_t i=0;i<first.size();i++) {
            int64_t small,large;
            if (first[i]) { large=timed(true); small=timed(false); }
            else { small=timed(false); large=timed(true); }
            out<<i<<'\t'<<(first[i]?4352:2304)<<'\t'<<small<<'\t'<<large<<'\n';
        }
        out.close(); if (!out) throw std::runtime_error("copy timings write failed");
        for (auto& p:packets) { CALL(aclrtFree(p.src)); CALL(aclrtFree(p.dst)); }
        CALL(aclrtDestroyStream(stream)); CALL(aclrtResetDevice(0)); CALL(aclFinalize());
        std::cout<<"verified 256 pairs of 5 copies, including every destination tail\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
