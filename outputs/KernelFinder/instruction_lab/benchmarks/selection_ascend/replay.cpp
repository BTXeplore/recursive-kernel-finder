// A single physical NPU replays the two frozen schedules. A logical send is a
// distinct device-to-device copy. Source and destination never alias a packet.
#include <acl/acl.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_copy.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnnop/aclnn_topk.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Tree { int rank; bool compact; std::vector<Tree> children; };
struct Group { std::vector<int> audience; int k; Tree tree; };
struct Reader { int rank, k; };
#include "fixture.hpp"

void check(aclError status, const char* where) {
    if (status) {
        auto msg = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(where) + " (" + std::to_string(status) +
                                 "): " + (msg ? msg : ""));
    }
}
#define CHECK(x) check((x), #x)

int width(aclDataType t) {
    switch (t) {
        case ACL_INT8: case ACL_UINT8: return 1;
        case ACL_FLOAT: case ACL_INT32: return 4;
        case ACL_INT64: return 8;
        default: throw std::runtime_error("unsupported element type");
    }
}
struct Storage { void* base; int bytes; };
struct View {
    Storage storage; int n, offset, stride; aclDataType type; aclTensor* tensor;
    char* address() const { return static_cast<char*>(storage.base) + offset * width(type); }
    int bytes() const { return n * width(type); }
};
struct Arena {
    std::vector<Storage> blocks;
    std::vector<aclTensor*> tensors;
    View view(Storage s, int n, aclDataType type, int offset=0, int stride=1) {
        if (n <= 0 || offset < 0 || stride < 1 ||
            (offset + (n-1)*stride + 1)*width(type) > s.bytes)
            throw std::runtime_error("view exceeds allocation");
        int64_t shape=n, step=stride, backing=s.bytes/width(type);
        auto t = aclCreateTensor(&shape, 1, type, &step, offset, ACL_FORMAT_ND, &backing, 1, s.base);
        if (!t) throw std::runtime_error("aclCreateTensor failed");
        tensors.push_back(t);
        return {s,n,offset,stride,type,t};
    }
    Storage allocate(int bytes) {
        void* ptr=nullptr;
        CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        blocks.push_back({ptr,bytes});
        return blocks.back();
    }
    View array(int n, aclDataType type, const void* host=nullptr) {
        auto s=allocate(n*width(type));
        if (host) CHECK(aclrtMemcpy(s.base,s.bytes,host,s.bytes,ACL_MEMCPY_HOST_TO_DEVICE));
        return view(s,n,type);
    }
    View slice(View v, int begin, int n) {
        if (begin<0 || begin+n>v.n) throw std::runtime_error("slice exceeds view");
        return view(v.storage,n,v.type,v.offset+begin*v.stride,v.stride);
    }
    ~Arena() {
        for (auto t:tensors) aclDestroyTensor(t);
        for (auto s:blocks) aclrtFree(s.base);
    }
};

struct Rows { View id, score; std::vector<int32_t> implicit; };
struct Port { View id, score, low, high; };
struct Counts { int bytes=0, cross=0, messages=0, decodes=0, select_inputs=0; };
struct Device {
    Arena a;
    aclrtStream stream;
    Storage scratch;
    aclScalar* factor;
    View scores, low, high;
    std::vector<View> tables;
    Device(aclrtStream s, int size):stream(s),scratch(a.allocate(32<<20)),
        scores(a.array(size,ACL_FLOAT)) {
        float alpha=-512.0f;
        factor=aclCreateScalar(&alpha,ACL_FLOAT);
        if (!factor) throw std::runtime_error("aclCreateScalar failed");
        std::array<int8_t,256> lo{},hi{};
        for (int i=0;i<256;i++) {
            lo[i]=((i&15)^8)-8; hi[i]=((i>>4)^8)-8;
        }
        low=a.array(256,ACL_INT8,lo.data()); high=a.array(256,ACL_INT8,hi.data());
        for (size_t rank=0;rank<rows.size();rank++) tables.push_back(a.array(size,ACL_UINT8));
    }
    ~Device() { aclDestroyScalar(factor); }
};

struct Plan {
    Device& d;
    std::vector<std::function<void()>> work;
    std::vector<Port> ports;
    Counts counts;
    explicit Plan(Device& device):d(device) {}

    template<class Prepare, class Launch>
    void op(const char* name, Prepare prepare, Launch launch) {
        work.push_back([this,name,prepare,launch] {
            uint64_t n=0; aclOpExecutor* executor=nullptr;
            check(prepare(&n,&executor),name);
            if (n>static_cast<uint64_t>(d.scratch.bytes)) throw std::runtime_error("workspace too small");
            check(launch(n?d.scratch.base:nullptr,n,executor,d.stream),name);
        });
    }
    void copy(View src, View dst) {
        if (src.n!=dst.n || src.type!=dst.type) throw std::runtime_error("copy mismatch");
        if (src.stride==1 && dst.stride==1) {
            work.push_back([this,src,dst] {
                CHECK(aclrtMemcpyAsync(dst.address(),dst.bytes(),src.address(),src.bytes(),
                                       ACL_MEMCPY_DEVICE_TO_DEVICE,d.stream));
            });
        } else {
            op("strided copy",[=](auto n,auto e) {
                return aclnnInplaceCopyGetWorkspaceSize(dst.tensor,src.tensor,n,e);
            },aclnnInplaceCopy);
        }
    }
    View materialize(View src) {
        auto dst=d.a.array(src.n,src.type); copy(src,dst); return dst;
    }
    View cast(View in, aclDataType type) {
        auto dst=d.a.array(in.n,type);
        op("cast",[=](auto n,auto e) {
            return aclnnCastGetWorkspaceSize(in.tensor,type,dst.tensor,n,e);
        },aclnnCast);
        return dst;
    }
    View gather(View data, View indices) {
        auto dst=d.a.array(indices.n,data.type);
        op("index select",[=](auto n,auto e) {
            return aclnnIndexSelectGetWorkspaceSize(data.tensor,0,indices.tensor,dst.tensor,n,e);
        },aclnnIndexSelect);
        return dst;
    }
    Rows top(Rows in,int k) {
        counts.select_inputs+=in.id.n;
        k=std::min(k,in.id.n);
        auto ids=cast(in.id,ACL_FLOAT), key=d.a.array(in.id.n,ACL_FLOAT);
        // Exact for the frozen integral scores [-63,63] and unique IDs [0,383].
        op("order key",[=](auto n,auto e) {
            return aclnnAddGetWorkspaceSize(ids.tensor,in.score.tensor,d.factor,key.tensor,n,e);
        },aclnnAdd);
        auto values=d.a.array(k,ACL_FLOAT), ix=d.a.array(k,ACL_INT64);
        op("sorted top-k",[=](auto n,auto e) {
            return aclnnTopkGetWorkspaceSize(key.tensor,k,0,false,true,values.tensor,ix.tensor,n,e);
        },aclnnTopk);
        return {gather(in.id,ix),gather(in.score,ix),{}};
    }
    Rows prefix(Rows x,int n) {
        return {d.a.slice(x.id,0,n),d.a.slice(x.score,0,n),{}};
    }
    Rows exchange(Rows x,int src,int dst,bool compact) {
        if (src==dst) return x;
        int n=x.score.n, bytes=n*(compact?8:4);
        counts.bytes+=bytes; counts.messages++;
        if (islands[src]!=islands[dst]) counts.cross+=bytes;
        if (!compact) {
            if ((int)x.implicit.size()!=n) throw std::runtime_error("dense packet needs static IDs");
            return {x.id,materialize(x.score),x.implicit};
        }
        // [uint32 ID, FP32 score] per record. int32 and uint32 share the ID bits here.
        auto packet=d.a.array(bytes,ACL_UINT8);
        copy(x.id,d.a.view(packet.storage,n,ACL_INT32,0,2));
        copy(x.score,d.a.view(packet.storage,n,ACL_FLOAT,1,2));
        auto rx=materialize(packet);
        return {d.a.view(rx.storage,n,ACL_INT32,0,2),d.a.view(rx.storage,n,ACL_FLOAT,1,2),{}};
    }
    Rows combine(const std::vector<Rows>& parts) {
        int n=0;
        std::vector<int32_t> fixed;
        for (auto& p:parts) {
            n+=p.id.n; fixed.insert(fixed.end(),p.implicit.begin(),p.implicit.end());
        }
        if ((int)fixed.size()!=n) fixed.clear();
        auto id=d.a.array(n,ACL_INT32,fixed.empty()?nullptr:fixed.data());
        auto score=d.a.array(n,ACL_FLOAT);
        int at=0;
        for (auto& p:parts) {
            if (fixed.empty()) copy(p.id,d.a.slice(id,at,p.id.n));
            copy(p.score,d.a.slice(score,at,p.score.n)); at+=p.id.n;
        }
        return {id,score,fixed};
    }
    Rows tree(const Tree& t,int k) {
        Rows x{};
        if (t.children.empty()) {
            int begin=std::accumulate(rows.begin(),rows.begin()+t.rank,0), n=rows[t.rank];
            std::vector<int32_t> ids(n); std::iota(ids.begin(),ids.end(),begin);
            x={d.a.array(n,ACL_INT32,ids.data()),d.a.slice(d.scores,begin,n),ids};
        } else {
            std::vector<Rows> parts;
            for (auto& child:t.children) {
                parts.push_back(exchange(tree(child,k),child.rank,t.rank,child.compact));
            }
            x=combine(parts);
        }
        return t.compact?top(x,k):x;
    }
    void lower(const std::vector<Group>& groups) {
        std::vector<Rows> input(readers.size());
        for (auto& g:groups) {
            auto ranked=tree(g.tree,g.k);
            std::map<int,int> need;
            for (int i:g.audience) need[readers[i].rank]=std::max(need[readers[i].rank],readers[i].k);
            for (auto [rank,k]:need) {
                auto delivered=exchange(prefix(ranked,k),g.tree.rank,rank,true);
                for (int i:g.audience) if (readers[i].rank==rank) input[i]=prefix(delivered,readers[i].k);
            }
        }
        // Same immutable table and exact score order across all readers of this fixture.
        // Per-rank maximum prefixes implement the reference's per-invocation decode cache.
        std::map<int,int> longest;
        for (int i=0;i<(int)readers.size();++i) {
            int r=readers[i].rank;
            if (!longest.count(r) || readers[i].k>readers[longest.at(r)].k) longest[r]=i;
        }
        std::map<int,std::array<View,2>> decoded;
        for (auto [rank,i]:longest) {
            auto bytes=gather(d.tables.at(rank),input[i].id);
            auto codec_index=cast(bytes,ACL_INT32);
            decoded[rank]={gather(d.low,codec_index),gather(d.high,codec_index)};
            counts.decodes+=bytes.n;
        }
        for (size_t i=0;i<readers.size();i++) {
            auto r=readers[i]; auto halves=decoded.at(r.rank);
            ports.push_back({materialize(input[i].id),materialize(input[i].score),
                materialize(d.a.slice(halves[0],0,r.k)),materialize(d.a.slice(halves[1],0,r.k))});
        }
    }
    int64_t measure() {
        using clock=std::chrono::steady_clock;
        CHECK(aclrtSynchronizeStream(d.stream)); auto start=clock::now();
        for (auto& enqueue:work) enqueue();
        CHECK(aclrtSynchronizeStream(d.stream));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
    }
};

using Bytes=std::vector<uint8_t>;
Bytes read_file(const char* name) {
    std::ifstream f(name,std::ios::binary);
    if (!f) throw std::runtime_error(std::string("missing ")+name);
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}
Bytes host(View view) {
    if (view.stride!=1) throw std::runtime_error("port should be contiguous");
    Bytes data(view.bytes());
    CHECK(aclrtMemcpy(data.data(),data.size(),view.address(),view.bytes(),ACL_MEMCPY_DEVICE_TO_HOST));
    return data;
}
Bytes read_ports(const Plan& plan) {
    Bytes all;
    for (auto p:plan.ports) {
        auto id=host(p.id), score=host(p.score), lo=host(p.low), hi=host(p.high);
        for (int i=0;i<p.id.n;i++) {
            all.insert(all.end(),id.begin()+4*i,id.begin()+4*i+4);
            all.insert(all.end(),score.begin()+4*i,score.begin()+4*i+4);
            all.push_back(lo[i]); all.push_back(hi[i]);
        }
    }
    return all;
}

void run(aclrtStream stream, int rounds) {
    int total=std::accumulate(rows.begin(),rows.end(),0), output_size=0;
    for (auto r:readers) output_size+=10*r.k;
    Device device(stream,total);
    Plan b(device), g(device);
    b.lower(balanced); g.lower(generated);
    auto inputs=read_file("inputs.bin"), references=read_file("reference.bin");
    if (inputs.size()!=size_t(epochs*total*5) || references.size()!=size_t(epochs*output_size))
        throw std::runtime_error("bad fixture length");
    auto load=[&](int e) {
        auto start=inputs.data()+e*total*5;
        CHECK(aclrtMemcpy(device.scores.address(),4*total,start,4*total,ACL_MEMCPY_HOST_TO_DEVICE));
        for (auto t:device.tables)
            CHECK(aclrtMemcpy(t.address(),total,start+4*total,total,ACL_MEMCPY_HOST_TO_DEVICE));
    };
    std::ofstream counts("counts.tsv"), times("timings.tsv"), raw("ports.bin",std::ios::binary);
    if (!(counts && times && raw)) throw std::runtime_error("could not open result files");
    counts<<"arm\tbytes\tcross\tmessages\tdecodes\tselect_inputs\n";
    for (auto item:{std::make_pair("balanced",&b),std::make_pair("generated",&g)}) {
        auto c=item.second->counts;
        counts<<item.first<<'\t'<<c.bytes<<'\t'<<c.cross<<'\t'<<c.messages<<'\t'<<c.decodes<<'\t'<<c.select_inputs<<'\n';
    }
    counts.close();
    auto verify=[&](int e, int block) {
        // Archive every measured port, in epoch/block/arm/reader order for lossless compression.
        if (block>=0) raw.seekp(static_cast<std::streamoff>(e*rounds+block)*2*output_size);
        for (auto plan:{&b,&g}) {
            auto bytes=read_ports(*plan);
            if ((int)bytes.size()!=output_size || std::memcmp(bytes.data(),references.data()+e*output_size,output_size))
                throw std::runtime_error("port mismatch at epoch "+std::to_string(e)+(plan==&b?" balanced":" generated"));
            if (block>=0) raw.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        }
    };
    for (int e=0;e<epochs;e++) { load(e); b.measure(); g.measure(); verify(e,-1); }
    std::cout<<"warmup and port replay passed for "<<epochs<<" inputs"<<std::endl;
    std::vector<int> order(epochs); std::iota(order.begin(),order.end(),0);
    std::mt19937 rng(224351);
    times<<"block\tposition\tepoch\tseed\tfirst\tbalanced_ns\tgenerated_ns\tverified_ports_each_arm\n";
    for (int block=0;block<rounds;block++) {
        std::shuffle(order.begin(),order.end(),rng);
        for (int pos=0;pos<epochs;pos++) {
            int e=order[pos]; load(e);
            bool bf=(block+e)%2==0;
            int64_t tb,tg;
            if (bf) { tb=b.measure(); tg=g.measure(); } else { tg=g.measure(); tb=b.measure(); }
            verify(e,block);
            times<<block<<'\t'<<pos<<'\t'<<e<<'\t'<<seeds.at(e)<<'\t'<<(bf?"balanced":"generated")<<'\t'
                 <<tb<<'\t'<<tg<<'\t'<<readers.size()<<'\n';
        }
        times.flush();
    }
    raw.close(); times.close();
    if (!(times && raw && counts)) throw std::runtime_error("writing run evidence failed");
    std::cout<<"completed "<<rounds*epochs<<" timed pairs"<<std::endl;
}
int main(int argc,char** argv) {
    try {
        int rounds=argc==2?std::stoi(argv[1]):8;
        if (rounds<2 || rounds%2) throw std::runtime_error("use an even number of rounds >=2");
        CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
        aclrtStream stream; CHECK(aclrtCreateStream(&stream));
        run(stream,rounds);
        CHECK(aclrtDestroyStream(stream)); CHECK(aclrtResetDevice(0)); CHECK(aclFinalize());
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
