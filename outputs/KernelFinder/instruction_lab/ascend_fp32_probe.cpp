// One vector element per independent test. Each arithmetic instruction runs through ACLNN.
#include <acl/acl.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_mul.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

void check(int status) {
    if (status) { std::fprintf(stderr, "ACL %d: %s\n", status, aclGetRecentErrMsg()); std::exit(1); }
}

int main(int argc, char** argv) {
    int device = argc == 2 ? std::stoi(argv[1]) : 0;
    check(aclInit(nullptr)); check(aclrtSetDevice(device));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));
    constexpr int L = 64;
    using Batch = std::array<float,L>;
    std::vector<void*> buffers, work;
    std::vector<aclTensor*> tensors;
    auto tensor = [&](const Batch* data) {
        void* mem;
        check(aclrtMalloc(&mem, sizeof(Batch), ACL_MEM_MALLOC_HUGE_FIRST));
        if (data) check(aclrtMemcpy(mem,sizeof(Batch),data->data(),sizeof(Batch),ACL_MEMCPY_HOST_TO_DEVICE));
        int64_t dims[]={L}, strides[]={1};
        auto t=aclCreateTensor(dims,1,ACL_FLOAT,strides,0,ACL_FORMAT_ND,dims,1,mem);
        if (!t) std::exit(2);
        buffers.push_back(mem); tensors.push_back(t);
        return int(tensors.size()-1);
    };
    float one=1;
    auto alpha=aclCreateScalar(&one,ACL_FLOAT);
    auto op = [&](int a,int b,bool multiply) {
        int c=tensor(nullptr);
        uint64_t bytes=0; aclOpExecutor* exec=nullptr;
        if (multiply) check(aclnnMulGetWorkspaceSize(tensors[a],tensors[b],tensors[c],&bytes,&exec));
        else check(aclnnAddGetWorkspaceSize(tensors[a],tensors[b],alpha,tensors[c],&bytes,&exec));
        void* tmp=nullptr;
        if (bytes) {check(aclrtMalloc(&tmp,bytes,ACL_MEM_MALLOC_HUGE_FIRST)); work.push_back(tmp);}
        if (multiply) check(aclnnMul(tmp,bytes,exec,stream));
        else check(aclnnAdd(tmp,bytes,exec,stream));
        return c;
    };
    // The identity example, a small exact input, and a half-ULP neighbour, interleaved.
    float examples[3][8]={{0,0,1,16777216,1,0,0,1},{1,2,3,4,5,6,7,8},{0,0,1,8388608,1,0,0,1}};
    Batch values; values.fill(-1);
    int minus=tensor(&values);
    std::vector<int> v={minus};
    for(int j=0;j<8;j++){for(int i=0;i<L;i++) values[i]=examples[i%3][j]; v.push_back(tensor(&values));}
    auto rd=[&](int j){return j>0 ? v[j] : op(minus,v[-j],true);};
    std::array<int,4> ordinary;
    for(int i=0;i<2;i++) for(int j=0;j<2;j++)
        ordinary[2*i+j]=op(op(v[1+2*i],v[5+j],true),op(v[2+2*i],v[7+j],true),false);
    // Signed references of compile_program("seven_cse","level"). First eight are the matrix entries.
    int dag[][3]={{0,1,3},{0,4,-9},{0,3,-4},{0,-2,-10},{0,6,8},{0,7,13},{0,7,8},{0,5,14},
        {1,11,6},{1,-10,14},{1,12,15},{1,2,7},{1,9,16},{1,1,5},{1,4,13},{0,20,22},
        {0,-17,18},{0,25,-19},{0,26,-20},{0,-18,21},{0,28,-22},{0,29,-23},{0,17,23}};
    for(auto &s:dag) v.push_back(op(rd(s[1]),rd(s[2]),s[0]));
    check(aclrtSynchronizeStream(stream));
    for(auto group : {ordinary, std::array<int,4>{v[24],v[27],v[30],v[31]}}) {
        std::array<Batch,4> host;
        for(int j=0;j<4;j++) check(aclrtMemcpy(host[j].data(),sizeof(Batch),buffers[group[j]],sizeof(Batch),ACL_MEMCPY_DEVICE_TO_HOST));
        for(int i=0;i<3;i++) std::printf("[%.9g %.9g %.9g %.9g]\n",host[0][i],host[1][i],host[2][i],host[3][i]);
        for(int i=3;i<L;i++) for(int j=0;j<4;j++) if(host[j][i]!=host[j][i%3]) return 3;
    }
    for(auto t:tensors) check(aclDestroyTensor(t));
    check(aclDestroyScalar(alpha));
    for(auto ptr:work) check(aclrtFree(ptr));
    for(auto ptr:buffers) check(aclrtFree(ptr));
    check(aclrtDestroyStream(stream)); check(aclrtResetDevice(device)); check(aclFinalize());
}
