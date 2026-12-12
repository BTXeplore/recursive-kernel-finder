"""Reference Ascend C lowering for certified uint32 readouts, [K,4,N] -> [2,N]."""
from .bench import expression
from .word import word_error


def emit(terms, row, n, depth):
    if (any(type(v) is not int or v<1 for v in (n,depth))
            or 4*n*depth > 2**32 or len(terms)>3 or word_error(row, terms) is not None):
        raise ValueError("invalid Ascend C word contract")
    names = [f"p{i}" for i in range(len(terms))]
    init = " ".join(f"uint32_t {p}=0u;" for p in names)
    ops = "\n                ".join(
        f"{p} += {expression(f.left,'ab')} * {expression(f.right,'cd')};"
        for p,f in zip(names,terms,strict=True))
    reduce = f"""
            for (uint32_t k=0; k<{depth}u; ++k) {{
                const uint64_t base = (4ULL*k)*N+offset+j;
                const uint32_t a=input.GetValue(base), b=input.GetValue(base+N);
                const uint32_t c=input.GetValue(base+2*N), d=input.GetValue(base+3*N);
                {ops}
            }}""" if terms else ""
    outputs = [expression([f.output[i] for f in terms],names) for i in range(2)]
    blocks = min(48,(n+7)//8)
    return f"""#include "kernel_operator.h"
#include "acl/acl.h"
using namespace AscendC;

template<HardEvent E>
__aicore__ inline void wait_for() {{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}}

extern "C" __global__ __aicore__ void word_readout(GM_ADDR src, GM_ADDR dst) {{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint64_t N = {n}ULL;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 64);
    auto tile = buf.Get<uint32_t>();
    GlobalTensor<uint32_t> input, output;
    input.SetGlobalBuffer((__gm__ uint32_t *)src, {4*n*depth}ULL);
    output.SetGlobalBuffer((__gm__ uint32_t *)dst, 2*N);
    for (uint64_t offset=GetBlockIdx()*8ULL; offset<N; offset+=GetBlockNum()*8ULL) {{
        uint32_t len = N-offset < 8 ? N-offset : 8;
        for (uint32_t j=0; j<len; ++j) {{{(" "+init) if init else ""}{reduce}
            tile.SetValue(j, {outputs[0]});
            tile.SetValue(8+j, {outputs[1]});
        }}
        wait_for<HardEvent::S_MTE3>();
        DataCopyExtParams cp{{1,len*4,0,0,0}};
        DataCopyPad(output[offset],tile,cp);
        DataCopyPad(output[N+offset],tile[8],cp);
        wait_for<HardEvent::MTE3_S>();
    }}
}}

extern "C" void rkf_run(void **slots, aclrtStream stream) {{
    word_readout<<<{blocks}, nullptr, stream>>>((uint8_t*)slots[0],(uint8_t*)slots[1]);
}}
"""
