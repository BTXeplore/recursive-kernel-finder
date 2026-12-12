"""Direct PTX for a checked unsigned word program. Same packed buffers as run()."""
from .word import word_error


def emit(terms, row):
    if len(terms)>4 or word_error(row,terms) is not None:
        raise ValueError("invalid SM89 word contract")
    ops = []
    count = 0

    def reg():
        nonlocal count
        count += 1
        return f"%r{count}"

    def put(text):
        ops.append("    "+text+";")

    def linear(symbols, weights):
        acc = None
        for x,w in zip(symbols,weights,strict=True):
            if not w:
                continue
            if acc is None and w==1:
                acc = x
                continue
            dst = reg()
            if acc is not None and abs(w)==1:
                op = "add" if w==1 else "sub"
                put(f"{op}.u32 {dst}, {acc}, {x}")
            else:
                put(f"mad.lo.u32 {dst}, {x}, {w % (1<<32)}, {acc or 0}")
            acc = dst
        return acc

    sums = [reg() for _ in terms]
    for dst in sums:
        put(f"mov.u32 {dst}, 0")
    if sums:
        put("setp.eq.u32 %p, %k, 0")
        put("@%p bra writeout")
        ops.append("accumulate:")
        values = [reg() for _ in range(4)]
        for x in values:
            put(f"ld.global.u32 {x}, [%a1]")
            put("add.u64 %a1, %a1, %a4")
        for s,f in zip(sums,terms,strict=True):
            x = linear(values[:2],f.left)
            y = linear(values[2:],f.right)
            if x is None or y is None:
                raise ValueError("zero factor")
            put(f"mad.lo.u32 {s}, {x}, {y}, {s}")
        put("sub.u32 %k, %k, 1")
        put("setp.ne.u32 %p, %k, 0")
        put("@%p bra accumulate")
    ops.append("writeout:")
    for k in range(2):
        value = linear(sums,[f.output[k] for f in terms])
        if value is None:
            value = reg()
            put(f"mov.u32 {value}, 0")
        put(f"st.global.u32 [%a2], {value}")
        if k==0:
            put("add.u64 %a2, %a2, %a4")
    return f""".version 7.8
.target sm_89
.address_size 64
.visible .entry run(.param .u64 src, .param .u64 dst,
                   .param .u32 width, .param .u32 depth)
{{
    .reg .pred %p;
    .reg .u32 %n, %k, %i, %f, %b, %r<{count+1}>;
    .reg .u64 %a<5>;
    ld.param.u64 %a1, [src];
    ld.param.u64 %a2, [dst];
    ld.param.u32 %n, [width];
    ld.param.u32 %k, [depth];
    mov.u32 %b, %ctaid.x;
    mov.u32 %i, %tid.x;
    mov.u32 %f, %ntid.x;
    mad.lo.u32 %i, %b, %f, %i;
    setp.ge.u32 %p, %i, %n;
    @%p bra done;
    mul.wide.u32 %a3, %i, 4;
    mul.wide.u32 %a4, %n, 4;
    add.u64 %a1, %a1, %a3;
    add.u64 %a2, %a2, %a3;
"""+"\n".join(ops)+"\ndone:\n    ret;\n}\n"
