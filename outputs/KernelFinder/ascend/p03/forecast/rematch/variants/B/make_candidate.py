"""Build the B submission from an unmodified p0_3 v21 source directory.

The constrained vector schedules below are the previously measured outputs
from RKF's ascend/p03/{schedule,lanes}.py (weave). They are reproduced here
so building the submission requires only the Python standard library.
"""
from hashlib import sha256
from pathlib import Path
import sys

KERNEL = "mk_p0_3_kernel.cpp"
V21 = "a19d90b76b53f292a417662b2fc265a98f604afca81d68cda50df31af365870b"


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError("v21 anchor changed: " + old)
    return s.replace(old, new)


def span(s, start, stop, new):
    a = s.index(start)
    b = s.index(stop, a)
    return s[:a] + new + s[b:]


def measured_schedule(s):
    """RKF weave. Same operand pairs, unchanged outer K partitions."""
    assert s.count("CubeHF32Engine<128> cube;") == 2
    s = s.replace("CubeHF32Engine<128> cube;", "CubeHF32Engine<256> cube;")
    for reduce, apply, indent in [("Max", "Sub", "        "), ("Add", "Mul", "    ")]:
        # 8 blocks, each holds the same coefficient across 8 tokens.
        # The first pass selects even/odd blocks. The second combines pairs.
        s = span(s, f"{reduce}(red, combMat[0], combMat[8]",
                 f"{reduce}(red, red, tmp, 32);",
                 f"{reduce}(tmp, combMat[0], combMat[8], 64, 1, {{1, 2, 2, 8, 8, 8}});\n"
                 f"{indent}PipeBarrier<PIPE_V>();\n{indent}")
        s = s.replace(f"{reduce}(red, red, tmp, 32);",
                      f"{reduce}(red, tmp, tmp[8], 32, 1, {{1, 2, 2, 4, 8, 8}});", 1)
        s = span(s, f"{apply}(combMat[0], combMat[0], red, 8, 4, pRowOp);", "PipeBarrier",
                 f"{apply}(combMat, combMat, red, 32, 4, {{1, 1, 0, 4, 4, 1}});\n{indent}")
    s = span(s, "Add(red, combMat[0], combMat[32]", "Adds(red, red, hcEps, 32);",
             """Add(tmp, combMat, combMat[32], 32, 2, {1, 1, 1, 4, 8, 8});
    PipeBarrier<PIPE_V>();
    Add(red, tmp, tmp[32], 32);
    PipeBarrier<PIPE_V>();
    """)
    s = span(s, "    const BinaryRepeatParams pRowRed", "    if (doSoftmax)", "")
    s = span(s, "    const BinaryRepeatParams pRstd", "    PipeBarrier<PIPE_V>();",
             "    Mul(preMat, preMat, rstd, 64, 3, {1, 1, 0, 8, 8, 0});\n")
    s = span(s, "    Add(preMat, preMat, baseBrc,", "    PipeBarrier<PIPE_V>();",
             "    Add(preMat, preMat, baseBrc, 64, 3, {1, 1, 1, 8, 8, 8});\n")
    return span(s, "        Copy(redWork64[8]", "        Mul(accFp32, accFp32, gammaFp32",
                """        Mul(accFp32, accFp32, redWork64, 64, 64, {1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
""")


def resident_projection(s):
    """When a whole K partition fits, keep B in L1 while streaming M."""
    # Extract the same L0 loads, Mmad pairs and FIX stores used by the
    # normal projection. Only L1 staging and tile-loop control change.
    k_body = s[s.index("            for (uint32_t kOff = 0;"):
               s.index("            SetFlag<HardEvent::MTE1_MTE2>(EV_L1A_MTE1_MTE2 + curA);")]
    k_body = once(k_body, "(t == 0 && kOff == 0)", "(kOff == 0)")
    fix = s[s.index("        SetFlag<HardEvent::M_FIX>(EV_M_FIX + s0c);"):
            s.index("    }\n\nprivate:\n    __aicore__ inline void CopyInA1")]
    # Advance GM pointers at FIX, since the specialized function takes
    # the first row of the partition and handles all rows internally.
    fix = once(fix, "DataCopy(a2OutGm,", "DataCopy(a2OutGm[row * BLOCK_CUBE],")
    fix = once(fix, "DataCopy(zOutGm,", "DataCopy(zOutGm[row * MIX_PAD],")
    fix = "".join("    " + line if line.strip() else line for line in fix.splitlines(True))

    resident = """
    // Used only when splitK <= K_L1_TILE, hence one M group, one wave.
    // Consume the initial B0-free credit, return it after the last L0 load.
    __aicore__ inline void StageWeight(const GlobalTensor<float>& weight, uint32_t width)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(EV_L1B_MTE1_MTE2);
        CopyInB1(l1b_, weight, width);
        SetFlag<HardEvent::MTE2_MTE1>(EV_L1B_MTE2_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(EV_L1B_MTE2_MTE1);
    }

    __aicore__ inline void StageRows(
        const GlobalTensor<float>& x, uint32_t rows, uint32_t width, uint32_t slot)
    {
        const uint32_t count = rows < 32 ? rows : 32;
        WaitFlag<HardEvent::MTE1_MTE2>(EV_L1A_MTE1_MTE2 + slot);
        CopyInA1(l1a_[slot * L1A_SLOT_FLOATS], x, count,
                 AlignUp32(count, BLOCK_CUBE), width, HC_DIM);
        SetFlag<HardEvent::MTE2_MTE1>(EV_L1A_MTE2_MTE1 + slot);
    }

    __aicore__ inline void ProjectResident(
        const GlobalTensor<float>& x,
        const GlobalTensor<float>& a2OutGm,
        const GlobalTensor<float>& zOutGm,
        uint32_t rows, uint32_t curKLen)
    {
        StageRows(x, rows, curKLen, 0);
        for (uint32_t row = 0; row < rows; row += 32) {
            const uint32_t curA = (row / 32) & 1;
            const uint32_t curB = 0;
            const uint32_t curM = rows - row < 32 ? rows - row : 32;
            const uint32_t mPad = AlignUp32(curM, BLOCK_CUBE);
            const uint32_t mFractals = mPad / BLOCK_CUBE;
            const uint64_t s0c = l0cIdx_ % DOUBLE_BUF;
            if (row + 32 < rows) {
                StageRows(x[(row + 32) * HC_DIM], rows - row - 32, curKLen, curA ^ 1);
            }
            WaitFlag<HardEvent::FIX_M>(EV_FIX_M + s0c);
            WaitFlag<HardEvent::MTE2_MTE1>(EV_L1A_MTE2_MTE1 + curA);
""" + k_body + """
            SetFlag<HardEvent::MTE1_MTE2>(EV_L1A_MTE1_MTE2 + curA);
""" + fix + """        }
        SetFlag<HardEvent::MTE1_MTE2>(EV_L1B_MTE1_MTE2);
    }
"""
    marker = "\nprivate:\n    __aicore__ inline void CopyInA1"
    s = once(s, marker, resident + marker)
    marker = "        uint32_t kOffs[8];"
    return once(s, marker, """        if (mDim == 1 && splitK <= K_L1_TILE) {
            const uint32_t kStart = kGrp * splitK;
            const uint32_t width = kGrp < activeKDim ?
                ((HC_DIM - kStart < splitK) ? HC_DIM - kStart : splitK) : 0;
            if (width) cube.StageWeight(fnGm[kStart], width);
            SyncAll<false>();
            if (width) {
                cube.ProjectResident(
                    wsGm[kStart],
                    wsGm[wsXTotal + wsZTotal + static_cast<uint64_t>(kGrp) * wsA2PerK],
                    wsGm[wsXTotal + static_cast<uint64_t>(kGrp) * wsZPerK],
                    M, width);
            }
            SyncAll<false>();
            cube.End();
            pipe.Destroy();
            return;
        }

""" + marker)


def overlap_split_merge(s):
    """Use [64,100) KiB for K scratch and independently fetch row 0."""
    s = once(s, "LocalTensor<float> zScratch = poolBytes_.ReinterpretCast<float>();",
             "LocalTensor<float> zScratch = poolBytes_[64 * 1024].ReinterpretCast<float>();")
    s = once(s, "LocalTensor<float> a2Scratch = poolBytes_[64 * 1024]",
             "LocalTensor<float> a2Scratch = poolBytes_[88 * 1024]")
    a = s.index("            event_t evVM2 =", s.index("LocalTensor<float> zScratch ="))
    b = s.index("            LocalTensor<float> sIn =", a)
    c = s.index("            Duplicate(metaUb_[META_SQ1_UB]", b)
    fetch = s[b:c]
    s = s[:a] + s[c:]
    wait = "            WaitFlag<HardEvent::MTE2_V>(evLoad);"
    s = once(s, wait, "\n" + fetch + wait)
    # The previous evVM2 guarded overwriting scratch via MTE2. In the new
    # order the first write to scratch is V during mix, after V barriers.
    # Final MTE3_MTE2 in the batch drain protects the next scratch DMA.
    a = s.index("            for (uint32_t k = 1; k < activeKDim_; ++k)")
    b = s.index("            Duplicate(metaUb_[META_SQ1_UB]", a)
    merge = """            // Fixed-accumulator repeated Add, as in ReduceSumExact64.
            // Every lane still visits partitions in increasing order.
            if (activeKDim_ > 1) {
                for (uint32_t col = 0; col < zBatch; col += 64) {
                    const uint32_t n = zBatch - col < 64 ? zBatch - col : 64;
                    Add(metaUb_[META_Z_UB + col], zScratch[zBatch + col], metaUb_[META_Z_UB + col],
                        n, activeKDim_ - 1, {1, 1, 1, 0, static_cast<uint8_t>(zBatch / 8), 0});
                }
                for (uint32_t col = 0; col < a2Batch; col += 64) {
                    const uint32_t n = a2Batch - col < 64 ? a2Batch - col : 64;
                    Add(metaUb_[META_A2_UB + col], a2Scratch[a2Batch + col], metaUb_[META_A2_UB + col],
                        n, activeKDim_ - 1, {1, 1, 1, 0, static_cast<uint8_t>(a2Batch / 8), 0});
                }
                PipeBarrier<PIPE_V>();
            }
"""
    return s[:a] + merge + s[b:]


def emit(src, out):
    if src.resolve() == out.resolve():
        raise ValueError("use a separate output directory")
    code = (src / KERNEL).read_text(encoding="utf-8")
    if sha256(code.encode()).hexdigest() != V21:
        raise ValueError("expected v21 release")
    code = overlap_split_merge(resident_projection(measured_schedule(code)))
    out.mkdir(exist_ok=True, parents=True)
    (out / KERNEL).write_bytes(code.encode())
    for name in ("CMakeLists.txt", "mk_p0_3_binding.cpp"):
        (out / name).write_bytes((src / name).read_bytes())


if __name__ == "__main__":
    emit(Path(sys.argv[1]), Path(sys.argv[2]))
