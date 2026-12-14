"""Build candidate A from the frozen v21 source, without a source checkout."""
from pathlib import Path
import hashlib
import shutil
import sys
import textwrap


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Expected one matching source fragment: {old[:80]!r}")
    return src.replace(old, new)


def decode_cube(src):
    # Reuse the exact v21 L0 inner loop and FIX output code. Keep m tiles
    # aligned to 16 so each A^2 diagonal and its NZ orientation stay unchanged.
    start = src.index("            for (uint32_t kOff = 0; kOff < curKLen;")
    end = src.index("            SetFlag<HardEvent::MTE1_MTE2>(EV_L1A", start)
    compute = src[start:end]
    compute = replace(compute, "t == 0 && kOff == 0", "kOff == 0")
    compute = compute.replace("curA * L1A_SLOT_FLOATS", "curA * decodeSlot")
    compute = replace(compute, "curB * L1B_SLOT_FLOATS + ", "")
    start = src.index("        SetFlag<HardEvent::M_FIX>(EV_M_FIX + s0c);", end)
    end = src.index("        l0cIdx_++;", start) + len("        l0cIdx_++;")
    write = textwrap.indent(src[start:end], "    ")
    write = replace(write, "a2OutGm,", "a2OutGm[mOff * BLOCK_CUBE],")
    write = replace(write, "zOutGm,", "zOutGm[mOff * MIX_PAD],")
    method = """
    // mDim = 1 implies a single K segment per active AIC (<= 768).
    // Keep the segment of B resident in L1 for every M tile of this launch.
    __aicore__ inline void RunDecode(
        const GlobalTensor<float>& xGm, const GlobalTensor<float>& fnGm,
        const GlobalTensor<float>& a2OutGm, const GlobalTensor<float>& zOutGm,
        uint32_t rows, uint32_t curKLen)
    {
        constexpr uint32_t tileM = 64;
        constexpr uint32_t decodeSlot = tileM * 768;
        WaitFlag<HardEvent::MTE1_MTE2>(EV_L1B_MTE1_MTE2);
        CopyInB1(l1b_, fnGm, curKLen);
        SetFlag<HardEvent::MTE2_MTE1>(EV_L1B_MTE2_MTE1);
        SyncAll<false>();  // X ready from all AIVs

        const uint32_t firstM = rows < tileM ? rows : tileM;
        WaitFlag<HardEvent::MTE1_MTE2>(EV_L1A_MTE1_MTE2);
        CopyInA1(l1a_, xGm, firstM, AlignUp32(firstM, BLOCK_CUBE), curKLen, HC_DIM);
        SetFlag<HardEvent::MTE2_MTE1>(EV_L1A_MTE2_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(EV_L1B_MTE2_MTE1);

        for (uint32_t mOff = 0; mOff < rows; mOff += tileM) {
            const uint64_t curA = (mOff / tileM) & 1;
            const uint64_t s0c = curA;
            const uint32_t curM = rows - mOff < tileM ? rows - mOff : tileM;
            const uint32_t mPad = AlignUp32(curM, BLOCK_CUBE);
            const uint32_t mFractals = mPad / BLOCK_CUBE;
            const uint32_t next = mOff + tileM;
            if (next < rows) {
                const uint64_t nxtA = curA ^ 1;
                const uint32_t nextM = rows - next < tileM ? rows - next : tileM;
                WaitFlag<HardEvent::MTE1_MTE2>(EV_L1A_MTE1_MTE2 + nxtA);
                CopyInA1(l1a_[nxtA * decodeSlot], xGm[next * HC_DIM],
                         nextM, AlignUp32(nextM, BLOCK_CUBE), curKLen, HC_DIM);
                SetFlag<HardEvent::MTE2_MTE1>(EV_L1A_MTE2_MTE1 + nxtA);
            }
            WaitFlag<HardEvent::FIX_M>(EV_FIX_M + s0c);
            WaitFlag<HardEvent::MTE2_MTE1>(EV_L1A_MTE2_MTE1 + curA);
""" + compute + """            SetFlag<HardEvent::MTE1_MTE2>(EV_L1A_MTE1_MTE2 + curA);

""" + write + """
        }
        SetFlag<HardEvent::MTE1_MTE2>(EV_L1B_MTE1_MTE2);
        SyncAll<false>();  // projection and squares ready for AIVs
    }

"""
    src = replace(src, "template <uint32_t KL0>", "template <uint32_t KL0, bool Decode = false>")
    src = replace(src, "l1aBuf_, 256 * 1024", "l1aBuf_, (Decode ? 384 : 256) * 1024")
    src = replace(src, "l1bBuf_, 256 * 1024", "l1bBuf_, (Decode ? 128 : 256) * 1024")
    marker = "    __aicore__ inline void ProjectSegmentsWithA2("
    src = replace(src, marker, method + marker)

    marker = "        const uint32_t kGrp = aicId % kDim;"
    return replace(src, marker, marker + """
        if (mDim == 1) {
            if (kGrp < activeKDim) {
                TPipe decodePipe;
                CubeHF32Engine<128, true> decoder;
                decoder.Init(&decodePipe);
                const uint32_t startK = kGrp * splitK;
                const uint32_t lenK = HC_DIM - startK < splitK ? HC_DIM - startK : splitK;
                decoder.RunDecode(
                    wsGm[startK], fnGm[startK],
                    wsGm[wsXTotal + wsZTotal + static_cast<uint64_t>(kGrp) * wsA2PerK],
                    wsGm[wsXTotal + static_cast<uint64_t>(kGrp) * wsZPerK], M, lenK);
                decoder.End();
                decodePipe.Destroy();
            } else {
                SyncAll<false>();
                SyncAll<false>();
            }
            return;
        }
""")


def fold_and_prefetch(src):
    # This is the same dependent-repeat idiom as v21 ReduceSumExact64.
    # Preserve the initial Adds(+0) and the order of every K term in each lane.
    marker = "class Split2DAivWorker {"
    src = replace(src, marker, """
__aicore__ inline void FoldKOrdered(
    const LocalTensor<float>& dst, const LocalTensor<float>& packed,
    uint32_t width, uint32_t parts)
{
    BinaryRepeatParams fold{1, 1, 1, 0, static_cast<uint8_t>(width / 8), 0};
    for (uint32_t lane = 0; lane < width; lane += NUM_PER_REP_FP32) {
        const uint32_t n = width - lane < NUM_PER_REP_FP32 ? width - lane : NUM_PER_REP_FP32;
        Add(dst[lane], packed[width + lane], dst[lane], n,
            static_cast<uint8_t>(parts - 1), fold);
    }
}

""" + marker)
    start = src.index("            for (uint32_t k = 1; k < activeKDim_; ++k) {")
    end = src.index("            event_t evVM2", start)
    src = replace(src, src[start:end], """            FoldKOrdered(metaUb_[META_Z_UB], zScratch, zBatch, activeKDim_);
            FoldKOrdered(metaUb_[META_A2_UB], a2Scratch, a2Batch, activeKDim_);
            PipeBarrier<PIPE_V>();
""")
    # Use the upper pool for compact partials. The whole pool is drained
    # across Phase A/B and after each B batch of this worker.
    src = replace(src, """            LocalTensor<float> zScratch = poolBytes_.ReinterpretCast<float>();
            LocalTensor<float> a2Scratch = poolBytes_[64 * 1024].ReinterpretCast<float>();""",
                  """            // X [0,64), Z [64,88), A2 [88,100) KiB (<= 24*8 rows).
            LocalTensor<float> zScratch = poolBytes_[64 * 1024].ReinterpretCast<float>();
            LocalTensor<float> a2Scratch = poolBytes_[88 * 1024].ReinterpretCast<float>();""")
    start = src.index("            LocalTensor<float> sIn = poolBytes_.ReinterpretCast<float>();", start)
    end = src.index("            Duplicate(metaUb_[META_SQ1_UB]", start)
    preload = src[start:end].rstrip()
    src = replace(src, preload, """            if (M_ > 256) {
""" + textwrap.indent(preload, "    ") + """
            }""")
    marker = """        if (numWaves_ == 1) {
            LoadMetaAndGammaOnce();"""
    return replace(src, marker, marker + """
            // Single-K-tile decode. Keep this row in the now-free low UB
            // during Cube work, out of the way of compact K reductions.
            if (M_ <= 256 && slotRowCap_ != 0) {
                const uint64_t rowX = static_cast<uint64_t>(slotRowStart_) * HC_DIM;
                LocalTensor<float> rowUb = poolBytes_.ReinterpretCast<float>();
                DataCopy(rowUb, wsGm_[rowX], 2 * HIDDEN_SIZE);
                SetFlag<HardEvent::MTE2_V>(evInReady_[0]);
                DataCopy(rowUb[2 * HIDDEN_SIZE], wsGm_[rowX + 2 * HIDDEN_SIZE], 2 * HIDDEN_SIZE);
                SetFlag<HardEvent::MTE2_V>(evInReady_[1]);
            }""")


def sinkhorn(src):
    # Eight tokens per block. Combine all eight adjacent pairs with one
    # strided repeat, then combine even and odd blocks within each row.
    start = src.index("    const BinaryRepeatParams pRowRed")
    end = src.index("    if (!doSoftmax)", start)
    src = replace(src, src[start:end], """    const BinaryRepeatParams adjacent{1, 2, 2, 8, 16, 16};
    const BinaryRepeatParams byRow{1, 1, 0, 4, 4, 1};
    if (doSoftmax) {
        Max(tmp, combMat, combMat[8], 64, 1, adjacent);
        PipeBarrier<PIPE_V>();
        Max(red, tmp, tmp[8], 32, 1, adjacent);
        PipeBarrier<PIPE_V>();
        Sub(combMat, combMat, red, 32, 4, byRow);
        PipeBarrier<PIPE_V>();
        Exp(combMat, combMat, 128);
        PipeBarrier<PIPE_V>();
    }
    Add(tmp, combMat, combMat[8], 64, 1, adjacent);
    PipeBarrier<PIPE_V>();
    Add(red, tmp, tmp[8], 32, 1, adjacent);
    PipeBarrier<PIPE_V>();
""")
    start = src.index("    Mul(combMat[0], combMat[0], red, 8, 4, pRowOp);")
    end = src.index("    PipeBarrier<PIPE_V>();", start)
    return replace(src, src[start:end], "    Mul(combMat, combMat, red, 32, 4, byRow);\n")


def build(v21: Path, out: Path):
    if out.resolve() == v21.resolve():
        raise ValueError("Use a separate output directory")
    file = "mk_p0_3_kernel.cpp"
    src = (v21 / file).read_text(encoding="utf-8")
    if hashlib.sha256(src.encode()).hexdigest() != "a19d90b76b53f292a417662b2fc265a98f604afca81d68cda50df31af365870b":
        raise ValueError("Expected the unmodified v21 kernel")
    src = sinkhorn(fold_and_prefetch(decode_cube(src)))
    out.mkdir(parents=True, exist_ok=True)
    for name in ("CMakeLists.txt", "mk_p0_3_binding.cpp"):
        shutil.copyfile(v21 / name, out / name)
    (out / file).write_bytes(src.encode())


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
