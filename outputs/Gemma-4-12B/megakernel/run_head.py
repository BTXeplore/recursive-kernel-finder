"""Run a real Gemma 4 output-head CUDA megakernel using the local b12774 runtime.

python run_head.py --prompt "用一句话解释显存带宽。"
python run_head.py --audit measurements.json
The experimental decoder uses greedy token selection, a single sequence, and
the text model. The server in the parent directory also supports sampling.
The original workspace includes NumPy, CuPy/CUDA 12, NVRTC, GGUF and PyYAML.
An independent Windows x64 installation requires those Python/CUDA packages.
"""
import argparse
import ctypes as ct
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent.parent / "work"
RUNTIME = ROOT / "runtime"
MODEL = ROOT / "models/gemma-4-12b-it-qat-q4_0.gguf"
for folder in (WORK / "boundary_deps", WORK / "compiler_deps"):
    if folder.is_dir():
        sys.path.append(str(folder))
bins = [RUNTIME]
wheels = WORK / "boundary_deps" / "nvidia"
if wheels.is_dir():
    bins.extend(wheels.glob("*/bin"))
    os.environ.setdefault("CUDA_PATH", str(wheels / "cuda_runtime"))
    os.environ.setdefault("CUPY_CACHE_DIR", str(WORK / "boundary_cache"))
os.environ["PATH"] = os.pathsep.join([*(str(p) for p in bins), os.environ.get("PATH", "")])
handles = [os.add_dll_directory(str(p)) for p in bins]
import cupy as cp
import gguf
import numpy as np

H, V = 3840, 262144
PROMPTS = [
    "你是一位物理老师。用中文讲清楚为什么自行车在转弯时需要倾斜，再举两个日常例子。",
    "给我写一个 Python 生成器，按大小分批读取迭代器，包含边界检查、完整代码和两个例子。",
    "请逐项比较归并排序、快速排序和堆排序的时间、空间和稳定性，用中文详细解释原因。",
]
I32 = ct.POINTER(ct.c_int32)
F32 = ct.POINTER(ct.c_float)


class Transformer:
    def __init__(self):
        self.api = ct.CDLL(str(HERE / "head_host.dll"))
        signatures = {
            "head_open": ([ct.c_char_p, ct.c_char_p], ct.c_int),
            "head_context": ([ct.c_int], ct.c_int), "head_reset": ([], None), "head_set_embeddings": ([ct.c_int], None),
            "head_tokenize": ([ct.c_char_p, ct.c_int, I32, ct.c_int, ct.c_int], ct.c_int),
            "head_decode": ([I32, ct.c_int], ct.c_int), "head_hidden": ([], F32),
            "head_logits": ([], F32), "head_is_end": ([ct.c_int], ct.c_int),
            "head_piece": ([ct.c_int, ct.c_void_p, ct.c_int], ct.c_int),
            "head_close": ([], None),
        }
        for name, (types, result) in signatures.items():
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = types, result
        if self.api.head_open(str(MODEL).encode(), str(RUNTIME).encode()) != H:
            raise RuntimeError("Could not load the expected 3840-dimensional Gemma model")

    def context(self, custom):
        if self.api.head_context(int(custom)) != 0:
            raise RuntimeError("Context initialization failed")

    def tokens(self, prompt):
        text = f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>".encode()
        ids = np.empty(len(text) + 16, dtype=np.int32)
        n = self.api.head_tokenize(text, len(text), ids.ctypes.data_as(I32), len(ids), 1)
        if n <= 0 or n > 8000:
            raise ValueError("Prompt is empty or exceeds the local context budget")
        return ids[:n]

    def feed(self, ids):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        for start in range(0, len(ids), 512):
            chunk = ids[start:start + 512]
            if self.api.head_decode(chunk.ctypes.data_as(I32), len(chunk)) != 0:
                raise RuntimeError("llama_decode failed")

    def hidden(self):
        ptr = self.api.head_hidden()
        if not ptr:
            raise RuntimeError("Missing LAST-pooled hidden state")
        return np.ctypeslib.as_array(ptr, shape=(H,))

    def logits(self):
        return np.ctypeslib.as_array(self.api.head_logits(), shape=(V,))

    def prefill(self, ids, custom):
        # Prime the KV cache along exactly the ordinary generation path. LAST
        # pooling is enabled only for decoding subsequent individual tokens.
        self.api.head_reset()
        if custom: self.api.head_set_embeddings(0)
        self.feed(ids)
        first = int(self.logits().argmax())
        if custom: self.api.head_set_embeddings(1)
        return first

    def text(self, ids):
        out = bytearray()
        buf = ct.create_string_buffer(4096)
        for token in ids:
            n = self.api.head_piece(token, buf, len(buf))
            if n < 0: raise RuntimeError("Insufficient output buffer for token")
            out.extend(buf.raw[:n])
        return out.decode("utf-8", errors="replace")


class OutputHead:
    def __init__(self, explore):
        reader = gguf.GGUFReader(MODEL)
        tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
        if list(tensor.shape) != [H, V] or tensor.tensor_type.name != "Q6_K":
            raise ValueError("This kernel requires the Q6_K head in Google's 12B QAT file")
        self.cap = np.float32(reader.fields["gemma4.final_logit_softcapping"].contents())
        self.raw = cp.asarray(np.memmap(MODEL, mode="r", dtype=np.uint8, offset=tensor.data_offset,
                                        shape=(tensor.n_bytes,)))
        module = cp.RawModule(code=(HERE / "output_head.cu").read_text(encoding="utf-8"),
                              options=("--std=c++14",))
        self.kernel = module.get_function("greedy_head")
        if explore:
            self.words = cp.empty((V, H // 4), dtype=cp.int32)
            self.scales = cp.empty((V, H // 16), dtype=cp.float32)
            module.get_function("pack_head")(((self.words.size + 255) // 256,), (256,),
                                               (self.raw, self.words, self.scales))
        else:
            # Pointers satisfy the signature; the compact dispatch ignores them.
            self.words = cp.empty(1, dtype=cp.int32)
            self.scales = cp.empty(1, dtype=cp.float32)
        self.x = cp.empty(H, cp.float32)
        self.sm = cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]
        self.scores = cp.empty(self.sm * 16, cp.float32)
        self.ids = cp.empty(self.sm * 16, cp.int32)
        self.counter = cp.zeros(1, cp.uint32)
        self.answer = cp.empty(1, cp.int32)
        self.audit_logits = cp.empty(V, cp.float32)
        cp.cuda.Device().synchronize()
        self.config = (0, 256, 16)

    def launch(self, config, audit=False):
        packed, threads, blocks_per_sm = config
        self.kernel((self.sm * blocks_per_sm,), (threads,),
                    (self.x, self.raw, self.words, self.scales, np.int32(packed), self.cap,
                     self.scores, self.ids, self.counter, self.answer, self.audit_logits, np.int32(audit)))

    def select(self, hidden, audit=False):
        self.x.set(hidden)
        self.launch(self.config, audit)
        return int(self.answer.get()[0])

    def tune(self, hidden):
        self.x.set(hidden)
        variants = [(p,t,b) for p in (0,1) for t in (128,256) for b in (2,8,16)]
        samples = {c: [] for c in variants}
        start, end = cp.cuda.Event(), cp.cuda.Event()
        for rep in range(6):
            random.Random(rep).shuffle(variants)
            for cfg in variants:
                start.record()
                self.launch(cfg)
                end.record()
                end.synchronize()
                if rep: samples[cfg].append(float(cp.cuda.get_elapsed_time(start,end)))
        self.config = min(samples, key=lambda c: statistics.median(samples[c]))
        return {str(c): statistics.median(v) for c,v in samples.items()}


def audit(transformer, head, steps):
    inputs = [transformer.tokens(p) for p in PROMPTS]
    transformer.context(False)
    oracle, snapshots, initial = [], [], []
    for prompt in inputs:
        token = transformer.prefill(prompt, False)
        initial.append(token)
        ids = []
        for index in range(steps):
            transformer.feed([token])
            reference = transformer.logits()
            if index == 0: snapshots.append(reference.copy())
            token = int(reference.argmax())
            ids.append(token)
        oracle.append(ids)
    transformer.context(True)
    first = transformer.prefill(inputs[0], True)
    transformer.feed([first])
    tuning = head.tune(transformer.hidden())
    errors, matches, all_close = [], 0, []
    for prompt, first, expected, logits in zip(inputs, initial, oracle, snapshots):
        if transformer.prefill(prompt, True) != first:
            raise RuntimeError("The shared native prefill disagreed with the oracle")
        for index, (previous, correct) in enumerate(zip([first]+expected[:-1], expected)):
            transformer.feed([previous])
            token = head.select(transformer.hidden(), audit=index == 0)
            if index == 0:
                measured = head.audit_logits.get()
                errors.append(float(np.max(np.abs(measured - logits))))
                all_close.append(bool(np.allclose(measured, logits, rtol=0.0001, atol=0.003)))
            matches += token == correct
    # A complete prompt and a single-token decode can select different matrix
    # implementations. Isolate the change to the head using the *same* input
    # vector as the native projection at three actual single-token positions.
    transformer.context(2)
    same_hidden = []
    for prompt, expected in zip(inputs, oracle):
        transformer.api.head_reset()
        transformer.feed(prompt)
        transformer.feed([expected[0]])
        reference = transformer.logits().copy()
        hidden = transformer.hidden()
        head.select(hidden, audit=True)
        alternative = head.audit_logits.get()
        delta = np.abs(alternative-reference)
        same_hidden.append({"max_abs_logits_error":float(delta.max()),
                            "mean_abs_logits_error":float(delta.mean()),
                            "native_top1":int(reference.argmax()),"custom_top1":int(alternative.argmax())})
    # Balanced order; prefill, graph setup and an unmeasured warm-up are outside TPOT.
    rates = {False: [], True: []}
    for custom in (False, True, True, False):
        transformer.context(custom)
        for index in (-1, 0, 1, 2):
            prompt = inputs[max(index, 0)]
            token = transformer.prefill(prompt, custom)
            start = time.perf_counter()
            for _ in range(8 if index < 0 else steps):
                transformer.feed([token])
                token = head.select(transformer.hidden()) if custom else int(transformer.logits().argmax())
            if index >= 0: rates[custom].append(steps / (time.perf_counter() - start))
    return {"decode_steps": steps, "prompts": PROMPTS, "token_matches": int(matches),
            "token_total": steps * len(PROMPTS), "prefill": "native for both; all measured decode steps follow the shared first token",
            "first_decode_full_vocab_max_abs_error":errors,
            "first_decode_full_vocab_all_close":all_close, "native_decode_tok_s":rates[False],
            "region_megakernel_decode_tok_s":rates[True], "head_only_median_ms":tuning,
            "chosen_packed_threads_blocks_per_sm":head.config,"same_hidden_decode_checks":same_hidden}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", type=Path)
    group.add_argument("--prompt")
    parser.add_argument("--tokens",type=int,default=64)
    args=parser.parse_args()
    if not 2 <= args.tokens <= 1024: parser.error("--tokens must be 2 to 1024")
    required_gib = 9.5 if args.audit else 8.5
    if cp.cuda.Device().mem_info[0] < required_gib * 2**30:
        raise SystemExit(f"This mode needs {required_gib} GiB free at launch; stop the local server first.")
    transformer=Transformer()
    try:
        head=OutputHead(explore=bool(args.audit))
        if args.audit:
            report=audit(transformer,head,args.tokens)
            args.audit.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
            print(json.dumps({k:v for k,v in report.items() if k not in ('prompts','head_only_median_ms')},
                             ensure_ascii=False),flush=True)
        else:
            transformer.context(True)
            prompt=transformer.tokens(args.prompt)
            if len(prompt)+args.tokens>8192: raise ValueError("Context budget exceeded")
            first = transformer.prefill(prompt, True)
            ids = [] if transformer.api.head_is_end(first) else [first]
            if ids: transformer.feed([first])
            for _ in range(args.tokens - 1 if ids else 0):
                token=head.select(transformer.hidden())
                if transformer.api.head_is_end(token): break
                ids.append(token)
                transformer.feed([token])
            print(transformer.text(ids),flush=True)
    finally:
        transformer.api.head_close()


if __name__ == "__main__":
    main()
