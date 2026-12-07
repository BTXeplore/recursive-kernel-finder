"""Compile G42 Vector kernels for a specified Ascend SoC without a device."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .project import FEATURES, OUTPUTS, RMS_EPS, TILES


def compile_variants(args):
    import triton
    from triton.backends.ascend import compiler as ascend_compiler
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from .rms_widen import _reduce_scale, _rms_widen, _widen_partial

    target = GPUTarget("npu", args.arch, 0)
    report = {"arch": args.arch, "triton": triton.__version__, "arch_source": "explicit_offline_target",
              "variants": {}}
    kernel_source = Path(__file__).with_name("rms_widen.py").read_bytes().replace(b"\r\n", b"\n")
    report["source_sha256"] = hashlib.sha256(kernel_source).hexdigest()

    def compile_one(variant, fn, pointers, constants):
        signature = dict(zip(fn.arg_names, pointers))
        signature.update({key: "constexpr" for key in constants})
        try:
            compiled = triton.compile(ASTSource(fn, signature, constexprs=constants), target=target)
            result = {"status": "compiled", "artifacts": {}}
            for name, artifact in compiled.asm.items():
                raw = artifact.encode("utf-8") if isinstance(artifact, str) else bytes(artifact)
                result["artifacts"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        except Exception as exc:
            result = {"status": "compile_error", "error": f"{type(exc).__name__}: {exc}"[-5000:]}
        report["variants"][variant] = result
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(variant, result["status"], ",".join(result.get("artifacts", {})), flush=True)

    # The FlagTree A2/A3 lowering asks the driver for the SoC again when
    # building the BiSheng arguments. Supply the target only in this process.
    soc = SimpleNamespace(get_arch=lambda: args.arch)
    with patch.object(ascend_compiler, "NPUUtils", return_value=soc):
        for tile in args.tile:
            shards = triton.cdiv(FEATURES, tile)
            compile_one(f"row_k{tile}", _rms_widen, ("*bf16", "*fp32", "*fp32"),
                        {"WIDTH": FEATURES, "TILE": tile, "EPS": RMS_EPS})
            compile_one(f"split_k{tile}", _widen_partial, ("*bf16", "*fp32", "*fp32"),
                        {"WIDTH": FEATURES, "TILE": tile, "SHARDS": shards})
            compile_one(f"scale_s{shards}", _reduce_scale, ("*fp32", "*fp32", "*fp32"),
                        {"WIDTH": FEATURES, "OUTPUTS": OUTPUTS, "SHARDS": shards, "EPS": RMS_EPS,
                         "SHARD_PAD": triton.next_power_of_2(shards), "OUTPUT_PAD": triton.next_power_of_2(OUTPUTS)})

    return all(result["status"] == "compiled" for result in report["variants"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--tile", nargs="+", type=int, choices=TILES, default=TILES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return 0 if compile_variants(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
