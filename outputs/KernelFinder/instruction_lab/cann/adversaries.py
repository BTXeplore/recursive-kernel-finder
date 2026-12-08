"""Concrete precision and topology challenges. These are model counterexamples, not NPU executions."""
from .fixtures import residual
from .multi import proposals
from .records import DATA, read, write_json


def quantized_cancellation(anchor):
    import numpy as np
    first = np.array([2048, anchor, 0, 0], dtype=np.float16)
    other = np.array([1, 0, 0, 0], dtype=np.float16)
    residual_row = np.array([-2048, 0, 0, 0], dtype=np.float16)
    staged_x = (first + other).astype(np.float32) + residual_row.astype(np.float32)
    reordered_x = (first.astype(np.float32) + residual_row.astype(np.float32)) + other.astype(np.float32)
    def outputs(x):
        inverse = np.float32(1) / np.sqrt(np.mean(x*x, dtype=np.float32) + np.float32(1e-6))
        y = (x * inverse).astype(np.float16)
        val = y.astype(np.float32)
        scale = np.max(np.abs(val)) / np.float32(127)
        q = np.rint(val / (scale if scale else np.float32(1))).astype(np.int8)
        return {"x": x.astype(np.float16).tolist(), "y": y.tolist(), "scale": float(scale), "q": q.tolist()}
    return {"x1": [first.tolist(), other.tolist()], "x2": residual_row.tolist(), "gamma": [1]*4,
            "epsilon": 1e-6, "rounding": "nearest-even; identical FP16 y store before quantization",
            "source_order": outputs(staged_x), "public_accumulation_order": outputs(reordered_x)}


def witnesses():
    import numpy as np
    f16, f32 = np.float16, np.float32
    a = np.array([[2048, 1]], dtype=f16)
    b = np.ones((2, 1), dtype=f16)
    wide = np.matmul(a.astype(f32), b.astype(f32))[0, 0]
    early, late = float(f16(f16(wide) + f16(-2048))), float(f16(wide + f32(-2048)))
    product = f32(f16(1 + 2**-10)) * f32(f16(1 - 2**-10))
    narrow_mul = float(f16(f16(product) - f16(1)))
    fused_mul = float(f16(product - f32(1)))
    row = np.array([0, 1, 3], dtype=f32)
    normalized = (row - np.mean(row)) / np.sqrt(np.var(row) + f32(1e-5))
    downcast = normalized.astype(f16).astype(f32)
    v = read(DATA / "profiles.json")["MultiAddRmsNormDynamicQuant"]["variants"]
    g = residual(0, 1, (1, 2, 4))
    with_view, = proposals(g, v, "Ascend910B")
    fan = residual(0, 1, None)
    fan.observe(*fan.outputs, "r.1")
    with_rstd, = proposals(fan, v, "Ascend910B")
    return {
        "MatMulBiasAdd": {"matrix": [[2048, 1]], "column": [[1], [1]], "bias": -2048,
                          "store_before_bias": early, "bias_before_store": late},
        "MatMulReshapeBiasAdd": {"same_accumulator_witness": [early, late], "source_product_shape": [4, 2],
                                 "view": [2, 4], "bias": [0, 1, 2, 3], "original_feature_axis": 2,
                                 "failure": "cannot push length-four bias onto a length-two axis"},
        "MulAddN": {"x1": float(f16(1 + 2**-10)), "scalar": float(f16(1 - 2**-10)), "x2": -1,
                    "rounded_product_then_sum": narrow_mul, "wide_product_then_sum": fused_mul},
        "AddLayerNorm": {"input_row": row.tolist(), "epsilon": 1e-5, "stored_f32": normalized.tolist(),
                         "stored_f16_as_f32": downcast.tolist(),
                         "different_features": int(np.count_nonzero(normalized != downcast))},
        "MultiAddRmsNormDynamicQuant": {"quantized_cancellation": [quantized_cancellation(v) for v in (0, 0.5)],
                                        "shape_losing_candidate": {"graph": g.record(), "result": with_view},
                                        "missing_rstd_candidate": {"graph": fan.record(), "result": with_rstd}}
    }


if __name__ == "__main__":
    write_json(DATA / "adversaries.json", witnesses())
