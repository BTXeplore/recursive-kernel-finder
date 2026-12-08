"""Predeclared CPU controls, independent of the extracted profile JSON and search implementation."""
from .ir import Graph, Tensor

SPLITS = {"residual_normalization": "extraction", "matrix_epilogue": "held_out",
          "variadic_product_sum": "held_out", "cross_family": "unseen"}


def residual(adds, smooth, view, shape=(2, 4), dtype="f16", epsilon=1e-6):
    data = Tensor(shape, dtype)
    weight = Tensor(shape[-1:], dtype)
    inputs = {f"a{i}": data for i in range(adds + 1)}
    inputs.update(res=data, w=weight)
    inputs.update({f"s{i}": weight for i in range(smooth)})
    g = Graph(inputs)
    value = "a0"
    for i in range(1, adds + 1):
        value, = g.emit(f"n{i}", "add", value, f"a{i}")
    y, _, x = g.emit("r", "rms_add", value, "res", "w", epsilon=epsilon)
    if view is not None:
        y, = g.emit("v", "view", y, shape=view)
    q, sc = g.emit("q", "quant_rows", y, *(("s0",) if smooth else ()))
    if smooth == 2:
        q2, sc2 = g.emit("q2", "quant_rows", y, "s1")
        return g.observe(q, q2, x, y, sc, sc2)
    return g.observe(q, x, y, sc)


def layer(shape=(2, 4), dtype="f16"):
    a, b = Tensor(shape, dtype), Tensor(shape[-1:], dtype)
    g = Graph({"x": a, "z": a, "gamma": b, "beta": b})
    r, = g.emit("r", "add", "x", "z")
    y, m, v = g.emit("n", "layer_norm", r, "gamma", "beta", epsilon=1e-5)
    return g.observe(y, m, v, r)


def matrix(with_view, shape=(4, 6, 8), dtype="f32"):
    m, k, n = shape
    g = Graph({"x": Tensor((m, k), dtype), "w": Tensor((k, n), dtype), "bias": Tensor((n,), dtype)})
    t, = g.emit("m", "matmul", "x", "w")
    if with_view:
        t, = g.emit("v", "view", t, shape=(1, m, n))
    y, = g.emit("b", "bias_add", t, "bias")
    return g.observe(y)


def products(count, width=4, dtype="f32"):
    if count == 2:
        d = Tensor((2, width), dtype)
        g = Graph({"a": d, "b": Tensor((), dtype), "c": d})
        p, = g.emit("p", "mul", "a", "b")
        z, = g.emit("z", "sum_n", p, "c")
    else:
        inputs = {}
        for i in range(count):
            inputs[f"a{i}"] = Tensor((1, 2, 1), dtype)
            inputs[f"b{i}"] = Tensor((1, 1, width), dtype)
        g = Graph(inputs)
        values = [g.emit(f"p{i}", "mul", f"a{i}", f"b{i}")[0] for i in range(count)]
        z, = g.emit("z", "sum_n", *values)
    return g.observe(z)


def mixed(seed):
    # These compositions are defined without vendor pattern names, replacements or a rule catalog.
    m, k, n = 2 + seed % 3, 3, 4 + seed % 4
    dtype = ("f16", "bf16", "f32")[seed % 3]
    d, w = Tensor((m, n), dtype), Tensor((n,), dtype)
    g = Graph({"a": Tensor((m, k), dtype), "b": Tensor((k, n), dtype), "z": d, "s": w, "w": w})
    h, = g.emit("p", "matmul", "a", "b")
    if seed % 2:
        h, = g.emit("bias", "bias_add", h, "s")
    t, = g.emit("m", "mul", h, "s")
    if seed % 3 == 1:
        t, = g.emit("residual", "sum_n", t, "z", h)
    y, _, x = g.emit("r", "rms_add", t, "z", "w", epsilon=1e-6)
    q, scale = g.emit("q", "quant_rows", y, "s")
    return g.observe(q, x, scale, h) if seed % 2 else g.observe(q, y, scale)
