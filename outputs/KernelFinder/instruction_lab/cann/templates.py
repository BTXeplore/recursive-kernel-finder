"""Concrete reference subgraphs for the reviewed subset of the remaining four profiles."""
def node(op, inputs, arity=1):
    return {"op": op, "inputs": list(inputs), "arity": arity}


def sample_templates(profile):
    def template(lhs, rhs, mapping, case):
        return {"id": case, "nodes": lhs, "replacement_nodes": rhs, "source_to_replacement": mapping,
                "status": "topology_only", "vendor_equivalence": "unresolved"}
    if profile in ("MatMulBiasAdd", "MatMulReshapeBiasAdd"):
        view = profile == "MatMulReshapeBiasAdd"
        for epilogue in ("bias_add", "add"):
            for swap in ([False, True] if epilogue == "add" else [False]):
                src = [node("matmul", ("a", "b"))]
                dst = [node("matmul_with_bias", ("a", "b", "bias"))]
                if view:
                    src.append(node("view", ("0.0", "shape")))
                    dst.append(node("view", ("0.0", "shape")))
                mat = f"{len(src)-1}.0"
                src.append(node(epilogue, ("bias", mat) if swap else (mat, "bias")))
                yield template(src, dst, {f"{len(src)-1}.0": f"{len(dst)-1}.0"}, f"{epilogue}-swap{int(swap)}")
    elif profile == "AddLayerNorm":
        src = [node("add", ("x", "residual")), node("layer_norm", ("0.0", "gamma", "beta"), 3)]
        dst = [node("add_layer_norm", ("x", "residual", "gamma", "beta"), 4)]
        yield template(src, dst, {"1.0": "0.0", "1.1": "0.1", "1.2": "0.2", "0.0": "0.3"}, "same-storage-no-cast")
    elif profile == "MulAddN":
        yield template([node("mul", ("x", "scalar")), node("sum_n", ("0.0", "residual"))],
                       [node("scalar_product_add", ("x", "residual", "scalar"))], {"1.0": "0.0"}, "two-operands")
        for count in range(3, 17):
            xs = [f"a{i}" for i in range(count)]
            ys = [f"b{i}" for i in range(count)]
            src = [node("mul", (x, y)) for x, y in zip(xs, ys)]
            src.append(node("sum_n", [f"{i}.0" for i in range(count)]))
            yield template(src, [node("sum_products", xs + ys)], {f"{count}.0": "0.0"}, f"{count}-products")
