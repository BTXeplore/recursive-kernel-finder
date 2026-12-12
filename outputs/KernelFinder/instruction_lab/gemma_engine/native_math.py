"""SM89 matching schedule for the pinned b12774 float4 RMSNorm implementation."""
import ast

from ..ptx import Writer, immediate


class NativeRMSWriter(Writer):
    """Preserve the original two reductions and the rounding of the residual epilogue."""

    def operation(self, opcode, *operands, kind="f"):
        if opcode in ("add.rn.f32", "mul.rn.f32", "fma.rn.f32"):
            opcode = opcode.replace(".rn.", ".rn.ftz.")
        return super().operation(opcode, *operands, kind=kind)

    def sum_fma_products(self, mult_node):
        # The pinned nvcc build starts with y*y, then contracts x*x, z*z and w*w.
        # Four floats per lane. Inactive lanes have zero-initialized guarded loads.
        terms = [self.expression(mult_node.left, i) for i in range(4)]
        total = self.operation("mul.rn.f32", terms[1], terms[1])
        for i in (0, 2, 3):
            total = self.operation("fma.rn.f32", terms[i], terms[i], total)
        return total

    def expression(self, node, slot):
        # Only called after checking the exact source hash and kernel ABI in prepare.py.
        if node is self.trees["s"] or node is self.trees["t"]:
            product = node.args[0].left.args[0]
            total = self.reduce(product, False)
            rcp = self.operation("rcp.approx.ftz.f32", immediate(self.width))
            shifted = self.operation("fma.rn.f32", total, rcp, immediate(1e-6))
            return self.operation("rsqrt.approx.ftz.f32", shifted)
        if node is self.trees["r"]:
            scaled = self.operation("mul.rn.f32", self.value("x", slot), self.value("s", 0))
            return self.operation("fma.rn.f32", scaled, self.value("w1", slot), self.value("skip", slot))
        return super().expression(node, slot)


def emit(recipe, shapes, stages):
    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}
    code = [NativeRMSWriter(stage, trees, shapes, 3840, False, vector_io=True, block=1024,
                            use_fma=True).emit() for stage in stages]
    return "\n\n".join([".version 8.0\n.target sm_89\n.address_size 64", *code]) + "\n"
