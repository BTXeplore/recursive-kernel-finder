"""Emit PTX for FP32 row formulas using one 32-thread warp per row."""
import ast
from collections import Counter
import struct


WARP = 32
OPS = {ast.Add: "add.rn.f32", ast.Sub: "sub.rn.f32",
       ast.Mult: "mul.rn.f32", ast.Div: "div.rn.f32"}


def immediate(value):
    try:
        return "0f" + struct.pack(">f", value).hex()
    except (OverflowError, struct.error) as error:
        raise ValueError(f"constant outside the FP32 range: {value}") from error


class Writer:
    def __init__(self, stage, trees, shapes, width, instrument):
        self.stage = stage
        self.trees = trees
        self.shapes = shapes
        self.width = width
        self.slots = width // WARP
        self.instrument = instrument
        self.registers = Counter()
        self.lines = []
        self.pointers = {}
        self.values = {}
        self.reductions = {}

    def register(self, kind):
        number = self.registers[kind]
        self.registers[kind] += 1
        return f"%{kind}{number}"

    def line(self, instruction):
        self.lines.append(f"    {instruction};")

    def operation(self, opcode, *operands, kind="f"):
        result = self.register(kind)
        self.line(f"{opcode} {', '.join((result, *operands))}")
        return result

    def address(self, name, slot):
        axes = self.shapes[name]
        base = self.pointers[name]
        if not axes:
            return base
        index = self.row if axes == ["row"] else self.lane
        if axes == ["row", "feature"]:
            index = self.operation("mad.lo.u32", self.row, str(self.width), self.lane, kind="r")
        if "feature" in axes and slot:
            index = self.operation("add.u32", index, str(slot * WARP), kind="r")
        offset = self.operation("mul.wide.u32", index, "4", kind="rd")
        return self.operation("add.u64", base, offset, kind="rd")

    def value(self, name, slot):
        slot = slot if "feature" in self.shapes[name] else 0
        key = (name, slot)
        if key not in self.values:
            self.values[key] = self.operation("ld.global.f32", f"[{self.address(name, slot)}]")
        return self.values[key]

    def expression(self, node, slot):
        if isinstance(node, ast.Name):
            return self.value(node.id, slot)
        if isinstance(node, ast.Constant):
            return immediate(node.value)
        if isinstance(node, ast.UnaryOp):
            operand = self.expression(node.operand, slot)
            return self.operation("neg.f32", operand) if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp):
            return self.operation(OPS[type(node.op)], self.expression(node.left, slot),
                                  self.expression(node.right, slot))
        function = node.func.id
        if function == "rsqrt":
            return self.operation("rsqrt.approx.f32", self.expression(node.args[0], slot))
        if function not in ("sum", "mean") or node.args[1].value != "feature":
            raise ValueError(f"PTX backend does not support {ast.unparse(node)}")
        if node not in self.reductions:
            self.reductions[node] = self.reduce(node.args[0], function == "mean")
        return self.reductions[node]

    def reduce(self, expression, mean):
        # Sum a lane's features, then exchange partial sums within the warp.
        total = self.expression(expression, 0)
        for slot in range(1, self.slots):
            total = self.operation("add.rn.f32", total, self.expression(expression, slot))
        for distance in (16, 8, 4, 2, 1):
            bits = self.operation("mov.b32", total, kind="r")
            peer_bits = self.operation("shfl.sync.bfly.b32", bits, str(distance), "31",
                                       "0xffffffff", kind="r")
            peer = self.operation("mov.b32", peer_bits)
            total = self.operation("add.rn.f32", total, peer)
        if mean:
            total = self.operation("mul.rn.f32", total, immediate(1 / self.width))
        return total

    def write(self, name, slot):
        address = self.address(name, slot)
        opcode = "st.global.f32" if "feature" in self.shapes[name] else "@%p0 st.global.f32"
        self.line(f"{opcode} [{address}], {self.value(name, slot)}")

    def emit(self):
        parameters = [name for name in (*self.stage.reads, *self.stage.writes)]
        args = [f".param .u64 arg{index}" for index in range(len(parameters))]
        for index, name in enumerate(parameters):
            self.pointers[name] = self.operation("ld.param.u64", f"[arg{index}]", kind="rd")
        self.row = self.operation("mov.u32", "%ctaid.x", kind="r")
        self.lane = self.operation("mov.u32", "%tid.x", kind="r")
        self.line(f"setp.eq.u32 %p0, {self.lane}, 0")
        if self.instrument:
            args.append(".param .u64 cycle_buffer")
            cycle_pointer = self.operation("ld.param.u64", "[cycle_buffer]", kind="rd")
            start_cycle = self.operation("mov.u64", "%clock64", kind="rd")
        for name in self.stage.equations:
            self.lines.append(f"    // {name} = {ast.unparse(self.trees[name])}")
            length = self.slots if "feature" in self.shapes[name] else 1
            for slot in range(length):
                self.values[name, slot] = self.expression(self.trees[name], slot)
                if name in self.stage.writes:
                    self.write(name, slot)
        if self.instrument:
            end_cycle = self.operation("mov.u64", "%clock64", kind="rd")
            span = self.operation("sub.u64", end_cycle, start_cycle, kind="rd")
            offset = self.operation("mul.wide.u32", self.row, "8", kind="rd")
            address = self.operation("add.u64", cycle_pointer, offset, kind="rd")
            self.line(f"@%p0 st.global.u64 [{address}], {span}")
        self.line("ret")
        declarations = [f"    .reg .{datatype} %{kind}<{self.registers[kind]}>;"
                        for kind, datatype in (("r", "b32"), ("rd", "b64"), ("f", "f32"))
                        if self.registers[kind]]
        declarations.append("    .reg .pred %p0;")
        header = [f".visible .entry {self.stage.name}({', '.join(args)})", ".reqntid 32, 1, 1", "{"]
        return "\n".join([*header, *declarations, *self.lines, "}"])


def emit_module(recipe, report, shapes, stages, arch, instrument=False):
    dimensions = report["axis_sizes"]
    if set(dimensions) != {"row", "feature"}:
        raise ValueError("the PTX backend requires row and feature axes")
    # This teaching backend unrolls at most eight feature slots per lane.
    width = dimensions["feature"]
    if (width % WARP or width > 256 or dimensions["row"] * width >= 2**32
            or not all(axes in ([], ["row"], ["feature"], ["row", "feature"])
                       for axes in shapes.values())
            or any("row" not in step["axes"] for step in report["steps"])):
        raise ValueError("use 32–256 features in multiples of 32, with row-dependent equations")
    trees = {name: ast.parse(source, mode="eval").body for name, source in recipe["equations"]}
    kernels = [Writer(stage, trees, shapes, width, instrument).emit() for stage in stages]
    return "\n\n".join([f".version 8.0\n.target {arch}\n.address_size 64", *kernels]) + "\n"
