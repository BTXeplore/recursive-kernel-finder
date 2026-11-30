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
    def __init__(self, stage, trees, shapes, width, instrument,
                 reduction_rules=None, profile_reductions=False, vector_io=False):
        self.stage = stage
        self.trees = trees
        self.shapes = shapes
        self.width = width
        self.slots = width // WARP
        self.instrument = instrument
        self.reduction_rules = reduction_rules or {}
        self.profile_reductions = profile_reductions
        self.vector_io = vector_io
        self.reduction_index = 0
        self.reduction_spans = []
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
        lane_column = self.lane
        if self.vector_io and "feature" in axes:
            lane_column = self.operation("shl.b32", self.lane, "2", kind="r")
        index = self.row if axes == ["row"] else lane_column
        if axes == ["row", "feature"]:
            index = self.operation("mad.lo.u32", self.row, str(self.width), lane_column, kind="r")
        if "feature" in axes and slot:
            index = self.operation("add.u32", index, str(slot * WARP), kind="r")
        offset = self.operation("mul.wide.u32", index, "4", kind="rd")
        return self.operation("add.u64", base, offset, kind="rd")

    def value(self, name, slot):
        slot = slot if "feature" in self.shapes[name] else 0
        key = (name, slot)
        if key not in self.values:
            if self.vector_io and "feature" in self.shapes[name]:
                first = slot - slot % 4
                registers = [self.register("f") for _ in range(4)]
                target = "{" + ", ".join(registers) + "}"
                self.line(f"ld.global.v4.f32 {target}, [{self.address(name, first)}]")
                for offset, register in enumerate(registers):
                    self.values[name, first + offset] = register
            else:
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

    def sum_values(self, values):
        values = iter(values)
        total = next(values)
        for value in values:
            total = self.operation("add.rn.f32", total, value)
        return total

    def reduce(self, expression, mean):
        # Sum a lane's features, then exchange partial sums within the warp.
        index = self.reduction_index
        self.reduction_index += 1
        rule = self.reduction_rules.get(index, "serial")
        if self.profile_reductions:
            start = self.operation("mov.u64", "%clock64", kind="rd")
        terms = (self.expression(expression, slot) for slot in range(self.slots))
        if rule == "terms-first":
            total = self.sum_values(list(terms))
        elif rule == "pairwise":
            level = list(terms)
            while len(level) > 1:
                pairs = zip(level[::2], level[1::2])
                odd_tail = level[-1:] if len(level) % 2 else []
                level = [self.operation("add.rn.f32", left, right)
                         for left, right in pairs] + odd_tail
            total = level[0]
        else:
            total = self.sum_values(terms)
        shuffle = "down" if rule == "down-broadcast" else "bfly"
        for distance in (16, 8, 4, 2, 1):
            bits = self.operation("mov.b32", total, kind="r")
            peer_bits = self.operation(f"shfl.sync.{shuffle}.b32", bits, str(distance), "31",
                                       "0xffffffff", kind="r")
            peer = self.operation("mov.b32", peer_bits)
            total = self.operation("add.rn.f32", total, peer)
        if shuffle == "down":
            bits = self.operation("mov.b32", total, kind="r")
            root = self.operation("shfl.sync.idx.b32", bits, "0", "31", "0xffffffff", kind="r")
            total = self.operation("mov.b32", root)
        if mean:
            total = self.operation("mul.rn.f32", total, immediate(1 / self.width))
        if self.profile_reductions:
            end = self.operation("mov.u64", "%clock64", kind="rd")
            self.reduction_spans.append(self.operation("sub.u64", end, start, kind="rd"))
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
        if self.instrument or self.profile_reductions:
            args.append(".param .u64 cycle_buffer")
            cycle_pointer = self.operation("ld.param.u64", "[cycle_buffer]", kind="rd")
        if self.instrument:
            start_cycle = self.operation("mov.u64", "%clock64", kind="rd")
        for name in self.stage.equations:
            self.lines.append(f"    // {name} = {ast.unparse(self.trees[name])}")
            feature = "feature" in self.shapes[name]
            length = self.slots if feature else 1
            for slot in range(length):
                self.values[name, slot] = self.expression(self.trees[name], slot)
                if name not in self.stage.writes:
                    continue
                if self.vector_io and feature:
                    if slot % 4 == 3:
                        first = slot - 3
                        values = ", ".join(self.value(name, i) for i in range(first, slot + 1))
                        self.line(f"st.global.v4.f32 [{self.address(name, first)}], {{{values}}}")
                else:
                    self.write(name, slot)
        if self.instrument:
            end_cycle = self.operation("mov.u64", "%clock64", kind="rd")
            span = self.operation("sub.u64", end_cycle, start_cycle, kind="rd")
            offset = self.operation("mul.wide.u32", self.row, "8", kind="rd")
            address = self.operation("add.u64", cycle_pointer, offset, kind="rd")
            self.line(f"@%p0 st.global.u64 [{address}], {span}")
        if self.profile_reductions:
            stride = str(len(self.reduction_spans) * 8)
            offset = self.operation("mul.wide.u32", self.row, stride, kind="rd")
            address = self.operation("add.u64", cycle_pointer, offset, kind="rd")
            for index, span in enumerate(self.reduction_spans):
                self.line(f"@%p0 st.global.u64 [{address}+{8 * index}], {span}")
        self.line("ret")
        declarations = [f"    .reg .{datatype} %{kind}<{self.registers[kind]}>;"
                        for kind, datatype in (("r", "b32"), ("rd", "b64"), ("f", "f32"))
                        if self.registers[kind]]
        declarations.append("    .reg .pred %p0;")
        header = [f".visible .entry {self.stage.name}({', '.join(args)})", ".reqntid 32, 1, 1", "{"]
        return "\n".join([*header, *declarations, *self.lines, "}"])


def emit_module(recipe, report, shapes, stages, arch, instrument=False,
                reduction_rules=None, profile_reductions=False, vector_io=False):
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
    if instrument and profile_reductions:
        raise ValueError("stage and reduction probes use separate cycle buffers")
    if vector_io and width % (4 * WARP):
        raise ValueError("vector I/O requires a row width divisible by 128")
    allowed_rules = {"serial", "terms-first", "pairwise", "down-broadcast"}
    if reduction_rules and not set(reduction_rules.values()) <= allowed_rules:
        raise ValueError("unsupported reduction scheduling rule")
    kernels = [Writer(stage, trees, shapes, width, instrument, reduction_rules,
                      profile_reductions, vector_io).emit() for stage in stages]
    return "\n\n".join([f".version 8.0\n.target {arch}\n.address_size 64", *kernels]) + "\n"
