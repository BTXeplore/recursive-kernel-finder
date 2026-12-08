"""Emit PTX for FP32 row formulas across single-warp or multi-warp CTAs with 128-bit vector I/O and FMA."""
import ast
from collections import Counter
from math import ceil
import struct


WARP = 32
ALLOWED_BLOCKS = (32, 64, 128, 256, 512)
MAX_SLOTS_PER_THREAD = 32
LOG2_E = 1.4426950408889634
FP32_MIN_NORMAL = 1.1754943508222875e-38
OPS = {ast.Add: "add.rn.f32", ast.Sub: "sub.rn.f32",
       ast.Mult: "mul.rn.f32", ast.Div: "div.rn.f32"}


def immediate(value):
    try:
        encoded = struct.pack(">f", value)
    except (OverflowError, struct.error) as error:
        raise ValueError(f"constant outside the FP32 range: {value}") from error
    if value and abs(value) < FP32_MIN_NORMAL:
        # The FP64 reference keeps tiny constants that FP32 would flush or denormalize.
        raise ValueError(f"nonzero constant below the normal FP32 range: {value}")
    return "0f" + encoded.hex()


class Writer:
    def __init__(self, stage, trees, shapes, width, instrument,
                 reduction_rules=None, profile_reductions=False,
                 vector_io=False, block=WARP, use_fma=False):
        self.stage = stage
        self.trees = trees
        self.shapes = shapes
        self.width = width
        self.block = block
        self.warps = block // WARP
        self.vector_io = vector_io
        self.use_fma = use_fma
        if vector_io:
            self.vec_cols = width // 4
            self.vec_groups = ceil(self.vec_cols / block)
            self.slots = self.vec_groups * 4
            self.has_tail = (self.vec_cols % block) != 0
        else:
            self.vec_cols = 0
            self.vec_groups = 0
            self.slots = ceil(width / block)
            self.has_tail = (width % block) != 0
        self.instrument = instrument
        self.reduction_rules = reduction_rules or {}
        self.profile_reductions = profile_reductions
        self.reduction_index = 0
        self.reduction_spans = []
        self.uses_shared = False
        self.shared_barriers_used = 0
        self.registers = Counter()
        self.lines = []
        self.pointers = {}
        self.values = {}
        self.reductions = {}
        self.byte_offsets = {}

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

    def slot_guard(self, slot):
        """Return predicate register if this slot can be out-of-bounds, else None."""
        if not self.has_tail:
            return None
        if self.vector_io:
            group = slot // 4
            return self.tail_pred if group == self.vec_groups - 1 else None
        return self.tail_pred if slot == self.slots - 1 else None

    def byte_offset(self, axes, slot):
        """Compute and CSE the 64-bit byte offset for a tensor shape and slot/vector group."""
        axes_key = tuple(axes)
        group = slot // 4 if (self.vector_io and "feature" in axes) else slot
        key = (axes_key, group)
        if key in self.byte_offsets:
            return self.byte_offsets[key]

        if axes == ["row"]:
            offset = self.operation("mul.wide.u32", self.row, "4", kind="rd")
        elif self.vector_io and "feature" in axes:
            if group:
                vec_idx = self.operation("add.u32", self.tid, str(group * self.block), kind="r")
            else:
                vec_idx = self.tid
            if axes == ["row", "feature"]:
                # row * vec_cols + vec_idx, then * 16 bytes
                linear_vec = self.operation("mad.lo.u32", self.row, str(self.vec_cols), vec_idx, kind="r")
            else:
                linear_vec = vec_idx
            offset = self.operation("mul.wide.u32", linear_vec, "16", kind="rd")
        else:
            if group:
                col = self.operation("add.u32", self.tid, str(group * self.block), kind="r")
            else:
                col = self.tid
            if axes == ["row", "feature"]:
                linear = self.operation("mad.lo.u32", self.row, str(self.width), col, kind="r")
            else:
                linear = col
            offset = self.operation("mul.wide.u32", linear, "4", kind="rd")

        self.byte_offsets[key] = offset
        return offset

    def address(self, name, slot):
        axes = self.shapes[name]
        base = self.pointers[name]
        if not axes:
            return base
        return self.operation("add.u64", base, self.byte_offset(axes, slot), kind="rd")

    def value(self, name, slot):
        axes = self.shapes[name]
        has_feature = "feature" in axes
        slot = slot if has_feature else 0
        key = (name, slot)
        if key not in self.values:
            guard = self.slot_guard(slot) if has_feature else None
            if self.vector_io and has_feature:
                first = slot - slot % 4
                registers = [self.register("f") for _ in range(4)]
                target = "{" + ", ".join(registers) + "}"
                if guard is not None:
                    for reg in registers:
                        self.line(f"mov.f32 {reg}, 0f00000000")
                    self.line(f"@{guard} ld.global.v4.f32 {target}, [{self.address(name, first)}]")
                else:
                    self.line(f"ld.global.v4.f32 {target}, [{self.address(name, first)}]")
                for offset, register in enumerate(registers):
                    self.values[name, first + offset] = register
            else:
                if guard is not None:
                    reg = self.register("f")
                    self.line(f"mov.f32 {reg}, 0f00000000")
                    self.line(f"@{guard} ld.global.f32 {reg}, [{self.address(name, slot)}]")
                    self.values[key] = reg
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
            if self.use_fma and isinstance(node.op, ast.Add):
                if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Mult):
                    a = self.expression(node.left.left, slot)
                    b = self.expression(node.left.right, slot)
                    c = self.expression(node.right, slot)
                    return self.operation("fma.rn.f32", a, b, c)
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Mult):
                    a = self.expression(node.right.left, slot)
                    b = self.expression(node.right.right, slot)
                    c = self.expression(node.left, slot)
                    return self.operation("fma.rn.f32", a, b, c)
            return self.operation(OPS[type(node.op)], self.expression(node.left, slot),
                                  self.expression(node.right, slot))
        function = node.func.id
        if function == "rsqrt":
            return self.operation("rsqrt.approx.f32", self.expression(node.args[0], slot))
        if function == "tanh":
            return self.operation("tanh.approx.f32", self.expression(node.args[0], slot))
        if function == "exp":
            scaled = self.operation("mul.rn.f32", self.expression(node.args[0], slot), immediate(LOG2_E))
            return self.operation("ex2.approx.f32", scaled)
        if function not in ("sum", "mean") or node.args[1].value != "feature":
            raise ValueError(f"PTX backend does not support {ast.unparse(node)}")
        if node not in self.reductions:
            self.reductions[node] = self.reduce(node.args[0], function == "mean")
        return self.reductions[node]

    def masked_term(self, expr_node, slot):
        val = self.expression(expr_node, slot)
        guard = self.slot_guard(slot)
        if guard is not None:
            return self.operation("selp.f32", val, "0f00000000", guard)
        return val

    def sum_values(self, values):
        values = iter(values)
        total = next(values)
        for value in values:
            total = self.operation("add.rn.f32", total, value)
        return total

    def sum_fma_products(self, mult_node):
        """Accumulate sum(a * b) across a thread's slots using fma.rn.f32 (FFMA)."""
        total = None
        for slot in range(self.slots):
            guard = self.slot_guard(slot)
            a = self.expression(mult_node.left, slot)
            b = self.expression(mult_node.right, slot)
            if total is None:
                prod = self.operation("mul.rn.f32", a, b)
                total = self.operation("selp.f32", prod, "0f00000000", guard) if guard is not None else prod
            else:
                if guard is not None:
                    a = self.operation("selp.f32", a, "0f00000000", guard)
                    b = self.operation("selp.f32", b, "0f00000000", guard)
                total = self.operation("fma.rn.f32", a, b, total)
        return total

    def warp_reduce(self, total, shuffle="bfly"):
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
        return total

    def ensure_shared_setup(self):
        if self.uses_shared:
            return
        self.uses_shared = True
        lane_id = self.operation("and.b32", self.tid, "31", kind="r")
        warp_id = self.operation("shr.u32", self.tid, "5", kind="r")
        self.pred_lane0 = self.register("p")
        self.pred_in_warps = self.register("p")
        self.line(f"setp.eq.u32 {self.pred_lane0}, {lane_id}, 0")
        self.line(f"setp.lt.u32 {self.pred_in_warps}, {lane_id}, {self.warps}")
        smem_base = self.operation("mov.u64", "smem", kind="rd")
        warp_off = self.operation("mul.wide.u32", warp_id, "4", kind="rd")
        lane_off = self.operation("mul.wide.u32", lane_id, "4", kind="rd")
        self.smem_warp_addr = self.operation("add.u64", smem_base, warp_off, kind="rd")
        self.smem_lane_addr = self.operation("add.u64", smem_base, lane_off, kind="rd")

    def reduce(self, expression, mean):
        # Sum a thread's features, then exchange partial sums within the warp (and CTA if multi-warp).
        index = self.reduction_index
        self.reduction_index += 1
        rule = self.reduction_rules.get(index, "serial")
        if self.profile_reductions:
            start = self.operation("mov.u64", "%clock64", kind="rd")

        if (self.use_fma and rule == "serial"
                and isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Mult)):
            total = self.sum_fma_products(expression)
        else:
            terms = (self.masked_term(expression, slot) for slot in range(self.slots))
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
        total = self.warp_reduce(total, shuffle=shuffle)

        if self.warps > 1:
            self.ensure_shared_setup()
            if self.shared_barriers_used > 0:
                self.line("bar.sync 0")
            self.line(f"@{self.pred_lane0} st.shared.f32 [{self.smem_warp_addr}], {total}")
            self.line("bar.sync 0")
            self.shared_barriers_used += 1
            warp_val = self.register("f")
            self.line(f"mov.f32 {warp_val}, 0f00000000")
            self.line(f"@{self.pred_in_warps} ld.shared.f32 {warp_val}, [{self.smem_lane_addr}]")
            total = self.warp_reduce(warp_val, shuffle="bfly")

        if mean:
            total = self.operation("mul.rn.f32", total, immediate(1 / self.width))
        if self.profile_reductions:
            end = self.operation("mov.u64", "%clock64", kind="rd")
            self.reduction_spans.append(self.operation("sub.u64", end, start, kind="rd"))
        return total

    def write(self, name, slot):
        axes = self.shapes[name]
        address = self.address(name, slot)
        if "feature" in axes:
            guard = self.slot_guard(slot)
            prefix = f"@{guard} " if guard is not None else ""
            self.line(f"{prefix}st.global.f32 [{address}], {self.value(name, slot)}")
        else:
            self.line(f"@{self.pred0} st.global.f32 [{address}], {self.value(name, slot)}")

    def emit(self):
        parameters = [name for name in (*self.stage.reads, *self.stage.writes)]
        args = [f".param .u64 arg{index}" for index in range(len(parameters))]
        for index, name in enumerate(parameters):
            self.pointers[name] = self.operation("ld.param.u64", f"[arg{index}]", kind="rd")
        self.row = self.operation("mov.u32", "%ctaid.x", kind="r")
        self.tid = self.operation("mov.u32", "%tid.x", kind="r")
        self.lane = self.tid
        self.pred0 = self.register("p")  # %p0: tid == 0
        self.line(f"setp.eq.u32 {self.pred0}, {self.tid}, 0")

        if self.has_tail:
            self.tail_pred = self.register("p")
            if self.vector_io:
                tail_base = (self.vec_groups - 1) * self.block
                tail_idx = self.operation("add.u32", self.tid, str(tail_base), kind="r")
                self.line(f"setp.lt.u32 {self.tail_pred}, {tail_idx}, {self.vec_cols}")
            else:
                tail_base = (self.slots - 1) * self.block
                tail_idx = self.operation("add.u32", self.tid, str(tail_base), kind="r")
                self.line(f"setp.lt.u32 {self.tail_pred}, {tail_idx}, {self.width}")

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
                        guard = self.slot_guard(first)
                        values = ", ".join(self.value(name, i) for i in range(first, slot + 1))
                        prefix = f"@{guard} " if guard is not None else ""
                        self.line(f"{prefix}st.global.v4.f32 [{self.address(name, first)}], {{{values}}}")
                else:
                    self.write(name, slot)

        if self.instrument:
            end_cycle = self.operation("mov.u64", "%clock64", kind="rd")
            span = self.operation("sub.u64", end_cycle, start_cycle, kind="rd")
            offset = self.operation("mul.wide.u32", self.row, "8", kind="rd")
            address = self.operation("add.u64", cycle_pointer, offset, kind="rd")
            self.line(f"@{self.pred0} st.global.u64 [{address}], {span}")
        if self.profile_reductions:
            stride = str(len(self.reduction_spans) * 8)
            offset = self.operation("mul.wide.u32", self.row, stride, kind="rd")
            address = self.operation("add.u64", cycle_pointer, offset, kind="rd")
            for index, span in enumerate(self.reduction_spans):
                self.line(f"@{self.pred0} st.global.u64 [{address}+{8 * index}], {span}")

        self.line("ret")
        declarations = [f"    .reg .{datatype} %{kind}<{self.registers[kind]}>;"
                        for kind, datatype in (("r", "b32"), ("rd", "b64"), ("f", "f32"), ("p", "pred"))
                        if self.registers[kind]]
        if self.uses_shared:
            declarations.insert(0, f"    .shared .align 4 .b8 smem[{self.warps * 4}];")
        header = [f".visible .entry {self.stage.name}({', '.join(args)})",
                  f".reqntid {self.block}, 1, 1", "{"]
        return "\n".join([*header, *declarations, *self.lines, "}"])


def emit_module(recipe, report, shapes, stages, arch, instrument=False,
                reduction_rules=None, profile_reductions=False,
                vector_io=False, block=WARP, use_fma=False):
    dimensions = report["axis_sizes"]
    if set(dimensions) != {"row", "feature"}:
        raise ValueError("the PTX backend requires row and feature axes")
    if block not in ALLOWED_BLOCKS:
        raise ValueError(f"block must be one of {ALLOWED_BLOCKS}")
    width = dimensions["feature"]
    if (width < 1 or dimensions["row"] * width >= 2**32
            or not all(axes in ([], ["row"], ["feature"], ["row", "feature"])
                       for axes in shapes.values())
            or any("row" not in step["axes"] for step in report["steps"])):
        raise ValueError("PTX backend requires positive 2D row/feature shapes and row-dependent equations")
    if vector_io and width % 4:
        raise ValueError("vector I/O requires a feature width divisible by 4")
    slots_per_thread = ceil((width // 4) / block) * 4 if vector_io else ceil(width / block)
    if slots_per_thread > MAX_SLOTS_PER_THREAD:
        raise ValueError(
            f"width={width} with block={block} needs {slots_per_thread} slots/thread "
            f"(limit {MAX_SLOTS_PER_THREAD}); increase --block"
        )
    trees = {name: ast.parse(source, mode="eval").body for name, source in recipe["equations"]}
    if instrument and profile_reductions:
        raise ValueError("stage and reduction probes use separate cycle buffers")
    allowed_rules = {"serial", "terms-first", "pairwise", "down-broadcast"}
    if reduction_rules and not set(reduction_rules.values()) <= allowed_rules:
        raise ValueError("unsupported reduction scheduling rule")
    kernels = [Writer(stage, trees, shapes, width, instrument, reduction_rules,
                      profile_reductions, vector_io, block=block, use_fma=use_fma).emit()
               for stage in stages]
    return "\n\n".join([f".version 8.0\n.target {arch}\n.address_size 64", *kernels]) + "\n"
