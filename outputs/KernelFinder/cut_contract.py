"""Check stage interfaces by replaying value availability in a serial, pure SSA graph."""
from math import prod


def verify_allocations(buffers, shapes, dims):
    """Check the dense FP32 allocation contract used by the current row lowering."""
    ranges = []
    for name, tensor in buffers.items():
        expected = tuple(dims[a] for a in shapes[name])
        begin = int(tensor.data.ptr)
        if (tuple(tensor.shape) != expected or str(tensor.dtype) != "float32"
                or not tensor.flags.c_contiguous or tensor.nbytes != 4 * prod(expected)
                or begin <= 0 or begin % 4):
            raise ValueError(f"buffer {name} violates the dense FP32 shape, stride or alignment contract")
        ranges.append((begin, begin + tensor.nbytes, name))
    ranges.sort()
    for (_, end, name), (start, _, following) in zip(ranges, ranges[1:]):
        if end > start:
            raise ValueError(f"overlapping live buffers: {name}, {following}")


def verify_interfaces(steps, inputs, outputs, stages):
    """The caller supplies distinct storage for distinct names and ordered stage execution."""
    available = set(inputs)
    cursor = 0
    for group, reads, writes in stages:
        body = steps[cursor:cursor + len(group)]
        if not group or list(group) != [step["name"] for step in body]:
            raise ValueError("stages must cover the live equations once in their original order")
        if len(reads) != len(set(reads)) or len(writes) != len(set(writes)):
            raise ValueError("duplicate stage argument")
        imported = set(reads)
        if missing := imported - available:
            raise ValueError(f"stage reads values never exported by an earlier stage: {sorted(missing)}")
        local = imported.copy()
        for step in body:
            if missing := set(step["uses"]) - local:
                raise ValueError(f"{step['name']} lacks an input in its stage: {sorted(missing)}")
            local.add(step["name"])
        if invalid := set(writes) - set(group):
            raise ValueError(f"stage exports a value it does not produce: {sorted(invalid)}")
        available.update(writes)
        cursor += len(group)
    if cursor != len(steps):
        raise ValueError("plan does not cover all live equations")
    if missing := set(outputs) - available:
        raise ValueError(f"plan lost observable output(s): {sorted(missing)}")
