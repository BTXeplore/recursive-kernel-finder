"""Release a private cache of JointFFN captures in their owning NPU contexts."""
from collections import defaultdict

import torch


def release_captures(captures):
    """Drain a quiescent cache. No user of its borrowed outputs may remain."""
    groups = defaultdict(list)
    for key, layer in captures.items():
        groups[layer.device.index].append(key)
    freed = 0
    for index, keys in groups.items():
        with torch.npu.device(index):
            if torch.npu.current_device() != index:
                raise RuntimeError("wrong graph release device")
            torch.npu.synchronize(index)
            for key in keys:
                layer = captures[key]
                layer.graph.reset()
                layer.graph = None
                del captures[key]
                freed += 1
    return freed
