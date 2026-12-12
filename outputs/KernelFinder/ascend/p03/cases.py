"""Deterministic shapes and optional outputs for both device and replay."""
import random


def fuzz(seed):
    rng = random.Random(seed)
    sizes = [0, 1, 15, 16, 17, 23, 24, 25, 47, 48, 49, 256, 257, 383, 384, 385,
             1535, 1536, 1537, 3071, 3072, 3073, 16383, 16384, 16385]
    for lo, hi, n in [(1, 24, 10), (25, 384, 18), (385, 1536, 16), (1537, 3072, 14),
                      (3073, 16384, 18), (16385, 51200, 8)]:
        sizes.extend(rng.sample(range(lo, hi + 1), n))
    rng.shuffle(sizes)
    for m in sizes:
        yield m, rng.choice("ABCD"), rng.choice(["normal", "outlier", "near_zero"]), bool(rng.getrandbits(1))
