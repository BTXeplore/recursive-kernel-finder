"""Exact synthesis and offline scheduling for linear readers of XOR convolution."""
from .algebra import plan, execute
from .bounds import power_bound

__all__ = ["plan", "execute", "power_bound"]
