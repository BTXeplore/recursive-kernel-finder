"""For the pinned 0731 image only. Invoke before starting vLLM in a fresh container."""
from hashlib import sha256
from pathlib import Path

SOURCE = "3491dde64ef226b9f65e4341c944615cf6ebd23de3210293dc66767c4c18365c"
ANCHOR = "                            mm_cache_stats=renderer.stat_mm_cache(),\n                        )\n"


def instrument(target, probe):
    source = target.read_bytes()
    if sha256(source).hexdigest() != SOURCE:
        raise ValueError("unexpected async_llm.py")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("logger anchor changed")
    text = text.replace(ANCHOR, ANCHOR + "                        _delivery_observe(outputs, iteration_stats)\n")
    text += "\n\n" + probe.read_text(encoding="utf8")
    compile(text, str(target), "exec")
    target.write_bytes(text.encode())
    return sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    print("RKF_delivery_installed", instrument(
        Path("/vllm-workspace/vllm/vllm/v1/engine/async_llm.py"),
        Path(__file__).with_name("probe.py")), flush=True)
