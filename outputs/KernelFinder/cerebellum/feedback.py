"""Reduce device instructions to static evidence. No timing or pruning by inference."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


TOOLS = {"nvidia_sm89":"nvdisasm", "ascend_910b1":"llvm-objdump"}
MACHINE = {"nvidia_sm89":190, "ascend_910b1":0x1029}


def digest(value):
    return sha256(value.encode() if isinstance(value,str) else value).hexdigest()


def canonical(text):
    # Canonical UTF-8/LF display with stable tab stops for Windows/Linux replays.
    return "\n".join(line.expandtabs(8).rstrip() for line in text.splitlines()).strip()+"\n"


def sm89(assembly, entry, threads, shared):
    from instruction_lab.evidence import entry_pattern, sass_metrics
    from instruction_lab.hardware_feedback_v2 import extract_sass_dependency_graph

    if threads is not None and (type(threads) is not int or not 1<=threads<=1024):
        raise ValueError("invalid CTA thread count")
    if shared is not None and (type(shared) is not int or shared<0):
        raise ValueError("invalid shared memory size")
    if not re.search(r"\bEF_CUDA_SM89\b",assembly):
        raise ValueError("missing SM89 target")
    name = entry_pattern(entry)
    if len(re.findall(r"(?m)^[ \t]*"+name+r":[ \t]*$",assembly))!=1:
        raise ValueError("expected one named CUDA entry")
    m = sass_metrics(assembly,entry=entry).get(entry)
    if not m or not m["opcodes"].get("EXIT"):
        raise ValueError("missing CUDA body or exit")
    graph = None
    if threads and m["registers"] and m["frame_size_bytes"] is not None:
        features = extract_sass_dependency_graph(assembly,threads,entry=entry)[entry]
        graph = {k:features[k] for k in ("active_instructions","raw_cp_unweighted",
                 "raw_cp_weighted","ldg_waves","max_inflight_ldg","max_live_r_at_bar")}
    unknown = [k for k in ("registers","frame_size_bytes") if m[k] is None]
    if threads is None:
        unknown.append("cta_threads")
    if shared is None:
        unknown.append("fast_bytes")
    return dict(isa="sass", opcodes=m["opcodes"], instructions=m["total_instructions"],
                registers=m["registers"],frame_bytes=m["frame_size_bytes"], cta_threads=threads,
                fast_bytes=shared, local_ops=m["static_local_spill_ops"], static_io=m["detailed_io"],
                barriers=m["static_bar"], missing=unknown, dependency_estimate=graph)


def aicore(assembly, entry):
    if not re.search(r"file format elf64-hiipu\b",assembly):
        raise ValueError("need the AI Core device ELF, not host code")
    names = list(re.finditer(r"(?m)^[ \t]*[0-9a-fA-F]+ <([^>]+)>:[ \t]*$",assembly))
    bodies = [assembly[m.end():names[i+1].start() if i+1<len(names) else None]
              for i,m in enumerate(names) if m[1]==entry]
    if len(bodies)!=1:
        raise ValueError("expected one named AI Core entry")
    counts = Counter()
    prev = None
    for line in bodies[0].splitlines():
        if not line.strip():
            continue
        if line.startswith("Disassembly of section "):
            break
        match = re.fullmatch(r"\s*([0-9A-Fa-f]+):\s+[0-9A-Fa-f]{8}\s+([A-Z][A-Za-z0-9_.]*)(?:\s+.*)?",line)
        if not match or (prev is not None and int(match[1],16)!=prev+4):
            raise ValueError("unparsed AI Core instruction or discontinuous offsets")
        prev = int(match[1],16)
        counts[match[2].split(".")[0]] += 1
    if not counts["END"]:
        raise ValueError("missing AI Core END")
    counts.pop("NOP",None)
    return dict(isa="hiipu", instructions=sum(counts.values()), opcodes=dict(counts),
                barriers=counts["BAR"], waits=counts["WAIT_FLAG"], signals=counts["SET_FLAG"],
                registers=None, frame_bytes=None, fast_bytes=None, local_ops=None,
                dependency_estimate=None, missing=["registers","frame_bytes","fast_bytes","local_ops"])


def reduce_disassembly(target, entry, assembly, cta_threads=None, fast_bytes=None):
    """Pure text-in path for agents. The target label is a declaration, never a live probe."""
    from instruction_lab.evidence import entry_pattern

    if target not in TOOLS or not entry or not isinstance(assembly,str) or not assembly.strip():
        raise ValueError("target, entry and assembly required")
    entry_pattern(entry)
    text = canonical(assembly)
    if target=="nvidia_sm89":
        facts = sm89(text,entry,cta_threads,fast_bytes)
    else:
        if cta_threads is not None or fast_bytes is not None:
            raise ValueError("CUDA launch metadata does not apply to an AI Core dump")
        facts = aicore(text,entry)
    return dict(schema="rkf.static.v1", target=target, entry=entry, tool=TOOLS[target],
                assembly_sha256=digest(text), object_sha256=None, origin="provided_text",
                static=facts, device_timing=None, can_prune=False, can_dispatch=False,
                next_action="validate_outputs_then_measure_paired_on_target")


def inspect_object(path, target, entry, *, tools=None, cta_threads=None, fast_bytes=None):
    """Local CLI only. Disassemble but never load or execute the submitted object."""
    from instruction_lab.evidence import find_tool

    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    if (target not in MACHINE or len(data)<64 or data[:6]!=b"\x7fELF\x02\x01" or
            int.from_bytes(data[18:20],"little")!=MACHINE[target]):
        raise ValueError("unexpected ELF machine for target")
    tool = find_tool(TOOLS[target],tools)
    args = [tool,str(path)] if target=="nvidia_sm89" else [tool,"-d",path.name]
    result = subprocess.run(args,cwd=path.parent,capture_output=True,timeout=90,check=True)
    if data!=path.read_bytes():
        raise ValueError("object changed during disassembly")
    dump = canonical(result.stdout.decode("utf-8"))
    info = reduce_disassembly(target,entry,dump,cta_threads,fast_bytes)
    info.update(origin="local_object",object_sha256=digest(data))
    return info,dump


def archive(path, info, assembly):
    if digest(assembly)!=info["assembly_sha256"]:
        raise ValueError("disassembly hash mismatch")
    path.mkdir(parents=True,exist_ok=False)
    (path/"assembly.txt").write_bytes(assembly.encode())
    (path/"feedback.json").write_bytes((json.dumps(info,indent=2,sort_keys=True)+"\n").encode())
