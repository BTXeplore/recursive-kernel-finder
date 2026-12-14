"""Read-only navigation shared by humans, agents and the repository index."""
from copy import deepcopy
import json
import re

from .architecture import CORE_MODULES, LAB_MODULES, KERNEL_FINDER_ROOT
from .topics import K, TOPICS


def source(module):
    return module.replace(".", "/") + ".py"


def modules(topic):
    return tuple(dict.fromkeys([s.split(":")[0] for s in topic.entries] + list(topic.members)))


def summary(topic):
    return dict(id=topic.key, title=topic.title, tools=list(topic.tools))


def details(topic):
    api = []
    for entry in topic.entries:
        module, symbol = entry.split(":")
        api.append(dict(file=K + source(module), symbol=symbol))
    files = [source(m) for m in modules(topic)]
    example = None
    if topic.example:
        name, arguments = topic.example
        if isinstance(arguments, str):
            # Only paths pinned in topics.py may select examples.
            arguments = json.loads((KERNEL_FINDER_ROOT / arguments).read_text(encoding="utf-8"))
        example = dict(name=name, arguments=deepcopy(arguments))
    return dict(summary(topic), scope=topic.scope, entries=api, references=list(topic.references),
                modules=list(modules(topic)), core=[m for m in files if m in CORE_MODULES],
                lab=[m for m in files if m in LAB_MODULES], example=example,
                demo=dict(name="rkf_demo", arguments=dict(topic=topic.key)),
                example_evidence="synthetic_timings" if topic.key in ("communication", "service") else "offline_example",
                test_cwd=K.rstrip("/"), tests=list(topic.tests))


def _matches(topic, query, name):
    terms = (topic.key, topic.title, topic.keywords, *topic.tools, *topic.entries, *modules(topic), *topic.references)
    haystack = " ".join(terms).casefold()
    if query in haystack or any(name.startswith(m + ".") for m in modules(topic)):
        return True
    # Allow Chinese questions containing a complete keyword, without fuzzy code execution.
    return any(word in query for word in re.findall(r"[\u4e00-\u9fff]{2,}", topic.keywords))


def guide(query=""):
    """An empty query returns a compact map. A unique match also returns its working set."""
    query = query.strip().casefold()
    if len(query) > 160:
        raise ValueError("use a short task, keyword or module name")
    name = query.removeprefix(K.casefold()).removesuffix(".py").replace("/", ".")
    found = ([t for t in TOPICS if t.key == query] or
             [t for t in TOPICS if name in modules(t)] or
             [t for t in TOPICS if query in t.keywords.casefold().split() or query in t.tools] or
             [t for t in TOPICS if _matches(t, query, name)])
    return dict(schema="rkf.guide.v1", matches=[summary(t) for t in found],
                detail=details(found[0]) if len(found) == 1 else None,
                topics=[t.key for t in TOPICS] if not found else [])


def render(result):
    d = result["detail"]
    if d:
        lines = [f'{d["id"]}  {d["title"]}', d["scope"], ""]
        lines += [f'  {item["file"]}  →  {item["symbol"]}' for item in d["entries"]]
        if d["lab"]:
            lines += ["", "Lab    " + "  ".join(d["lab"])]
        lines += ["", *d["references"]]
        if d["tools"]:
            lines += ["", "  ".join(d["tools"])]
        lines += ["python -m rkf demo " + d["id"]]
        lines += ["", "cd " + d["test_cwd"], "python -B -m unittest " + " ".join(d["tests"])]
    elif result["matches"]:
        lines = ["RKF    选择任务 · Choose a task", ""]
        lines += [f'  {m["id"]:<16} {m["title"]}' for m in result["matches"]]
        lines += ["", "python -m rkf guide <id> --json    python -m rkf demo communication"]
    else:
        lines = ["没有匹配项 · No matching topic", "  ".join(result["topics"])]
    return "\n".join(lines)
