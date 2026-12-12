"""Check the task index without importing experimental code or initializing devices."""
import ast
from pathlib import Path

from .agent import HANDLERS, SCHEMAS, validate
from .architecture import CORE_MODULES, LAB_MODULES, KERNEL_FINDER_ROOT
from .catalog import MCP_TOOL_MANIFEST
from .guide import details, modules, source
from .topics import K, TOPICS

ROOT = KERNEL_FINDER_ROOT.parents[1]
BEGIN = "<!-- rkf:topics -->"
END = "<!-- /rkf:topics -->"


def table():
    rows = [BEGIN, "| 任务 | 阅读入口 | 示例编号 |", "|---|---|---|"]
    for topic in TOPICS:
        module, symbol = topic.entries[0].split(":")
        rows.append(f"| [{topic.title}]({topic.references[0]}) | "
                    f"[`{module.split('.')[-1]}.{symbol}`]({K}{source(module)}) | `{topic.key}` |")
    return "\n".join([*rows, END])


def check_modules(topics, files, root=ROOT):
    errors = []
    kf = root / K
    mapped = set()
    for topic in topics:
        for name in modules(topic):
            path = name.replace(".", "/")
            if (kf / source(name)).is_file():
                mapped.add(source(name))
            elif (kf / path).is_dir():
                mapped.update(f for f in files if f.startswith(path + "/"))
            else:
                errors.append(f"{topic.key} missing module {name}")
        for entry in topic.entries:
            module, symbol = entry.split(":")
            path = kf / source(module)
            if path.is_file():
                body = ast.parse(path.read_bytes(), filename=str(path)).body
                if not any(getattr(n, "name", None) == symbol for n in body):
                    errors.append(f"{topic.key} missing entry {entry}")
        for path in [*topic.references, *(K + source(test) for test in topic.tests)]:
            file, _, anchor = path.partition("#")
            if not (root / file).is_file():
                errors.append(f"{topic.key} missing reference or test {path}")
            elif anchor and not any(line.lstrip("# ").strip() == anchor for line in
                                    (root / file).read_text(encoding="utf-8").splitlines() if line.startswith("#")):
                errors.append(f"{topic.key} missing heading {anchor}")
    errors.extend("unmapped module " + name for name in sorted(files - mapped))
    return errors


def implementation_files(root):
    # The benchmark harnesses and immutable reproductions are evidence, outside
    # the library surface. Public packages are indexed as units by default.
    result = set()
    for file in root.rglob("*.py"):
        path = file.relative_to(root)
        if file.name.startswith("test_") or file.name == "__init__.py":
            continue
        if any(p in {"tests", "evidence", "benchmarks", "build", ".venv", ".lake"} for p in path.parts):
            continue
        result.add(path.as_posix())
    return result


def check_index(*, sync=False):
    errors = []
    files = implementation_files(KERNEL_FINDER_ROOT)
    errors.extend(check_modules(TOPICS, files))
    if len({t.key for t in TOPICS}) != len(TOPICS):
        errors.append("duplicate topic id")
    names = {tool for t in TOPICS for tool in t.tools}
    if names != set(HANDLERS) or names != set(SCHEMAS) or len(names) != len(MCP_TOOL_MANIFEST["tools"]):
        errors.append("topic, handler and schema sets must match without duplicate declarations")
    for name in CORE_MODULES.keys() | LAB_MODULES.keys():
        if name not in files or name in CORE_MODULES and name in LAB_MODULES:
            errors.append("missing or ambiguous Core/Lab registration " + name)
    for topic in TOPICS:
        try:
            example = details(topic)["example"]
            if example:
                if example["name"] not in topic.tools:
                    errors.append("example outside topic " + topic.key)
                validate(example["arguments"], SCHEMAS[example["name"]])
        except (KeyError, OSError, ValueError) as exc:
            errors.append(f"{topic.key} invalid example {exc}")

    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
        errors.append("missing or repeated README markers")
    else:
        updated = text.split(BEGIN)[0] + table() + text.split(END)[1]
        if text != updated:
            if sync and not errors:
                path.write_text(updated, encoding="utf-8")
            else:
                errors.append("README out of date. Run python -m rkf check --sync")
    return dict(ok=not errors, topics=len(TOPICS), tools=len(names), modules=len(files), errors=errors)
