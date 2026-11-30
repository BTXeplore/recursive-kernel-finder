import json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).parent
PROJ = HERE.parent
formula = json.loads((PROJ / "norm_formula.json").read_text(encoding="utf-8"))
probe = json.loads((PROJ / "state/scalar-cut-724.json").read_text(encoding="utf-8"))
dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = (HERE / "atlas_template.html").read_text(encoding="utf-8")
assert html.count("/*__FORMULA__*/null") == 1 and html.count("/*__PROBE__*/null") == 1
html = html.replace("/*__FORMULA__*/null", dump(formula)).replace("/*__PROBE__*/null", dump(probe))
out = PROJ / "kernel-atlas.html"
out.write_text(html, encoding="utf-8")
print("wrote", out, len(html.encode("utf-8")), "bytes")

sys.path.insert(0,str(PROJ))
from atlas_evidence import refresh
refresh(out, PROJ / "state")
