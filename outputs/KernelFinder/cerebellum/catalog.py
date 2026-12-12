"""One tool catalog for the CLI, Python and the local MCP server."""
from copy import deepcopy


def tool(name, description, required, **fields):
    return dict(name=name,description=description,
                inputSchema=dict(type="object",required=required,properties=fields))


def catalog(base):
    result = deepcopy(base)
    result.update(version="2.0.0",description="Local RKF compiler checks, synthesis and measurement replay.")
    text = {"type":"string"}
    number = {"type":"integer"}
    strings = {"type":"array","items":text}
    scalar = {"type":["integer","string"]}
    result["tools"].extend([
        tool("rkf_plan_readout",
             "Infer two observable sums of bilinear products from four [depth,row] inputs. "
             "Minimize product count for Z or uint32. Optionally return PTX, CUDA, Ascend C or Lean. "
             "No compilation, execution, or latency promise.",
             ["recipe","domain"],recipe={"type":"object","required":["axes","inputs","equations","outputs"],
                "properties":{"axes":{"type":"object"},"inputs":{"type":"object"},"equations":{"type":"array"},
                              "outputs":strings},"additionalProperties":False},
             domain={"type":"string","enum":["Z","uint32"]},
             target={"type":"string","enum":["nvidia_sm89","ascend_910b1"],
                     "description":"Look for a previous measurement of this source and packed shape."},
             emit={"type":"string","enum":["none","ptx","cuda","ascend","lean"]}),
        tool("rkf_reduce_disassembly",
             "Parse literal nvdisasm SM89 or llvm-objdump AI Core text for one symbol. "
             "Return static counts, unavailable fields and heuristic estimates. Never pass a file path.",
             ["target","entry","assembly"],target={"type":"string","enum":["nvidia_sm89","ascend_910b1"]},
             entry=text,assembly=text,cta_threads=number,fast_bytes=number),
        tool("rkf_replay_evidence",
             "Replay a measured word kernel study or DeepSeek hot32 ABBA. Check the exact scope "
             "before reusing an observation. Never substitute static counts for device measurements.",
             ["study"],study={"type":"string","enum":["word_sm89","word_910b1","deepseek_910b1"]}),
        tool("rkf_check_invariant",
             "Can bounded element corrections repair a linear invariant? Use exact integer or decimal strings. "
             "A non-refutation does not prove feasibility.",
             ["residual_lower","tolerance","weights","radii"],residual_lower=scalar,tolerance=scalar,
             weights={"type":"array","items":scalar},radii={"type":"array","items":scalar}),
        tool("rkf_witnesses","Query known hardware constraints and observations for the named target.",
             ["target"],target=text,fast_mem_bytes=number,batch_m=number,op_tags=strings),
    ])
    for entry in result["tools"]:
        entry["inputSchema"]["additionalProperties"] = False
        entry["annotations"] = dict(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False)
    return result
