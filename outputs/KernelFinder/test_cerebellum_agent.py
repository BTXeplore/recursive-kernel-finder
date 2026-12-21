"""Read-only MCP, CLI and compiler evidence tests. CUDA is opt-in."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from cerebellum import MCP_TOOL_MANIFEST, invoke, check_contract, calibrate_hw
from cerebellum.agent import HANDLERS
from cerebellum.feedback import digest, inspect_object, reduce_disassembly
from cerebellum.replay import load, ROOT, word_evidence
from cerebellum.server import decode
from instruction_lab.hardware_feedback_v2 import extract_sass_dependency_graph

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE/"instruction_lab/consumer/examples/word.json"


class ToolTests(unittest.TestCase):
    def test_joint_cost_tools(self):
        def request(i, name, args):
            return dict(jsonrpc="2.0", id=i, method="tools/call",
                        params=dict(name=name, arguments=args))

        blocks = json.loads((HERE/"instruction_lab/consumer/blocks.json").read_text())
        join = json.loads((HERE/"service_model/compatibility.json").read_text())
        join["consumers"][1]["rows"][0]["interval"] = [1, 8]
        messages = [
            dict(jsonrpc="2.0", id=1, method="initialize", params={"protocolVersion": "2025-11-25"}),
            dict(jsonrpc="2.0", method="notifications/initialized"),
            request(2, "rkf_block_price", dict(blocks, construct=True)),
            request(3, "rkf_global_compatibility", join)]
        proc = subprocess.run([sys.executable, "-B", "-E", "-s", "-m", "cerebellum", "serve"],
                              cwd=HERE, input="".join(json.dumps(x)+"\n" for x in messages),
                              capture_output=True, encoding="utf8", check=True, timeout=30)
        _, price, plan = [decode(line) for line in proc.stdout.splitlines()]
        price = price["result"]["structuredContent"]
        plan = plan["result"]["structuredContent"]
        self.assertEqual((price["lower"], price["upper"], len(price["construction"])), (8, 8, 2))
        self.assertEqual((plan["gap"], plan["stability"]["worst_regret"]), (2, 4))
        self.assertFalse(price["can_dispatch"] or plan["authorizes_speed_claim"])

    def test_stdio(self):
        def request(n,method,params=None):
            msg = dict(jsonrpc="2.0",method=method,params=params or {})
            if n is not None:
                msg["id"] = n
            return json.dumps(msg)+"\n"

        lines = ["{bad json}\n",request(1,"tools/list"),
                 request(2,"initialize",dict(protocolVersion="2025-11-25")),
                 request(None,"notifications/initialized"),request(3,"tools/list"),
                 request(4,"tools/call",dict(name="rkf_check_contract",arguments={"target":"ascend_910c",
                                                                                "fast_mem_bytes":300000})),
                 request(5,"tools/call",dict(name="rkf_check_contract",arguments={"target":"unknown","path":"x"})),
                 request(6,"tools/call",dict(name="rkf_replay_evidence",arguments={"study":"deepseek_910b1"})),
                 request(7,"tools/call",dict(name="execute")),request(8,"ping")]
        proc = subprocess.run([sys.executable,"-B","-E","-s","-m","cerebellum","serve"],cwd=HERE,
                              input="".join(lines),capture_output=True,encoding="utf8",check=True,timeout=30)
        data = [decode(s) for s in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in data],[None,*range(1,9)])
        self.assertEqual(data[0]["error"]["code"],-32700)
        self.assertEqual(data[1]["error"]["code"],-32002)
        self.assertEqual(data[2]["result"]["protocolVersion"],"2025-11-25")
        self.assertEqual(data[3]["result"]["tools"],MCP_TOOL_MANIFEST["tools"])
        self.assertEqual({t["name"] for t in data[3]["result"]["tools"]},set(HANDLERS))
        self.assertEqual(len(data[3]["result"]["tools"]),len(HANDLERS))
        self.assertFalse(data[4]["result"]["isError"])
        self.assertFalse(data[4]["result"]["structuredContent"]["passed"])
        self.assertTrue(data[5]["result"]["isError"])
        self.assertEqual(data[6]["result"]["structuredContent"]["decision"],"retain_v21")
        self.assertEqual(data[7]["error"]["code"],-32602)
        self.assertEqual(data[8]["result"],{})

    def test_malformed_arguments(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.assertRaises(ValueError):
                decode(text)
        invalid = subprocess.run([sys.executable,"-B","-m","cerebellum","call","rkf_replay_evidence",
                                  "--json","-"],input='{"study":"unknown"}',cwd=HERE,
                                 capture_output=True,encoding="utf8",timeout=30)
        self.assertEqual(invalid.returncode,2)
        self.assertIn("error",decode(invalid.stdout))
        for name,data in [
            ("check_contract",dict(target="ascend_910c",precision={"atol":float("nan")})),
            ("witnesses",dict(target="ascend_910c",db_path="/tmp/a")),
            ("check_invariant",dict(tolerance="1e9000000",residual_lower="7",weights=[1],radii=[1])),
            ("plan_readout",dict(domain="fp32",recipe=load(EXAMPLE))),
            ("replay_evidence",dict(study="../x")),
        ]:
            with self.subTest(name=name),self.assertRaises(ValueError):
                invoke("rkf_"+name,data)
        result = invoke("rkf_check_invariant",dict(tolerance="1/2",residual_lower=4,weights=[-2],radii=[1]))
        self.assertEqual(result["status"],"incompatible")
        self.assertFalse(calibrate_hw("ascend_910b1",{})["topology_valid"])
        for fields in (dict(precision={"mode":"bit_exact"}),dict(disasm_witness={"fast_bytes":-1}),
                       dict(precision={"mode":"atol_rtol","observed_out_max_abs":math.nan,
                                      "observed_upd_max_abs":0})):
            self.assertFalse(check_contract(dict(target="ascend_910b1",**fields))["passed"])
        self.assertFalse(check_contract(dict(target="invented"))["passed"])

    def test_agent_sources_and_scope(self):
        for target,emit in (("nvidia_sm89","ptx"),("nvidia_sm89","cuda"),("ascend_910b1","ascend")):
            data = dict(recipe=load(EXAMPLE),domain="uint32",target=target,emit=emit)
            output = invoke("rkf_plan_readout",data)
            self.assertEqual(output["chosen"]["minimum"],2)
            self.assertEqual(output["hardware_feedback"]["status"],"matching_archive")
            feedback = output["hardware_feedback"]
            self.assertFalse(feedback["can_dispatch"] or feedback["can_prune"])
            self.assertEqual(feedback["source_sha256"],digest(output["source"]))
            self.assertEqual(feedback["nominee"],"word")
            self.assertEqual(feedback["selected_on_screen"],emit!="ptx")
            self.assertFalse(output["integer_identity_checked"])
            self.assertFalse(output["lean_executed"])
            data["recipe"]["axes"]["row"] = 131
            self.assertEqual(invoke("rkf_plan_readout",data)["hardware_feedback"]["status"],"unmeasured")
        z = invoke("rkf_plan_readout",dict(recipe=load(EXAMPLE),domain="Z",emit="lean"))
        self.assertEqual(z["chosen"]["minimum"],3)
        self.assertIn("theorem shortest",z["source"])

    def test_conditional_exit_and_unknowns(self):
        asm = (ROOT/"nvidia_sm89/word/assembly.txt").read_text()
        rec = reduce_disassembly("nvidia_sm89","run",asm,128,0)
        self.assertFalse(rec["can_dispatch"] or rec["can_prune"])
        self.assertEqual(rec["static"]["registers"],36)
        self.assertEqual(rec["static"]["instructions"],195)
        graph = extract_sass_dependency_graph(asm,128,entry="run")["run"]
        self.assertEqual(graph["active_instructions"],194)
        self.assertEqual(graph["static_stg_total"],2)
        part = '.headerflags @"EF_CUDA_SM89"\nrun:\n /*0000*/ EXIT ;\n'
        incomplete = reduce_disassembly("nvidia_sm89","run",part)
        self.assertIsNone(incomplete["static"]["registers"])
        self.assertIsNone(incomplete["static"]["frame_bytes"])
        self.assertIsNone(incomplete["static"]["dependency_estimate"])
        raw = extract_sass_dependency_graph(part,128,entry="run")["run"]
        for field in ("registers","frame_size_bytes","sm89_active_warps","sm89_occupancy_pct"):
            self.assertIsNone(raw[field])
        for entry in ("not_a_symbol","run.*","../run"):
            with self.assertRaises(ValueError):
                reduce_disassembly("nvidia_sm89",entry,asm)
        npu = (ROOT/"ascend_910b1/word/assembly.txt").read_text()
        reduced = reduce_disassembly("ascend_910b1","word_readout",npu)
        self.assertEqual(reduced["static"]["instructions"],307)
        self.assertIsNone(reduced["static"]["registers"])
        for bad in (npu.replace("elf64-hiipu","elf64-littleaarch64"), npu.rsplit("END",1)[0]):
            with self.assertRaises(ValueError):
                reduce_disassembly("ascend_910b1","word_readout",bad)
        with self.assertRaises(ValueError):
            inspect_object(EXAMPLE,"nvidia_sm89","run")

    def test_equal_cost_witnesses_cannot_prune_each_other(self):
        from dataclasses import replace
        from instruction_lab.witness_feedback import (DisasmWitness, WitnessFeedbackStore,
            strictly_dominates, compress_sass_to_witnesses)
        a = DisasmWitness(32,128,0,0,0,3,1,2,0,32)
        b = replace(a,static_ldg=2,static_stg=2,static_vec128=1)
        self.assertFalse(strictly_dominates(a,b))
        self.assertFalse(strictly_dominates(b,a))
        self.assertTrue(strictly_dominates(a,replace(b,total_insns=33)))
        store = WitnessFeedbackStore("nvidia_sm89")
        store.ingest_witness("stage_0_1","a",a)
        store.ingest_witness("stage_0_1","b",b)
        self.assertFalse(store.compute_stage_pareto_pruning())
        with TemporaryDirectory() as tmp:
            k,l = store.witnesses.keys()
            store.prune_certificates = {k:dict(kind="pareto_dominated",dominator=l),
                                        l:dict(kind="pareto_dominated",dominator=k)}
            new = WitnessFeedbackStore.load(store.save(Path(tmp)/"cache.json"))
            self.assertFalse(new.prune_certificates)
        with self.assertRaises(ValueError):
            compress_sass_to_witnesses("stage_0_1:\n /*0000*/ EXIT ;",128)

    def test_archives_and_input_hashes(self):
        import numpy as np
        from cerebellum.experiment import sources,ROW,N,DEPTH
        from instruction_lab.consumer.bench import check_numpy
        for chip in ("nvidia_sm89","ascend_910b1"):
            result = word_evidence(chip)
            self.assertEqual(result["decision"],"retain_control")
            self.assertEqual(result["control"],"integer")
            self.assertFalse(result["can_prune"])
            for name,src in sources(chip).items():
                self.assertEqual(digest(src),result["programs"][name]["source_sha256"])
            for t in load(ROOT/chip/"study.json")["trials"]:
                data = np.random.default_rng(t["seed"]).integers(0,2**32,(DEPTH,4,N),dtype=np.uint32)
                self.assertEqual(digest(data.tobytes()),t["input_sha256"])
                self.assertEqual(digest(check_numpy(data,ROW).tobytes()),t["output_sha256"])

    def test_tampered_archive(self):
        chip = "nvidia_sm89"
        with TemporaryDirectory() as tmp:
            path = copytree(ROOT/chip,Path(tmp)/chip)
            original = load(path/"study.json")
            for change in (lambda d:d["trials"].pop(),
                           lambda d:d["objects"]["word"].update(loaded_sha256="0"*64),
                           lambda d:d["trials"][0]["samples_us"]["ptx"].__setitem__(2,0),
                           lambda d:d["trials"][1].update(checked_before_and_after="true")):
                data = json.loads(json.dumps(original))
                change(data)
                (path/"study.json").write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    word_evidence(chip,Path(tmp))
            (path/"study.json").write_text(json.dumps(original))
            (path/"ptx/assembly.txt").write_text((path/"word/assembly.txt").read_text())
            with self.assertRaises(ValueError):
                word_evidence(chip,Path(tmp))

    @unittest.skipUnless(os.getenv("KERNELFINDER_TEST_CUDA")=="1","opt-in SM89")
    def test_live_ptx(self):
        import cupy as cp
        import numpy as np
        from instruction_lab.driver import GPU
        from instruction_lab.consumer.bench_word import cases
        from instruction_lab.consumer.discover import target
        from instruction_lab.consumer.bench import check_numpy
        from instruction_lab.consumer.ptx import emit
        from cerebellum.agent import _table
        table = _table()[-1]
        inputs = np.random.default_rng(1009).integers(0,2**32,(7,4,131),dtype=np.uint32)
        programs = [(key,fs["wider"]) for key,_,fs in cases(table)]
        self.assertEqual(len(programs),512)
        programs.extend((i,table[i]) for i in (3280,3200,4280,6485))
        with TemporaryDirectory() as tmp:
            with ExitStack() as resources:
                gpu = GPU(resources,0)
                if gpu.arch!="sm_89":
                    self.skipTest("SM89 required")
                for key,terms in programs:
                    src = emit(terms,target(key))
                    (Path(tmp)/f"k{key}.ptx").write_bytes(src.encode())
                    gpu.assemble(Path(tmp)/f"k{key}.ptx")
            src = cp.asarray(inputs)
            buf = cp.empty((2,131),dtype=cp.uint32)
            for key,_ in programs:
                fn = cp.RawModule(path=str(Path(tmp)/f"k{key}.cubin")).get_function("run")
                buf.fill(0)
                fn((2,),(128,),(src,buf,np.uint32(131),np.uint32(7)))
                np.testing.assert_array_equal(buf.get(),check_numpy(inputs,target(key)))
            np.testing.assert_array_equal(src.get(),inputs)
