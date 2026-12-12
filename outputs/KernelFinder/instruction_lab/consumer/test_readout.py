from hashlib import sha256
import json
from itertools import combinations_with_replacement, product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .discover import SIZE, key_of, target
from .pencil import integer_lower_bound, witness_error
from .readout import emit_plan, observations, plan
from .synthesis import compile_bank, triples

ROOT = Path(__file__).parent


def sample():
    return json.loads((ROOT/"examples/dual.json").read_text(encoding="utf-8"))


class ConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = compile_bank()

    def solve(self,spec):
        return plan(spec,domain="uint32",catalog=self.catalog)

    def test_observed_rewrite_and_layout(self):
        p = self.solve(sample())
        self.assertEqual(p["chosen"]["unit_terms"],3)
        self.assertEqual(p["chosen"]["integer_minimum"],2)
        self.assertEqual(p["abi"]["input_order"],("a","b","c","d"))
        self.assertEqual(p["abi"]["input_shape"],[64,4,4096])
        self.assertEqual(observations(p["rewritten"]), observations(sample()))
        self.assertFalse(p["latency_promoted"])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"new"
            emit_plan(json.loads(json.dumps(p)),folder)
            meta = json.loads((folder/"plan.json").read_text(encoding="utf-8"))
            for filename in ("program.cu","program.asc","program.ptx"):
                self.assertEqual(sha256((folder/filename).read_bytes()).hexdigest(),
                                 meta["source_sha256"][filename])
            self.assertEqual((folder/"Readout.lean").read_bytes(),(ROOT/"evidence/Readout.lean").read_text(encoding="utf8").encode())
            self.assertTrue((folder/"plan.json").is_file())
            with self.assertRaises(FileExistsError):
                emit_plan(p, folder)
            for mutate in (lambda q:q["factors"][0]["left"].__setitem__(0,0),
                           lambda q:q["abi"]["input_order"].reverse(),
                           lambda q:q["outputs"].reverse(),
                           lambda q:q.update(domain="Z"),
                           lambda q:q.update(latency_promoted=True),
                           lambda q:q.update(contract_sha256="0"*64),
                           lambda q:q["chosen"].update(integer_minimum=1),
                           lambda q:q["abi"]["input_shape"].reverse()):
                q = json.loads(json.dumps(p))
                mutate(q)
                with self.assertRaises(ValueError):
                    emit_plan(q,Path(tmp)/"invalid")
                self.assertFalse((Path(tmp)/"invalid").exists())

    def test_all_integer_bounds_and_digest(self):
        receipt,unit,wider = self.catalog
        self.assertEqual(len(unit),SIZE)
        self.assertEqual(receipt["four_term_rechecks"],144)
        self.assertEqual(receipt["three_term_recoveries"],144)
        self.assertEqual(sum(len(b)<len(a) for a,b in zip(unit,wider,strict=True)),1040)
        recorded = json.loads((ROOT/"evidence/complete.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(recorded.pop("engine"),"cuda")
        self.assertIs(recorded.pop("cpu_rechecked"), True)
        replayed = json.loads(json.dumps(receipt))
        self.assertEqual(replayed.pop("engine"),"numpy")
        self.assertEqual(recorded,replayed)
        for i,fs in enumerate(wider):
            self.assertEqual(len(fs),integer_lower_bound(target(i)))
            self.assertIsNone(witness_error(target(i),fs))

    def test_certificate_sources(self):
        from .certificate import batch_sources, MODULES, LIB
        doc = json.loads((ROOT/"evidence/lean.json").read_text(encoding="utf-8"))
        digest, batches, count = sha256(),0,0
        for _,n,src in batch_sources(self.catalog[-1]):
            count += n
            batches += 1
            digest.update(src)
        self.assertEqual(count,SIZE)
        self.assertEqual((count,batches,4*count),(doc["targets"],doc["batches"],doc["checked_declarations"]))
        self.assertEqual(doc["source_sha256"],digest.hexdigest())
        self.assertEqual(doc["imports"],{
            name:sha256((LIB/(name+".lean")).read_text(encoding="utf-8").encode()).hexdigest()
            for name in MODULES})
        self.assertEqual(set(doc["axioms"]),{"Classical.choice","Quot.sound","propext"})

    def test_modular_contracts(self):
        from .modular import reachable
        from .word import lifted_pair, word_program, word_error
        for p,counts in ((2,(28,190)),(3,(129,4161)),(4,(460,41284))):
            self.assertEqual(tuple(map(len,reachable(p))),counts)
        with self.assertRaises(ValueError):
            reachable(5)
        with self.assertRaises(ValueError):
            lifted_pair((0,)*8)
        data = json.loads((ROOT/"examples/word.json").read_text(encoding="utf-8"))
        exact = plan(data,domain="Z",catalog=self.catalog)
        modular = self.solve(data)
        self.assertEqual((exact["chosen"]["minimum"],modular["chosen"]["minimum"]),(3,2))
        self.assertFalse(modular["integer_identity_checked"])
        self.assertTrue(modular["domain_identity_checked"])
        self.assertEqual(observations(modular["rewritten"],domain="uint32"),observations(data))
        with self.assertRaises(ValueError):
            observations(modular["rewritten"])
        with TemporaryDirectory() as temp:
            emit_plan(modular,Path(temp)/"mod")
            emit_plan(exact,Path(temp)/"int")
            self.assertFalse((Path(temp)/"int/program.cu").exists())
            self.assertFalse((Path(temp)/"int/program.asc").exists())
            self.assertFalse((Path(temp)/"int/program.ptx").exists())
            modular["domain"] = "Z"
            with self.assertRaises(ValueError):
                emit_plan(modular,Path(temp)/"confusion")
        row = target(15)
        fs = word_program(row,self.catalog[-1][15])
        self.assertIsNotNone(witness_error(row,fs))
        self.assertIsNone(word_error(row,fs))
        self.assertIsNotNone(word_error(row,fs[:1]))

    def test_ascend_device_receipts(self):
        from .ascend import emit
        from .validate_ascend import examples, inputs_and_expected, SEEDS
        from .word import word_program
        doc = json.loads((ROOT/"evidence/ascend.json").read_text(encoding="utf-8"))
        rows = {case["name"]:case for case in doc["results"]}
        self.assertEqual(len(doc["results"]),7)
        self.assertEqual(set(rows),set(dict(examples())))
        for name,recipe in examples():
            case = rows[name]
            p = self.solve(recipe)
            best = p["chosen"]
            self.assertEqual((case["key"],case["terms"]),(best["key"],best["minimum"]))
            depth,_,n = p["abi"]["input_shape"]
            self.assertEqual(case["shape"],[depth,4,n])
            self.assertRegex(case["binary_sha256"],r"^[0-9a-f]{64}$")
            terms = word_program(best["target"],self.catalog[-1][best["key"]])
            src = emit(terms,best["target"],n,depth)
            self.assertEqual(case["source_sha256"],sha256(src.encode()).hexdigest())
            self.assertEqual([item["seed"] for item in case["checks"]],list(SEEDS))
            for item in case["checks"]:
                _,ref = inputs_and_expected(p,item["seed"])
                self.assertIs(item["guard_ok"],True)
                self.assertIs(item["input_unchanged"],True)
                self.assertEqual(sha256(ref.astype("<u4",copy=False).tobytes()).hexdigest(),item["sha256"])

    def test_word_kernels_archive(self):
        from .bench import compare, emit, SHAPES, SEEDS
        from .bench_word import cases
        rec = json.loads((ROOT/"evidence/word.json").read_text(encoding="utf-8"))
        programs = list(cases(self.catalog[-1]))
        self.assertEqual(rec["witness_sha256"],self.catalog[0]["word"]["witness_sha256"])
        self.assertEqual(rec["counts"],{"9":384,"-7":128})
        sources = sha256()
        first = {}
        for k,d,fs in programs:
            src = emit(fs["wider"],target(k)).replace("void run(",f"void run{k}(")
            sources.update(src.encode())
            first.setdefault(d,(k,fs))
        self.assertEqual(rec["checked"]["compiled"],len(programs))
        self.assertEqual(rec["checked"]["source_sha256"],sources.hexdigest())
        self.assertEqual([r["key"] for r in rec["representatives"]],[15,107])
        for r in rec["representatives"]:
            k,fs = first[r["discriminant"]]
            self.assertEqual(r["key"],k)
            self.assertEqual(r["generated_sources"],{n:emit(v,target(k)) for n,v in fs.items()})
            self.assertEqual([(b["n"],b["depth"]) for b in r["runs"]],list(SHAPES))
            for b in r["runs"]:
                self.assertEqual([t["seed"] for t in b["trials"]],list(SEEDS))
                base = min(("direct","integer"),key=lambda n:np.median(b["trials"][0]["samples_us"][n]))
                self.assertEqual(b["locked_control"],base)
                for t in b["trials"]:
                    self.assertEqual(len(t["order"]),31)
                    self.assertTrue(all(sorted(s)==sorted(fs) for s in t["order"]))
                    for samples in t["samples_us"].values():
                        self.assertTrue(len(samples)==31 and all(np.isfinite(v) and v>0 for v in samples))
                    self.assertEqual(t["vs_control"],compare(t["samples_us"],"wider",base))
                passed = all(t["vs_control"]["median_gain_pct"]>=5 and
                             t["vs_control"]["faster_fraction"]>=.8 for t in b["trials"][1:])
                self.assertEqual(b["clears_timing_threshold"],passed)

    @unittest.skipUnless(os.environ.get("RKF_TEST_ALL_READOUTS")=="1","opt-in formula roundtrip")
    def test_all_frontend_roundtrips(self):
        for i in range(SIZE):
            row = target(i)

            def read(coefficients):
                terms = [f"{w}*{a}*{b}" for w,(a,b) in zip(coefficients,product("ab","cd"),strict=True)]
                return "sum("+"+".join(terms)+",'k')"

            recipe = dict(axes={"k":3,"row":7},inputs={k:["k","row"] for k in "acbd"},
                          outputs=["x","y"],equations=[["x",read(row[:4])],["y",read(row[4:])]])
            reference = observations(recipe)
            for domain in ("Z","uint32"):
                p = plan(recipe,domain=domain,catalog=self.catalog)
                self.assertEqual(observations(p["rewritten"],domain=domain),reference)
                self.assertEqual(p["chosen"]["minimum"],min(q["minimum"] for q in p["partitions"]))

    def test_tiny_independent_pair_index(self):
        digits = np.array([[0]*8, [1,0]*4, [0,-1]*4, [-1,1]*4, [-2,0]*4],dtype=np.int8)
        targets = [list(x)*4 for x in product((-1,0,1),repeat=2)]
        actual = triples(digits,targets)
        for row, indices in zip(targets,actual,strict=True):
            expected = next((v for v in combinations_with_replacement(range(len(digits)),3)
                             if digits[list(v)].sum(axis=0).tolist()==row),None)
            self.assertEqual(indices,expected)
        with self.assertRaises(ValueError):
            triples(digits*9,targets)

    def test_dead_terms_zeroes_and_splits(self):
        rec = sample()
        rec["equations"] = [["u","sum(a*b,'k')"],["v","-u"],["unused","exp(a)"]]
        rec["outputs"] = ["u","v"]
        self.assertEqual(len(self.solve(rec)["partitions"]), 2)
        rec["equations"] = [["u","sum(a*c-a*c,'k')"],["v","-u"]]
        p = self.solve(rec)
        self.assertEqual(len(p["partitions"]),3)
        self.assertEqual(p["factors"],[])
        self.assertEqual(observations(p["rewritten"]),({},{}))

    def test_reject_out_of_scope(self):
        with self.assertRaises(ValueError):
            plan(sample(), domain="fp32")
        for bad in ["sum(a*a,'k')", "sum(a,'k')", "sum(a*c,'row')",
                    "sum(a*c + b*c + a*b,'k')", "2*ac", "mean(a*d,'k')",
                    "sum(exp(a*c),'k')", "sum(a*c*d,'k')","ac*bd","ac/2","0.5*ad"]:
            rec = sample()
            rec["equations"][0][1] = bad
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.solve(rec)
        rec = sample()
        rec["outputs"].append("ac")
        with self.assertRaises(ValueError):
            self.solve(rec)
        rec = sample()
        rec["axes"]["row"] = 2**30
        with self.assertRaises(ValueError):
            self.solve(rec)
        rec = sample()
        rec["inputs"]["a"].reverse()
        with self.assertRaises(ValueError):
            self.solve(rec)

    @unittest.skipUnless(os.environ.get("KERNELFINDER_TEST_CUDA")=="1","opt-in CUDA")
    def test_cuda_table_and_compiled_readouts(self):
        import cupy as cp
        from .bench import emit
        from .word import word_program
        gpu, first, widened = compile_bank(True)
        self.assertEqual(self.catalog[1:], (first,widened))
        n,depth = 19,5
        for row in [(0,)*8, (1,0,0,1,0,1,1,0), (1,0,-1,-1,1,1,1,1),
                    target(15),target(107),next(target(k) for k,t in enumerate(first) if len(t)==4)]:
            fs = word_program(row,widened[key_of(row)])
            kernel = cp.RawKernel(emit(fs,row),"run")
            for seed in (1009,3011,5011):
                data = np.random.default_rng(seed).integers(0,2**32,(depth,4,n),dtype=np.uint32)
                a,b,c,d = data.transpose(1,0,2)
                expected = np.zeros((2,n),np.uint32)
                for i,weight in enumerate(row):
                    term = (a*c,a*d,b*c,b*d)[i%4].sum(axis=0,dtype=np.uint32)
                    if weight==1:
                        expected[i//4] += term
                    elif weight==-1:
                        expected[i//4] -= term
                src, dst = cp.asarray(data),cp.empty((2,n),dtype=cp.uint32)
                kernel((1,),(128,),(src,dst,np.uint32(n),np.uint32(depth)))
                np.testing.assert_array_equal(dst.get(),expected)
                np.testing.assert_array_equal(src.get(),data)
