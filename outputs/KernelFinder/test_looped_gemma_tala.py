"""Unit tests for Looped-Gemma + TALA architecture, KV compression math, and zero-copy PTX bridge."""
import importlib.util
from random import Random
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for Looped-Gemma + TALA tests")
class LoopedGemmaTALATests(unittest.TestCase):
    def test_tala_kv_cache_compression_math(self):
        from instruction_lab.looped_gemma_tala import LoopedGemmaConfig, kv_cache_analysis

        cfg = LoopedGemmaConfig(loop_steps=4, use_tala=True)
        stats = kv_cache_analysis(cfg, seq_len=8192, dtype_bytes=2)
        self.assertEqual(stats["effective_depth"], 24)
        self.assertEqual(stats["stored_layers"], 6)
        self.assertGreater(stats["compression_vs_naive_per_loop_stage"], 2.0)
        self.assertGreater(stats["compression_vs_naive_shared_bank"], 3.0)
        self.assertLess(stats["tala_shared_bank_kv_bytes"], stats["tala_per_loop_stage_kv_bytes"])
        self.assertLess(stats["tala_per_loop_stage_kv_bytes"], stats["looped_naive_kv_bytes"])

    def test_looped_gemma_tala_forward_and_backward_cpu(self):
        import torch
        from instruction_lab.looped_gemma_tala import (
            LoopedGemmaConfig,
            LoopedGemmaTALA,
            make_multihop_batch,
        )

        cfg = LoopedGemmaConfig(
            vocab_size=32, hidden_size=64, intermediate_size=128,
            num_heads=4, num_kv_heads=2, head_dim=16,
            num_global_kv_heads=1, global_head_dim=32,
            sliding_window=8, loop_steps=2,
            tala_base_dim=12, tala_stage_dim=4,
            tala_global_base_dim=24, tala_global_stage_dim=8,
            use_tala=True, use_loop_adapter=True,
        )
        model = LoopedGemmaTALA(cfg)
        x, y = make_multihop_batch(2, num_pairs=6, hops=3, vocab_size=32, rng=Random(42), device="cpu")
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, x.shape[1], 32))
        self.assertTrue(torch.isfinite(logits).all())
        loss = torch.nn.functional.cross_entropy(logits.view(-1, 32), y.view(-1), ignore_index=-100)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))

    def test_zero_copy_ptx_bridge_parity_on_cuda(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        from instruction_lab.looped_gemma_tala import LoopedGemmaConfig, LoopedGemmaTALA
        from instruction_lab.torch_bridge import load_dual_rmsnorm_runner

        torch.manual_seed(1009)
        cfg = LoopedGemmaConfig(
            vocab_size=32, hidden_size=256, intermediate_size=512,
            num_heads=4, num_kv_heads=2, head_dim=64,
            num_global_kv_heads=1, global_head_dim=128,
            sliding_window=16, loop_steps=2,
            tala_base_dim=48, tala_stage_dim=16,
            tala_global_base_dim=96, tala_global_stage_dim=32,
            use_tala=True, use_loop_adapter=True,
        )
        model = LoopedGemmaTALA(cfg).cuda().eval()
        inp = torch.randint(0, 32, (2, 16), device="cuda")
        with torch.no_grad():
            ref = model(inp).clone()

        for plan_key in ("stage_0_5", "stage_0_4/stage_4_5"):
            runner = load_dual_rmsnorm_runner(width=256, plan_key=plan_key, block=64, vector_io=True, use_fma=True)
            try:
                model.attach_recursive_ptx(runner)
                with torch.no_grad():
                    got = model(inp)
                max_diff = (got - ref).abs().max().item()
                self.assertLess(max_diff, 5e-4, f"{plan_key} exceeded tolerance: {max_diff}")
            finally:
                model.detach_recursive_ptx()
                runner.close()

    def test_dual_ptx_rmsnorm_plus_geglu_and_fp4_tala_base(self):
        import numpy as np
        from instruction_lab.fp4_e2m1 import (
            E2M1_TABLE,
            bf16_u32_to_fp32,
            dequantize_e2m1_group32,
            emit_gemma4_kv_dot_ptx,
            fp32_to_bf16_u32,
            quantize_e2m1_group32,
        )

        # Verify exact round-trip for all 16 OCP MXFP4 E2M1 codes.
        exact = np.tile(E2M1_TABLE, (2, 2)).astype(np.float32)  # [2, 32]
        packed, half_sc = quantize_e2m1_group32(exact)
        reconstructed = dequantize_e2m1_group32(packed, half_sc)
        np.testing.assert_allclose(reconstructed, exact, atol=1e-6, rtol=1e-6)

        bf_packed = fp32_to_bf16_u32(exact)
        np.testing.assert_allclose(bf16_u32_to_fp32(bf_packed), exact, atol=1e-2, rtol=1e-2)

        ptx = emit_gemma4_kv_dot_ptx("sm_89", head_dim=512, tokens_per_thread=4)
        self.assertIn("prmt.b32", ptx)
        self.assertIn("ld.global.v4.u32", ptx)
        self.assertIn("fma.rn.f32", ptx)

        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        from instruction_lab.looped_gemma_tala import LoopedGemmaConfig, LoopedGemmaTALA, kv_cache_analysis
        from instruction_lab.torch_bridge import load_dual_rmsnorm_runner, load_geglu_runner

        cfg = LoopedGemmaConfig(
            vocab_size=32, hidden_size=256, intermediate_size=512,
            num_heads=4, num_kv_heads=2, head_dim=64,
            num_global_kv_heads=1, global_head_dim=128,
            sliding_window=16, loop_steps=2,
            tala_base_dim=48, tala_stage_dim=16,
            tala_global_base_dim=96, tala_global_stage_dim=32,
            use_tala=True, use_loop_adapter=True, use_fp4_tala_base=True,
        )
        kv_fp4 = kv_cache_analysis(cfg, seq_len=8192, dtype_bytes=2)
        kv_bf16 = kv_cache_analysis(LoopedGemmaConfig(**{**cfg.__dict__, "use_fp4_tala_base": False}), 8192, 2)
        self.assertLess(kv_fp4["tala_shared_bank_kv_bytes"], kv_bf16["tala_shared_bank_kv_bytes"])

        torch.manual_seed(3011)
        model = LoopedGemmaTALA(cfg).cuda().eval()
        inp = torch.randint(0, 32, (2, 16), device="cuda")
        with torch.no_grad():
            ref = model(inp).clone()
        dn = load_dual_rmsnorm_runner(width=256, plan_key="stage_0_5", block=64, vector_io=True, use_fma=True)
        gg = load_geglu_runner(width=512, plan_key="stage_0_4", block=128, vector_io=True, use_fma=True)
        try:
            model.attach_recursive_ptx(dn, gg)
            with torch.no_grad():
                got = model(inp)
            self.assertLess((got - ref).abs().max().item(), 1e-3)
        finally:
            model.detach_recursive_ptx()
            dn.close()
            gg.close()


if __name__ == "__main__":
    unittest.main()
