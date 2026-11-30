import unittest
from unittest.mock import patch

import hw_probe as hw


class HardwareProbeTests(unittest.TestCase):
    def test_counter_values_require_numeric_evidence(self):
        header = '"ID","Kernel Name","dram__bytes_write.sum","dram__bytes_read.sum"\n'
        units = '"","","byte","byte"\n'
        self.assertIsNone(hw.numeric_counters(header + units))
        unavailable = header + units + '"0","KF_copy","n/a","100"'
        self.assertIsNone(hw.numeric_counters(unavailable))
        output = "==PROF== Connected\n" + header + units + '"0","KF_copy","2,048","0"'
        self.assertEqual(hw.numeric_counters(output), {"dram__bytes_write.sum": 2048, "dram__bytes_read.sum": 0})
        self.assertEqual(hw.ncu_counters(None, 0)["status"], "tool_not_found")
        with patch.object(hw, "run", return_value=(1, "", "ERR_NVGPUCTRPERM")):
            self.assertEqual(hw.ncu_counters("ncu", 0)["status"], "permission_denied")
        with patch.object(hw, "run", return_value=(0, output, "")):
            self.assertEqual(hw.ncu_counters("ncu", 0)["status"], "collected")

    def test_vendor_cli_presence_does_not_imply_kernel_execution(self):
        pci = {"candidates": [{"platform": "amd", "vendor_device": "1002:abcd"}]}
        tools = {"rocprofv3": "/opt/rocm/bin/rocprofv3", "msprof": "/sdk/msprof"}
        with patch.object(hw, "find_tool", side_effect=lambda n, roots: tools.get(n)), \
             patch.object(hw, "run", return_value=(0, "test output", "")):
            result = hw.platforms(pci)
        self.assertEqual(result["amd"]["kernel_execution"], "not_measured")
        self.assertEqual(result["amd"]["pci_candidates"], pci["candidates"])
        self.assertEqual(result["amd"]["tool_checks"]["rocprofv3"]["arguments"], ["--list-avail"])
        self.assertEqual(result["ascend"]["tool_checks"]["msprof"]["arguments"], ["--help"])
        self.assertEqual(result["ascend"]["pci_candidates"], [])

    def test_no_cuda_returns_discovery_report(self):
        with patch.object(hw, "pci_inventory", return_value={"candidates": []}), \
             patch.object(hw, "find_tool", return_value=None), \
             patch.object(hw, "probe_cuda", side_effect=ImportError("no CuPy")):
            result = hw.profile()
        self.assertEqual(result["measured"]["status"], "unavailable")
        self.assertEqual(result["reported"], {})
        self.assertTrue(all(v["values"] == {} for v in result["counters"].values()))


if __name__ == "__main__":
    unittest.main()
