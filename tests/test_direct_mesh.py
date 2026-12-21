"""CPU unit tests for DirectMesh (v0.9.0) header declarations and package exports."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_HAS_TORCH = importlib.util.find_spec("torch") is not None


class DirectMeshExportTest(unittest.TestCase):
    @unittest.skipUnless(_HAS_TORCH, "torch not installed")
    def test_direct_mesh_exported_from_oneshot(self) -> None:
        from sparknet import oneshot

        self.assertTrue(hasattr(oneshot, "DirectMesh"))
        self.assertIn("DirectMesh", oneshot.__all__)

    def test_oneshot_init_declares_direct_mesh(self) -> None:
        init_py = (
            Path(__file__).resolve().parents[1]
            / "sparknet"
            / "oneshot"
            / "__init__.py"
        ).read_text()
        self.assertIn("DirectMesh", init_py)
        self.assertIn("BandedExchange", init_py)
        self.assertIn("ROCE_MESH_MAX_SEGS", init_py)

    def test_roce_all_reduce_all_to_all_rows_returns_3d(self) -> None:
        src = (
            Path(__file__).resolve().parents[1]
            / "sparknet"
            / "integration"
            / "vllm"
            / "roce_all_reduce.py"
        ).read_text()
        self.assertIn("0 < inp.shape[0] <= self.world_size * rows", src)
        self.assertIn("return recv", src)
        self.assertNotIn("return recv.reshape(inp.shape)", src)
        self.assertIn("def should_broadcast(", src)
        self.assertIn("self.direct_mesh.broadcast_into(", src)
        self.assertIn("timeout_ms=self._runtime.timeout_ms,", src)

    @unittest.skipUnless(_HAS_TORCH, "torch not installed")
    def test_direct_mesh_timeout_honors_sparknet_roce_timeout_ms(self) -> None:
        import os
        from unittest.mock import patch

        from sparknet.oneshot.mesh import _resolve_mesh_timeout_ms

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARKNET_ROCE_TIMEOUT_MS", None)
            self.assertEqual(_resolve_mesh_timeout_ms(None), 10_000)
            self.assertEqual(_resolve_mesh_timeout_ms(25_000), 25_000)
        with patch.dict(os.environ, {"SPARKNET_ROCE_TIMEOUT_MS": "60000"}, clear=False):
            self.assertEqual(_resolve_mesh_timeout_ms(None), 60_000)
            self.assertEqual(_resolve_mesh_timeout_ms(15_000), 15_000)
        with self.assertRaises(ValueError):
            _resolve_mesh_timeout_ms(0)

    def test_roce_mesh_header_declares_v2_collectives_and_worker(self) -> None:
        hdr = (
            Path(__file__).resolve().parents[1]
            / "include"
            / "sparknet_roce_mesh.h"
        ).read_text()
        for sym in (
            "SPARKNET_ROCE_MESH_ABI_VERSION 2",
            "SPARKNET_ROCE_MESH_MAX_WORLD 8",
            "roce_mesh_exchange_alltoall",
            "roce_mesh_allgather_ring",
            "roce_mesh_worker_ctrl_bytes",
            "roce_mesh_worker_doorbell_off",
            "roce_mesh_worker_done_off",
            "roce_mesh_worker_start",
            "roce_mesh_worker_stop",
            "roce_mesh_worker_active",
            "roce_mesh_worker_enqueue",
        ):
            self.assertIn(sym, hdr)


if __name__ == "__main__":
    unittest.main()
