"""Tests for native C/C++/CUDA header discovery, CLI paths, and public host-proxy bindings."""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import io
import json
import types
import unittest
from pathlib import Path
from unittest import mock

import sparknet
from sparknet import cli, native

_PROXY_SPEC = importlib.util.spec_from_file_location(
    "_test_sparknet_proxy",
    Path(__file__).resolve().parents[1] / "sparknet" / "oneshot" / "_proxy.py",
)
assert _PROXY_SPEC is not None and _PROXY_SPEC.loader is not None
_proxy = importlib.util.module_from_spec(_PROXY_SPEC)
_PROXY_SPEC.loader.exec_module(_proxy)


class NativePathsTest(unittest.TestCase):
    def test_include_dir_and_headers(self) -> None:
        inc = sparknet.include_dir()
        self.assertTrue(inc.is_dir())
        for name in (
            "sparknet.h",
            "sparknet.hpp",
            "sparknet_version.h",
            "sparknet_config.h",
            "sparknet_roce_proxy.h",
            "sparknet_roce_mesh.h",
            "sparknet_roce_device.cuh",
        ):
            self.assertTrue((inc / name).is_file(), f"missing header {name}")
        self.assertEqual(inc, native.include_dir())
        self.assertEqual(len(native.header_files()), 7)

    def test_version_header_matches_python_version(self) -> None:
        ver_h = (native.include_dir() / "sparknet_version.h").read_text()
        self.assertIn(f'#define SPARKNET_VERSION_STRING "{sparknet.__version__}"', ver_h)
        major, minor, patch = (int(x) for x in sparknet.__version__.split(".")[:3])
        self.assertIn(f"#define SPARKNET_VERSION_MAJOR {major}", ver_h)
        self.assertIn(f"#define SPARKNET_VERSION_MINOR {minor}", ver_h)
        self.assertIn(f"#define SPARKNET_VERSION_PATCH {patch}", ver_h)

    def test_c_sources_and_flags(self) -> None:
        sources = sparknet.c_sources()
        self.assertEqual([p.name for p in sources], ["_roce_proxy.c", "_roce_config.c"])
        for src in sources:
            self.assertTrue(src.is_file())
        self.assertEqual(native.cflags(), [f"-I{native.include_dir()}"])
        self.assertEqual(native.ldflags(), ["-libverbs", "-lpthread"])

    def test_cli_paths_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["paths", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(Path(payload["include_dir"]), native.include_dir())
        self.assertEqual(len(payload["c_sources"]), 2)
        self.assertIn("-libverbs", payload["ldflags"])

    def test_cli_paths_include(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["paths", "--include"])
        self.assertEqual(rc, 0)
        self.assertEqual(Path(buf.getvalue().strip()), native.include_dir())


class PublicProxyLifecycleTest(unittest.TestCase):
    def test_unloaded_proxy_helpers_are_noops(self) -> None:
        with mock.patch.object(_proxy, "_LIB", None):
            self.assertFalse(_proxy.is_loaded())
            self.assertIsNone(_proxy.get_host_busy_callbacks())
            self.assertIsNone(_proxy.host_busy_exit_cb_addr())
            self.assertIsNone(_proxy.host_poll_busy_exit_cb_addr())
            self.assertFalse(_proxy.get_host_wake())
            self.assertEqual(_proxy.get_host_busy(), 0)
            self.assertEqual(_proxy.get_host_poll_busy(), 0)
            _proxy.wake_all()
            _proxy.host_busy_enter()
            _proxy.host_busy_exit()
            _proxy.host_poll_busy_enter()
            _proxy.host_poll_busy_exit()
            with _proxy.host_busy(), _proxy.host_busy(poll=True):
                pass

    def test_loaded_proxy_callbacks_and_context_manager(self) -> None:
        events: list[str] = []
        cb_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        cb_busy = cb_type(lambda _: None)
        cb_poll = cb_type(lambda _: None)

        fake_lib = types.SimpleNamespace(
            roce_wake_all=lambda: events.append("wake"),
            roce_get_host_wake=lambda: 1,
            roce_host_busy_enter=lambda: events.append("busy_enter"),
            roce_host_busy_exit=lambda: events.append("busy_exit"),
            roce_host_busy_exit_cb=cb_busy,
            roce_get_host_busy=lambda: 1,
            roce_host_poll_busy_enter=lambda: events.append("poll_enter"),
            roce_host_poll_busy_exit=lambda: events.append("poll_exit"),
            roce_host_poll_busy_exit_cb=cb_poll,
            roce_get_host_poll_busy=lambda: 2,
        )
        with mock.patch.object(_proxy, "_LIB", fake_lib):
            self.assertTrue(_proxy.is_loaded())
            self.assertTrue(_proxy.get_host_wake())
            self.assertEqual(_proxy.get_host_busy(), 1)
            self.assertEqual(_proxy.get_host_poll_busy(), 2)
            cbs = _proxy.get_host_busy_callbacks()
            self.assertIsNotNone(cbs)
            assert cbs is not None
            self.assertIsInstance(cbs.exit_cb_ptr, ctypes.c_void_p)
            self.assertIsInstance(cbs.poll_exit_cb_ptr, ctypes.c_void_p)
            self.assertEqual(cbs.exit_cb_ptr.value, _proxy.host_busy_exit_cb_addr())
            self.assertEqual(cbs.poll_exit_cb_ptr.value, _proxy.host_poll_busy_exit_cb_addr())
            _proxy.wake_all()
            with _proxy.host_busy():
                pass
            with _proxy.host_busy(poll=True):
                pass
        self.assertEqual(
            events,
            ["wake", "busy_enter", "busy_exit", "poll_enter", "poll_exit"],
        )


if __name__ == "__main__":
    unittest.main()
