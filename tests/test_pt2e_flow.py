"""Check that the Hailo quantizer follows the PT2E tutorial order."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
import torch
from torch import nn

from torch_hailo import (
    HailoModel,
    HailoQuantizer,
    compile,
    convert_pt2e,
    get_hailo_quantization_config,
    lower_to_hailo,
    prepare_pt2e,
)
from torch_hailo.lower import CompileResult, HailoCompileRequest, _requires_allow_hailo8
from torch_hailo.version import _major_minor, warn_if_untested_versions

_HAS_DFC = importlib.util.find_spec("hailo_sdk_client") is not None


def _dfc_test_arch() -> str:
    """Pick the arch the installed DFC can fully compile: 3.x is Hailo-8, 5.x is Hailo-10H."""

    if not _HAS_DFC:
        return "hailo10h"
    import hailo_sdk_client

    major = _major_minor(getattr(hailo_sdk_client, "__version__", "5.5"))
    return "hailo8" if major is not None and major[0] < 5 else "hailo10h"


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(4 * 4 * 4, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class ResidualTiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.skip = nn.Conv2d(3, 8, 1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.relu(self.conv1(x))
        x = self.conv2(x) + residual
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class Branch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Linear(4, 4)
        self.skip = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch(x) + self.skip(x)


class Flat(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(12, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(x, 1))


class Normed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(x))


class FakeCompiler:
    def __init__(self) -> None:
        self.request: HailoCompileRequest | None = None
        self.model: onnx.ModelProto | None = None

    def compile(self, request: HailoCompileRequest) -> CompileResult:
        self.request = request
        self.model = onnx.load(request.onnx_path)
        return CompileResult(hef=b"fake-hef", har=b"fake-har")


def _flow(model: nn.Module, example: tuple[torch.Tensor, ...], batches: int = 4):
    exported = torch.export.export(model.eval(), example).module()
    quantizer = HailoQuantizer(hw_arch="hailo8l").set_global(get_hailo_quantization_config())
    prepared = prepare_pt2e(exported, quantizer)
    with torch.no_grad():
        for _ in range(batches):
            prepared(*tuple(torch.randn_like(tensor) for tensor in example))
    quantized = convert_pt2e(prepared)
    return quantizer, quantized


class Pt2eFlowTest(unittest.TestCase):
    def test_tutorial_flow_records_inputs_and_builds_fp32_onnx(self) -> None:
        torch.manual_seed(0)
        eager = Tiny().eval()
        example = (torch.randn(1, 3, 16, 16),)
        eager_out = eager(*example)
        quantizer, quantized = _flow(eager, example, batches=3)

        float_out = quantizer.float_model(*example)
        self.assertTrue(torch.allclose(eager_out, float_out, atol=1e-5, rtol=1e-5))

        with torch.no_grad():
            reference = quantized(*example)
        self.assertEqual(reference.shape, eager_out.shape)
        self.assertTrue(torch.isfinite(reference).all())
        graph_text = str(quantized.graph)
        self.assertIn("quant", graph_text)

        names = list(quantizer.calibration_store.samples)
        self.assertEqual(len(names), 1)
        self.assertEqual(quantizer.calibration_store.num_samples(names[0]), 3)

        compiler = FakeCompiler()
        hailo_model = lower_to_hailo(quantized, example, quantizer, compiler=compiler)
        self.assertEqual(hailo_model.hef, b"fake-hef")
        self.assertEqual(hailo_model.har, b"fake-har")
        self.assertEqual(hailo_model.hw_arch, "hailo8l")
        self.assertIs(hailo_model.reference_model, quantized)
        self.assertEqual(hailo_model.diagnostics["calibration_samples"], 3)
        request = compiler.request
        self.assertIsNotNone(request)
        assert request is not None
        array = next(iter(request.calibration.values()))
        self.assertEqual(array.shape, (3, 3, 16, 16))
        self.assertEqual(array.dtype, np.float32)
        model = compiler.model
        self.assertIsNotNone(model)
        assert model is not None
        self.assertFalse(any(node.op_type == "QuantizeLinear" for node in model.graph.node))
        opset = next(
            item.version
            for item in model.opset_import
            if item.domain in ("", "ai.onnx")
        )
        self.assertLessEqual(opset, 17)
        self.assertEqual(request.input_shapes[request.input_names[0]], [1, 3, 16, 16])

    def test_compile_api_records_calibration_and_reference(self) -> None:
        torch.manual_seed(3)
        model = Tiny().eval()
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16) for _ in range(5)]
        compiler = FakeCompiler()
        hailo_model = compile(
            model,
            example,
            calibration,
            hw_arch="hailo10h",
            compiler=compiler,
        )
        self.assertEqual(hailo_model.hef, b"fake-hef")
        self.assertIsNotNone(hailo_model.reference_model)
        self.assertEqual(hailo_model.diagnostics["calibration_samples"], 5)
        self.assertEqual(hailo_model.diagnostics["calibration_batches"], 5)
        self.assertTrue(hailo_model.diagnostics["notes"])
        assert compiler.request is not None
        array = next(iter(compiler.request.calibration.values()))
        self.assertEqual(array.shape, (5, 3, 16, 16))
        with torch.no_grad():
            ref = hailo_model.reference_model(*example)
        self.assertEqual(tuple(ref.shape), (1, 5))

    def test_save_and_load_directory(self) -> None:
        model = HailoModel(
            b"fake-hef",
            hw_arch="hailo10h",
            input_names=["x"],
            output_names=["y"],
            har=b"fake-har",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "artifact")
            model.save(path)
            self.assertTrue(os.path.isfile(os.path.join(path, "model.hef")))
            self.assertTrue(os.path.isfile(os.path.join(path, "model.har")))
            self.assertTrue(os.path.isfile(os.path.join(path, "model.json")))
            loaded = HailoModel.load(path)
            self.assertEqual(loaded.hef, b"fake-hef")
            self.assertEqual(loaded.har, b"fake-har")
            self.assertEqual(loaded.input_names, ["x"])
            self.assertEqual(loaded.output_names, ["y"])
            self.assertIsNone(loaded.reference_model)
            self.assertIsNone(loaded.output_shapes)

    def test_output_shapes_survive_save_and_load(self) -> None:
        model = HailoModel(
            b"fake-hef",
            hw_arch="hailo8",
            input_names=["x"],
            output_names=["y"],
            output_shapes=[[1, 10]],
        )
        self.assertEqual(model.output_shapes, [(1, 10)])
        with tempfile.TemporaryDirectory() as directory:
            model.save(directory)
            self.assertEqual(HailoModel.load(directory).output_shapes, [(1, 10)])

    def test_optimization_level_prepends_the_flavor_command(self) -> None:
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16) for _ in range(2)]
        for script, expected in (
            (None, "model_optimization_flavor(optimization_level=1)\n"),
            (
                "performance_param(compiler_optimization_level=max)",
                "model_optimization_flavor(optimization_level=1)\nperformance_param",
            ),
        ):
            compiler = FakeCompiler()
            compile(Tiny().eval(), example, calibration, optimization_level=1, model_script=script, compiler=compiler)
            self.assertTrue(compiler.request.model_script.startswith(expected))

    def test_optimization_level_is_not_added_by_default(self) -> None:
        compiler = FakeCompiler()
        compile(Tiny().eval(), (torch.randn(1, 3, 16, 16),), [torch.randn(1, 3, 16, 16)], compiler=compiler)
        self.assertIsNone(compiler.request.model_script)

    def test_optimization_level_rejects_bad_values_and_conflicts(self) -> None:
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16)]
        for level in (5, -1, 1.5, True, "1"):
            with self.subTest(level=level), self.assertRaises(ValueError):
                compile(Tiny().eval(), example, calibration, optimization_level=level, compiler=FakeCompiler())
        with self.assertRaises(ValueError):
            compile(
                Tiny().eval(),
                example,
                calibration,
                optimization_level=1,
                model_script="model_optimization_flavor(optimization_level=2)",
                compiler=FakeCompiler(),
            )

    def test_default_target_is_hailo8(self) -> None:
        torch.manual_seed(0)
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16) for _ in range(4)]
        compiler = FakeCompiler()
        hailo_model = compile(Tiny().eval(), example, calibration, compiler=compiler)
        self.assertEqual(hailo_model.hw_arch, "hailo8")
        self.assertEqual(compiler.request.hw_arch, "hailo8")

    def test_compile_records_pytorch_output_shapes(self) -> None:
        torch.manual_seed(0)
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16) for _ in range(4)]
        hailo_model = compile(Tiny().eval(), example, calibration, compiler=FakeCompiler())
        self.assertEqual(hailo_model.output_shapes, [(1, 5)])

    def test_forward_without_device_raises(self) -> None:
        model = HailoModel(
            b"fake-hef",
            hw_arch="hailo10h",
            input_names=["x"],
            output_names=["y"],
        )
        with self.assertRaises((ImportError, Exception)):
            model(torch.randn(1, 3, 4, 4))

    def test_emulate_requires_har(self) -> None:
        model = HailoModel(
            b"fake-hef",
            hw_arch="hailo10h",
            input_names=["x"],
            output_names=["y"],
        )
        with self.assertRaises(RuntimeError):
            model.emulate(torch.randn(1, 3, 4, 4))

    def test_compare_to_reference_requires_reference(self) -> None:
        model = HailoModel(
            b"fake-hef",
            hw_arch="hailo10h",
            input_names=["x"],
            output_names=["y"],
            har=b"fake-har",
        )
        with self.assertRaises(RuntimeError):
            model.compare_to_reference(torch.randn(1, 3, 4, 4))

    def test_flatten_records_model_input_not_flattened_activation(self) -> None:
        torch.manual_seed(1)
        example = (torch.randn(1, 3, 2, 2),)
        quantizer, quantized = _flow(Flat().eval(), example, batches=2)
        compiler = FakeCompiler()
        lower_to_hailo(quantized, example, quantizer, compiler=compiler)
        assert compiler.request is not None
        array = next(iter(compiler.request.calibration.values()))
        self.assertEqual(array.shape, (2, 3, 2, 2))

    def test_module_name_config_skips_other_linears(self) -> None:
        torch.manual_seed(2)
        example = (torch.randn(1, 4),)
        model = Branch().eval()
        exported = torch.export.export(model, example).module()
        quantizer = HailoQuantizer().set_module_name("branch", get_hailo_quantization_config())
        prepared = prepare_pt2e(exported, quantizer)
        with torch.no_grad():
            prepared(*example)
        quantized = convert_pt2e(prepared)
        linears = [
            node
            for node in quantized.graph.nodes
            if node.target is torch.ops.aten.linear.default
        ]
        self.assertEqual(len(linears), 2)
        quantized_linear, skipped_linear = linears
        self.assertIn("dequantize", str(quantized_linear.args[1].target))
        self.assertEqual(skipped_linear.args[1].op, "get_attr")
        self.assertIn("skip", str(skipped_linear.args[1].target))

    def test_missing_calibration_raises(self) -> None:
        example = (torch.randn(1, 4),)
        model = nn.Linear(4, 3).eval()
        exported = torch.export.export(model, example).module()
        quantizer = HailoQuantizer().set_global(get_hailo_quantization_config())
        prepared = prepare_pt2e(exported, quantizer)
        quantized = convert_pt2e(prepared)
        with self.assertRaises(RuntimeError):
            lower_to_hailo(quantized, example, quantizer, compiler=FakeCompiler())

    def test_batch_greater_than_one_is_rejected(self) -> None:
        example = (torch.randn(2, 4),)
        quantizer, quantized = _flow(nn.Linear(4, 3).eval(), example, batches=1)
        with self.assertRaises(ValueError):
            lower_to_hailo(quantized, example, quantizer, compiler=FakeCompiler())

    def test_layer_norm_is_rejected_before_compile(self) -> None:
        example = (torch.randn(1, 4),)
        quantizer, quantized = _flow(Normed().eval(), example, batches=1)
        with self.assertRaises(ValueError):
            lower_to_hailo(quantized, example, quantizer, compiler=FakeCompiler())

    def test_set_object_type_accepts_module_and_function(self) -> None:
        config = get_hailo_quantization_config(is_per_channel=False)
        quantizer = HailoQuantizer().set_object_type(nn.Conv2d, config).set_object_type(
            torch.nn.functional.linear, config
        )
        self.assertIn(nn.Conv2d, quantizer.module_type_config)
        self.assertIn(torch.nn.functional.linear, quantizer.operator_type_config)
        self.assertFalse(config.is_qat)
        self.assertEqual(config.weight.qscheme, torch.per_tensor_symmetric)

    def test_version_warning_helper_runs(self) -> None:
        messages = warn_if_untested_versions()
        self.assertIsInstance(messages, list)

    def test_major_minor_parses_local_versions(self) -> None:
        self.assertEqual(_major_minor("3.34.0"), (3, 34))
        self.assertEqual(_major_minor("2.9.1+cpu"), (2, 9))
        self.assertIsNone(_major_minor("unknown"))

    def test_version_matrix_accepts_both_toolchains(self) -> None:
        from torch_hailo import version

        for name, tested in (("hailo_sdk_client", ((3, 34), (5, 5))), ("hailo_platform", ((4, 24), (5, 5)))):
            self.assertEqual(version._EXPECTED[name], tested)

    def test_allow_hailo8_only_when_dfc_gates_the_arch(self) -> None:
        import sys
        import types

        module = types.ModuleType("hailo_sdk_client.hw_consts.hw_arch")
        saved = {
            name: sys.modules.get(name)
            for name in ("hailo_sdk_client", "hailo_sdk_client.hw_consts", module.__name__)
        }
        try:
            for name in ("hailo_sdk_client", "hailo_sdk_client.hw_consts"):
                sys.modules[name] = types.ModuleType(name)

            class LegacyGated:  # DFC 5.x
                LEGACY_OPT_IN_HW_ARCHS = ["hailo8"]

            class Ungated:  # DFC 3.x has no opt-in list
                pass

            sys.modules[module.__name__] = module
            module.HWArch = LegacyGated
            self.assertTrue(_requires_allow_hailo8("hailo8"))
            self.assertFalse(_requires_allow_hailo8("hailo10h"))
            module.HWArch = Ungated
            self.assertFalse(_requires_allow_hailo8("hailo8"))
        finally:
            for name, original in saved.items():
                if original is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original


@unittest.skipUnless(_HAS_DFC, "hailo_sdk_client is not installed")
class DfcEmulatorTest(unittest.TestCase):
    def test_residual_compile_and_compare(self) -> None:
        torch.manual_seed(0)
        model = ResidualTiny().eval()
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16) for _ in range(8)]
        hailo_model = compile(
            model,
            example,
            calibration,
            hw_arch=_dfc_test_arch(),
        )
        self.assertGreater(len(hailo_model.hef), 0)
        self.assertIsNotNone(hailo_model.har)
        report = hailo_model.compare_to_reference(*example)
        self.assertGreaterEqual(report.max_abs_error, 0.0)
        self.assertLess(report.mean_abs_error, 1.0)

    def test_emulate_accepts_a_batch_of_frames(self) -> None:
        torch.manual_seed(0)
        example = (torch.randn(1, 3, 16, 16),)
        calibration = [torch.randn(1, 3, 16, 16) for _ in range(8)]
        hailo_model = compile(Tiny().eval(), example, calibration, hw_arch=_dfc_test_arch())
        frames = torch.randn(3, 3, 16, 16)
        batched = hailo_model.emulate(frames)
        self.assertEqual(batched.shape[0], 3)
        for index in range(3):
            single = hailo_model.emulate(frames[index : index + 1])
            self.assertTrue(torch.equal(batched[index : index + 1], single))
        report = hailo_model.compare_to_reference(frames)
        self.assertLess(report.mean_abs_error, 1.0)

    def test_compile_is_quiet_and_leaves_no_files_by_default(self) -> None:
        code = (
            "import torch\n"
            "from torch import nn\n"
            "from torch_hailo import compile\n"
            "model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU()).eval()\n"
            "example = (torch.randn(1, 3, 16, 16),)\n"
            "compile(model, example, [torch.randn(1, 3, 16, 16) for _ in range(8)], hw_arch=%r)\n"
        ).replace("%r", repr(_dfc_test_arch()))
        source = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        env = dict(os.environ, PYTHONPATH=source + os.pathsep + os.environ.get("PYTHONPATH", ""))
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=directory, env=env, capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertEqual(os.listdir(directory), [])
        self.assertIn("[torch_hailo] Compiling the HEF", result.stderr)
        self.assertLess(len(result.stdout.splitlines()) + len(result.stderr.splitlines()), 30)

    def test_log_dir_keeps_sdk_logs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_dir = os.path.join(directory, "logs")
            compile(
                Tiny().eval(),
                (torch.randn(1, 3, 16, 16),),
                [torch.randn(1, 3, 16, 16) for _ in range(8)],
                hw_arch=_dfc_test_arch(),
                log_dir=log_dir,
            )
            self.assertTrue(os.listdir(log_dir))


if __name__ == "__main__":
    unittest.main()
