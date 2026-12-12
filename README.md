# torch-hailo

Compile a PyTorch model to a Hailo HEF with the [PyTorch 2 Export PTQ](https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_ptq.html) flow.

`compile()` runs `torch.export` → `prepare_pt2e` → calibration → `convert_pt2e` → Dataflow Compiler. The `convert_pt2e` graph is the CPU accuracy reference. The Hailo Dataflow Compiler does not import external Q/DQ scales, so lowering sends the batch-norm-folded FP32 graph and the captured calibration inputs to the DFC.

## Documentation

GitHub Pages includes a short tutorial path (quickstart → workflow → accuracy →
quantization → device batching) after the install guide.

- Published site (GitHub Pages): https://keti-project-aura.github.io/torch_hailo/
- Sources: [`docsrc/`](docsrc/) (same layout idea as [torch_tensorrt/docsrc](https://github.com/pytorch/TensorRT/tree/main/docsrc))

Build locally:

```bash
pip install -r docsrc/requirements.txt
sphinx-build -b html docsrc docsrc/_build/html
```

Then open `docsrc/_build/html/index.html`. See [`docsrc/README.md`](docsrc/README.md) for details. The docs workflow builds the site on every relevant push and pull request, and deploys `main` to Pages.

This repository does not redistribute Hailo software. Installers (`*.run`), Dataflow Compiler wheels, HailoRT, drivers (`*.deb`), and an extracted `hailo_ai_sw_suite/` are excluded from Git and source distributions. Install the suite yourself from the [Hailo Developer Zone](https://hailo.ai/developer-zone/).

## Prerequisites

- Python 3.10+
- x86_64 Linux compile host for HEF builds
- A Hailo Dataflow Compiler (DFC) wheel from the [Hailo Developer Zone](https://hailo.ai/developer-zone/). `hailo_sdk_client` is not on PyPI
- Compilation and `emulate()` work without a Hailo device. `forward()` needs HailoRT and a visible device

Supported target: **Hailo-8** only. Hailo-10H is not supported.

| Compile (host) | Run (device) | Status |
| --- | --- | --- |
| DFC 3.34 | HailoRT 4.24 | Verified on hardware (ResNet18, `hailortcli`, `forward()`) |

## Install

Install `torch_hailo` into the environment that holds your DFC. It works with PyTorch 2.9.1 and `torchao==0.17.0`.

Create a virtual environment for DFC 3.34. Clear `PYTHONPATH` first so other workspaces (for example ROS) do not leak into it. DFC 3.34 pins `numpy`, `onnx`, and `protobuf`, and `onnxscript` would otherwise upgrade them, so install with constraints:

```bash
python3.12 -m venv hailo_dfc3_venv && source hailo_dfc3_venv/bin/activate
unset PYTHONPATH
pip install ./hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
printf 'numpy==1.26.4\nonnx==1.16.0\nprotobuf==3.20.3\nml-dtypes<0.5\n' > constraints.txt
pip install -c constraints.txt torchao==0.17.0 onnxscript
pip install -e /path/to/torch_hailo --no-deps
pip check && python -m unittest tests.test_pt2e_flow
```

For the device side (driver, firmware, HailoRT 4.24 and `pyhailort`), build the `hailo8` branch of [hailort-drivers](https://github.com/hailo-ai/hailort-drivers) and tag `v4.24.0` of [hailort](https://github.com/hailo-ai/hailort).

## Example

Compile with a static shape and batch size 1. Calibrate under `torch.no_grad()`, not `torch.inference_mode()`. With fewer than 1024 calibration samples the DFC may drop the optimization level.

```python
import torch
from torch import nn
from torch_hailo import compile


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


torch.manual_seed(0)
model = Tiny().eval()
example_inputs = (torch.randn(1, 3, 32, 32),)
calibration = (torch.randn(1, 3, 32, 32) for _ in range(64))

hailo_model = compile(model, example_inputs, calibration)
report = hailo_model.compare_to_reference(*example_inputs)
print(report.max_abs_error, report.mean_abs_error)

from torch_hailo import HailoModel

hailo_model.save("tiny_hailo")
loaded = HailoModel.load("tiny_hailo")  # HEF + HAR only; no CPU reference
```

On a device:

```python
with hailo_model.session():
    out = hailo_model(*example_inputs)
    frames = torch.randn(16, 3, 32, 32)  # N frames on the first axis
    outs = hailo_model(frames)           # shape (16, ...)
```

The HEF is compiled for single frames, but `forward()` accepts `N` frames on the first axis and streams them through the NPU in one call. On ResNet18 (Hailo-8, Raspberry Pi 5) this raised throughput from about 430 to 1,160 FPS at `N=16`, with identical outputs. If the input is already `torch.channels_last` (for example an image decoded as HWC and permuted), `forward()` skips the layout copy and reaches about 2,010 FPS at `N=16`. `emulate()` also accepts `N` frames but runs them one at a time.

Activations are int8 per-tensor affine and weights are int8 symmetric. Pass a configured `HailoQuantizer` to `compile(..., quantizer=...)` to override the default. Use `set_module_name`, `set_module_type`, or `set_object_type` for selective quantization.

Pass `model_script=` for other Hailo model-script (`.alls`) commands, such as normalization, NMS, or performance parameters.

## Emulator

`HailoModel.emulate()` loads the attached HAR and runs `InferenceContext.SDK_QUANTIZED` on the host. `compare_to_reference()` measures absolute error against the in-process `convert_pt2e` graph. Loaded artifacts keep HEF/HAR only.

## Device test

`tests/test_device_forward.py` runs a compiled HEF on a real device and compares it with the host emulator. The device usually cannot compile, so build a fixture on the compile host and copy it over:

```bash
# Compile host (DFC installed)
python scripts/make_device_fixture.py --out /tmp/fixture
rsync -a /tmp/fixture/ device:~/fixture/

# Device (HailoRT + torch + torch_hailo installed)
TORCH_HAILO_FIXTURE=~/fixture python -m unittest tests.test_device_forward -v
```

Without `TORCH_HAILO_FIXTURE`, `hailo_platform`, or a visible device, these tests are skipped, so CI is unaffected.

## Torchvision benchmark

`scripts/benchmark_torchvision.py` compiles a torchvision classifier and measures top-1, agreement with FP32, and logit cosine for FP32, the PT2E reference, the host emulator, and the device. The data directory is an ImageNet-style folder (for example Imagenette).

```bash
# Compile host
python scripts/benchmark_torchvision.py build --model resnet18 --data DATA --out /tmp/bench
# optional: --model-script "model_optimization_flavor(optimization_level=1)"
rsync -a /tmp/bench/ device:~/bench/

# Device
python scripts/benchmark_torchvision.py device --out ~/bench
```

The DFC without a GPU uses optimization level 0 and only 64 calibration entries by default. `compile()` therefore adds `model_optimization_config(calibration, calibset_size=N)` when you pass more samples, unless your model script already sets it.

## Tested models

Torchvision ImageNet classifiers compiled with the default settings (1024 calibration images) and run on a Hailo-8 in a Raspberry Pi 5, scored on 500 Imagenette validation images mapped to ImageNet classes. "Agree" is the share of images where the device and FP32 give the same top-1 class; FPS is `forward()` with NCHW input at 1 and 8 frames per call.

| Model | FP32 top-1 | Device top-1 | Agree | Cosine | FPS (1 / 8) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| resnet18 | 66.0 | 69.0 | 93% | 0.993 | 411 / 1005 | works |
| mnasnet1_0 | 67.8 | 67.6 | 91% | 0.988 | 275 / 806 | works |
| shufflenet_v2_x1_0 | 66.0 | 65.4 | 91% | 0.980 | 152 / 701 | works, 2 contexts |
| resnet50 | 79.8 | 79.8 | 86% | 0.905 | 22 / 153 | works, 2 contexts |
| regnet_x_400mf | 70.4 | 65.0 | 79% | 0.913 | 345 / 948 | works, some loss |
| mobilenet_v2 | 62.8 | 52.6 | 72% | 0.874 | 329 / 927 | large loss |
| mobilenet_v3_large | 70.2 | 36.2 | 41% | 0.528 | 107 / 408 | not usable at the default settings |
| efficientnet_b0 | 73.8 | 0.0 | 0% | -0.002 | 50 / 51 | not usable, 3 contexts |
| squeezenet1_1 | | | | | | full graph fails (`Flatten`); see notes for a submodule workaround |

Notes:

- The conversion is not the cause of the losses. For the three models with the largest loss, the DFC's floating-point emulation of the compiled graph matches PyTorch exactly (cosine 1.000). The loss comes from the DFC's quantization, which on a machine without a GPU runs at optimization level 0.
- `compile(..., optimization_level=1)` works on a CPU and helps a lot for some models: mobilenet_v2 goes from cosine 0.86 to 0.99 in the host emulator (compile time from 1 to 6 minutes), mobilenet_v3_large from 0.56 to 0.77. efficientnet_b0 only reaches 0.36. Level 2 gave no further gain on mobilenet_v2 and took 9 minutes. On mobilenet_v2, Model Zoo-style `bias_correction` on top of level 1 did not raise emulator cosine further (still ~0.99).
- `squeezenet1_1`: full `compile()` fails on `Flatten` after global pooling. Compiling only `model.features` and keeping `model.classifier` on the host works; the hybrid emulator matched FP32 at cosine ≈ 1.0 on an Imagenette subset (see the partial-model tutorial).
- Models with more than one context are limited by context switches when run one frame at a time (`hailortcli benchmark` and `forward()` both show about 22 FPS for resnet50). Passing several frames in one `forward()` call sets HailoRT's configure `batch_size` to that frame count, so the switches are amortized: about 153 FPS at 8 frames and 370 FPS at 32 frames for resnet50 (close to the CLI figures of 157 / 396).
- The FPS values are for `forward()` including host-side copies; see the speed notes in the user guide.

## Output and log files

The Hailo SDK prints hundreds of lines and writes `hailo_sdk.client.log`, `hailo_sdk.core.log` and `allocator.log` into the working directory. `compile()` hides all of that by default. `verbose` picks how much you see:

| `verbose` | `[torch_hailo]` progress lines | Hailo SDK console output | Warnings and errors |
| --- | --- | --- | --- |
| `0` | no | hidden | shown |
| `1` (default) | one line per step | hidden | shown |
| `2` | one line per step | shown | shown |

```python
hailo_model = compile(model, example_inputs, calibration)                    # verbose=1
hailo_model = compile(model, example_inputs, calibration, verbose=2)         # show everything the SDK prints
hailo_model = compile(model, example_inputs, calibration, verbose=0)         # warnings and errors only
hailo_model = compile(model, example_inputs, calibration, log_dir="sdk_logs")  # keep the SDK log files
```

The setting covers the Hailo SDK and torch_hailo's own progress lines. It does not silence PyTorch or torchao warnings, or messages printed when those packages are imported. No log files are written unless you pass `log_dir`. If the SDK fails, `HailoCompilerError` includes the original exception, short **Suggested next steps** for common parse failures (for example Flatten after pooling, or DFC-recommended `end_node_names`), and the end of the hidden SDK output (even at `verbose=0`). Progress lines use the standard `logging` logger `"torch_hailo"`; configure it like any other logger.

## Limits

- Compile with batch size 1 and the static shape used for `torch.export`; at run time `forward()` and `emulate()` take `N >= 1` frames of that shape on the first axis, and every input must use the same `N`
- Rank-4 inputs are NCHW in PyTorch; DFC calibration is converted to NHWC
- `layer_norm`, `group_norm`, `scaled_dot_product_attention`, `embedding`, and `native_multi_head_attention` are rejected before compile

## License

MIT, see [`LICENSE`](LICENSE). Hailo software (Dataflow Compiler, HailoRT, drivers) is separate and is covered by Hailo's own terms; it is not part of this package.
