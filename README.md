# torch-hailo

Compile a PyTorch model to a Hailo HEF with the [PyTorch 2 Export PTQ](https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_ptq.html) flow.

`compile()` runs `torch.export` → `prepare_pt2e` → calibration → `convert_pt2e` → Dataflow Compiler. The `convert_pt2e` graph is the CPU accuracy reference. The Hailo Dataflow Compiler does not import external Q/DQ scales, so lowering sends the batch-norm-folded FP32 graph and the captured calibration inputs to the DFC.

## Documentation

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

Hailo-8 and Hailo-10H use different toolchains. Use the row that matches your device:

| Device | Compile (host) | Run (device) | Status |
| --- | --- | --- | --- |
| Hailo-8 | DFC 3.34 | HailoRT 4.24 | HEF verified on hardware (`hailortcli`) |
| Hailo-10H | DFC 5.5 | HailoRT 5.5 | Compile and `emulate()` verified, no hardware test yet |

DFC 5.5 cannot build a Hailo-8 HEF: its allocator fails with `unexpected/unsupported HW arch 8`, even with `allow_hailo8()`. HailoRT 5.5 drivers and firmware cover Hailo-10 only. For Hailo-8, use DFC 3.x on the host and the HailoRT 4.x `hailo8` branch on the device.

## Install

Install `torch_hailo` into the environment that holds your DFC. Both toolchains work with PyTorch 2.9.1 and `torchao==0.17.0`.

**Hailo-10H.** Install the Hailo AI Software Suite so it creates `hailo_venv`, then install this package into it:

```bash
source /path/to/hailo_ai_sw_suite/hailo_venv/bin/activate
pip install torchao==0.17.0
pip install -e /path/to/torch_hailo
python -m unittest tests.test_pt2e_flow
```

**Hailo-8.** Create a separate virtual environment for DFC 3.34. Clear `PYTHONPATH` first so other workspaces (for example ROS) do not leak into it. DFC 3.34 pins `numpy`, `onnx`, and `protobuf`, and `onnxscript` would otherwise upgrade them, so install with constraints:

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

Batch size must be 1 with a static shape. Calibrate under `torch.no_grad()`, not `torch.inference_mode()`. With fewer than 1024 calibration samples the DFC may drop the optimization level.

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

hailo_model = compile(model, example_inputs, calibration)  # hw_arch="hailo8" by default; "hailo10h" needs DFC 5.x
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
```

Activations are int8 per-tensor affine and weights are int8 symmetric. Pass a configured `HailoQuantizer` to `compile(..., quantizer=...)` to override the default. Use `set_module_name`, `set_module_type`, or `set_object_type` for selective quantization.

### `hw_arch` (default `"hailo8"`)

The default target is Hailo-8, built with DFC 3.x and run with HailoRT 4.24. Pass `hw_arch="hailo10h"` for Hailo-10H with DFC 5.x and HailoRT 5.x. The DFC installed on the host must match the architecture.

```python
hailo_model = compile(model, example_inputs, calibration)                      # Hailo-8
hailo_model = compile(model, example_inputs, calibration, hw_arch="hailo10h")  # Hailo-10H
```

`allow_hailo8()` is a Hailo model-script (`.alls`) command, not a `torch_hailo` Python API. DFC 5.x treats `hailo8` as a legacy architecture that must opt in with that command, while DFC 3.x rejects the command as unknown. This package asks the installed DFC (`HWArch.LEGACY_OPT_IN_HW_ARCHS`) and adds `allow_hailo8()` only when it is required, so you never pass it yourself. Even with the opt-in, DFC 5.5 stops at the allocator (see Prerequisites), so a Hailo-8 HEF needs DFC 3.x.

Use `model_script=` only for other `.alls` commands (normalization, NMS, performance params, and so on).

## Emulator

`HailoModel.emulate()` loads the attached HAR and runs `InferenceContext.SDK_QUANTIZED` on the host. `compare_to_reference()` measures absolute error against the in-process `convert_pt2e` graph. Loaded artifacts keep HEF/HAR only.

## Device test

`tests/test_device_forward.py` runs a compiled HEF on a real device and compares it with the host emulator. The device usually cannot compile, so build a fixture on the compile host and copy it over:

```bash
# Compile host (DFC installed)
python scripts/make_device_fixture.py --hw-arch hailo8 --out /tmp/fixture
rsync -a /tmp/fixture/ device:~/fixture/

# Device (HailoRT + torch + torch_hailo installed)
TORCH_HAILO_FIXTURE=~/fixture python -m unittest tests.test_device_forward -v
```

Without `TORCH_HAILO_FIXTURE`, `hailo_platform`, or a visible device, these tests are skipped, so CI is unaffected.

## Torchvision benchmark

`scripts/benchmark_torchvision.py` compiles a torchvision classifier and measures top-1, agreement with FP32, and logit cosine for FP32, the PT2E reference, the host emulator, and the device. The data directory is an ImageNet-style folder (for example Imagenette).

```bash
# Compile host
python scripts/benchmark_torchvision.py build --model resnet18 --hw-arch hailo8 --data DATA --out /tmp/bench
rsync -a /tmp/bench/ device:~/bench/

# Device
python scripts/benchmark_torchvision.py device --out ~/bench
```

The DFC without a GPU uses optimization level 0 and only 64 calibration entries by default. `compile()` therefore adds `model_optimization_config(calibration, calibset_size=N)` when you pass more samples, unless your model script already sets it.

## Limits

- Batch size 1 and the same static shape used for `torch.export`
- Rank-4 inputs are NCHW in PyTorch; DFC calibration is converted to NHWC
- `layer_norm`, `group_norm`, `scaled_dot_product_attention`, `embedding`, and `native_multi_head_attention` are rejected before compile
