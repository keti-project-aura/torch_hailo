# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `HailoCompilerError` suggests next steps for common DFC parse failures
  (Flatten / shuffle tails, recommended `end_node_names`, blocked norms).
- `compile_onnx()` to lower an existing ONNX file without PT2E, plus
  `end_node_names` and `model_script_builder` on `compile()`, `compile_onnx()`,
  and `lower_to_hailo()` for DFC graph cuts and post-translate ALLS (for example
  HailoRT NMS). No YOLO-specific helpers; detection is shown as a user-guide example.
- `forward()` sets HailoRT's configure `batch_size` to the number of frames in
  the call, so multi-context HEFs (resnet50, shufflenet) get the same throughput
  scaling as `hailortcli benchmark --batch-size`.

- `verbose` (`0` quiet, `1` default, `2` show SDK output) and `log_dir` options on
  `compile()` and `lower_to_hailo()`. By default the Hailo SDK's console output is
  hidden, one `[torch_hailo]` line is logged per step, and no log files are written.
- `optimization_level` (0 to 4) on `compile()` and `lower_to_hailo()` to raise the DFC's
  quantization effort, which fixes much of the accuracy loss on MobileNetV2-type models.
- `HailoCompilerError`, which carries the end of the hidden SDK output when the SDK fails.

### Documentation

- Tested-models notes: MobileNetV2 level-1 remains the main recovery knob
  (Model Zoo-style ``bias_correction`` did not raise cosine further); SqueezeNet
  full-graph Flatten failure with a ``features``-only submodule workaround
  (tutorial 07).
- Tutorial 07: partial models via PyTorch submodules; mixed-precision
  (``a16_w16`` / ``a8_w4``) notes in Tutorial 04 and the user guide.
- Tutorial 06: ONNX path for detection (``compile_onnx``, end nodes, NMS builder).
- Switch Sphinx docs to the PyData theme.
- Tutorials 01–05 (quickstart, workflow, accuracy, quantization, device batching);
  Getting Started keeps install only and points at the tutorial path.
- Tested models table: eight torchvision classifiers on Hailo-8 with accuracy and speed, and what limits each.
- `scripts/benchmark_torchvision.py build` accepts `--model-script`.

### Changed

- Version checks read package metadata instead of importing the Hailo SDK, so
  importing it no longer creates log files in the working directory.

## [0.1.0] - 2026-12-12

First tagged version. Supported target: Hailo-8 with DFC 3.34 and HailoRT 4.24.

### Added

- `compile()` runs `torch.export`, PT2E prepare/calibrate/convert, and the Hailo
  Dataflow Compiler in one call, and keeps the PT2E graph as a CPU reference.
- `HailoModel` with `forward()`, `emulate()`, `session()`, `compare_to_reference()`,
  `save()` and `load()`.
- `forward()` and `emulate()` accept `N` frames on the first axis; outputs keep the
  PyTorch shapes recorded at compile time.
- Calibration set size handling for the DFC, and layout conversion between
  NCHW tensors and NHWC device frames.
- Version warnings for untested DFC, HailoRT, PyTorch, and torchao versions.
- Scripts for a device fixture, a torchvision accuracy/FPS benchmark, and
  profiling of `forward()` and HailoRT's InferModel API.
- Sphinx documentation published to GitHub Pages.
