# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
