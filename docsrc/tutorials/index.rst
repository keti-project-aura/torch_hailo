Tutorials
=========

Step-by-step paths that use the public API. Install the toolchain first
(:doc:`../getting_started`), then work through these in order.

.. toctree::
   :maxdepth: 1

   01_quickstart
   02_workflow
   03_accuracy
   04_quantization
   05_device_batching
   06_onnx_detection
   07_partial_model

.. list-table::
   :header-rows: 1

   * - Tutorial
     - What you do
   * - 01 Quickstart
     - Compile a tiny CNN, emulate it, save and load the artifact
   * - 02 Workflow
     - Separate host compile from device run
   * - 03 Accuracy
     - Compare FP32, PT2E, emulator, and device numbers
   * - 04 Quantization
     - Raise DFC effort and see what the PT2E quantizer does (and does not)
   * - 05 Device batching
     - Use ``session()``, frame batches, and ``channels_last`` for speed
   * - 06 ONNX detection
     - Cut a detector ONNX at end nodes and attach HailoRT NMS via a script builder
   * - 07 Partial models
     - Compile a PyTorch submodule (backbone) and keep the rest on the host

The :doc:`../user_guide` keeps the full option list, limits, and measured model
table. Come back here when you want a guided exercise instead of a reference.
