User Guide
==========

What :func:`~torch_hailo.compile` does
--------------------------------------

:func:`torch_hailo.compile` is the one-call product path. It:

1. Exports the model with ``torch.export``.
2. Runs PT2E prepare / calibrate / convert (static int8).
3. Attaches the converted graph as ``reference_model``.
4. Lowers the batch-norm-folded FP32 graph plus calibration inputs through the
   Hailo Dataflow Compiler to a HEF (and keeps the HAR for emulation).

The DFC does not consume external Q/DQ scales. PT2E is the accuracy reference;
DFC still runs its own calibration on the folded FP32 graph.

Supported scope
---------------

| Item | Status |
| --- | --- |
| Graph | Full graph to one HEF |
| Quantization | Static int8 PTQ only |
| Dynamic shapes | Not supported |
| Batch size | Compiled for 1; ``forward()`` and ``emulate()`` accept ``N`` frames |
| Target device | Hailo-8 (DFC 3.34, HailoRT 4.24) |

Compilation
-----------

Pass a ready example input tuple and a calibration iterable of the same shape.
Optional keyword arguments:

- ``model_script`` — optional ALLS / model-script text loaded by the DFC.
- ``quantizer`` — configured :class:`~torch_hailo.HailoQuantizer` (defaults to a
  global Hailo int8 config).
- ``compiler`` — inject a custom compiler (tests use a fake backend).
- ``allow_unsupported_ops`` — skip the pre-check that rejects ops such as
  ``layer_norm`` and ``embedding``.
- ``verbose`` — ``0``, ``1`` (default) or ``2``; see :ref:`output-and-logs`.
- ``log_dir`` — folder that keeps the Hailo SDK log files.

.. code-block:: python

   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       model_script="performance_param(compiler_optimization_level=max)",
   )

.. _output-and-logs:

Output and log files
~~~~~~~~~~~~~~~~~~~~

The Hailo SDK prints hundreds of lines per compile and writes
``hailo_sdk.client.log``, ``hailo_sdk.core.log`` and ``allocator.log`` into the
working directory. ``compile()`` hides that by default. ``verbose`` selects how
much you see:

.. list-table::
   :header-rows: 1

   * - ``verbose``
     - ``[torch_hailo]`` progress lines
     - Hailo SDK console output
     - Warnings and errors
   * - ``0``
     - none
     - hidden
     - shown
   * - ``1`` (default)
     - one line per step
     - hidden
     - shown
   * - ``2``
     - one line per step
     - shown
     - shown

The setting covers the Hailo SDK and torch_hailo's own progress lines. It does
not silence PyTorch or torchao warnings, or messages printed when those packages
are imported.

No log files are written unless you pass ``log_dir``, which keeps the SDK's log
files in that folder. While compiling, the working directory is switched to a
temporary folder and restored afterwards, because the SDK's native allocator
writes into the current directory.

If the SDK fails, the end of the hidden output (also at ``verbose=0``) is attached to the
:class:`~torch_hailo.HailoCompilerError` message. Progress lines use the standard
``logging`` logger ``"torch_hailo"``; when your application has set up no
logging, they go to stderr. Output is captured at the file-descriptor level, so
it is hidden for native code too, but the capture is process-wide and also
swallows output of other threads while ``compile()`` runs.

Inference
---------

:class:`~torch_hailo.HailoModel` wraps HEF bytes (and optional HAR).

- :meth:`~torch_hailo.HailoModel.forward` — device inference via HailoRT.
  Prefer :meth:`~torch_hailo.HailoModel.session` so the VDevice / InferModel
  stay open across calls.
- :meth:`~torch_hailo.HailoModel.emulate` — SDK quantized emulator from the HAR
  (no device). Requires a HAR produced at compile time.
- :meth:`~torch_hailo.HailoModel.compare_to_reference` — max / mean absolute
  error against ``reference_model``.

Persistence
-----------

:meth:`~torch_hailo.HailoModel.save` writes a directory containing ``model.hef``,
``model.har`` (when present), and ``model.json`` (architecture, input and output
names, and the PyTorch output shapes). :meth:`~torch_hailo.HailoModel.load`
restores them. The CPU ``reference_model`` is not serialized; re-attach it
after load if you still need accuracy checks.

Outputs of :meth:`~torch_hailo.HailoModel.forward` and
:meth:`~torch_hailo.HailoModel.emulate` are reshaped to the shapes the PyTorch
model returned, for example ``(1, 1000)`` for a classifier, so they can be
compared directly with the reference.

Batched frames
--------------

The HEF is compiled for single frames (batch 1), but
:meth:`~torch_hailo.HailoModel.forward` accepts ``N`` frames on the first axis
and streams them through the NPU in one call. Every input must use the same
``N``, and each output comes back with ``N`` on the first axis. Frame order is
preserved and the numbers match single-frame calls. Outputs whose recorded shape
has no leading axis of 1 cannot be batched and raise an error.

.. code-block:: python

   with hailo_model.session():
       outs = hailo_model(torch.randn(16, 3, 32, 32))  # shape (16, ...)

On ResNet18 (Hailo-8 on a Raspberry Pi 5) ``forward()`` went from about 430 FPS
at ``N=1`` to 890 FPS at ``N=4`` and 1,160 FPS at ``N=16``.
:meth:`~torch_hailo.HailoModel.emulate` accepts ``N`` frames but emulates them
one at a time.

Memory layout of the input
~~~~~~~~~~~~~~~~~~~~~~~~~~

The device wants NHWC frames, so ``forward()`` permutes an NCHW tensor and
copies it. That copy is skipped when the input tensor is already
``torch.channels_last``, for example an image decoded as HWC and permuted to
NCHW, or ``x.contiguous(memory_format=torch.channels_last)``. Elementwise
preprocessing such as normalization keeps that layout. On the same ResNet18
setup, ``channels_last`` input ran at about 520 FPS at ``N=1``, 1,270 FPS at
``N=4``, and 2,010 FPS at ``N=16``, against 1,160 FPS for a plain NCHW batch of
16. The CLI benchmark of the HEF alone reaches about 2,500 FPS.

Calibration set size
--------------------

Without a GPU the DFC runs at optimization level 0 and uses only 64
calibration entries by default. When you pass more samples,
:func:`~torch_hailo.compile` adds
``model_optimization_config(calibration, calibset_size=N)`` to the model script,
unless your ``model_script`` already sets it.

Benchmark script
----------------

``scripts/benchmark_torchvision.py`` compiles a torchvision classifier and
reports top-1, agreement with FP32, and logit cosine for FP32, the PT2E
reference, the host emulator, and the device. Run ``build`` on the compile host,
copy the output directory to the device, then run ``device``:

.. code-block:: bash

   python scripts/benchmark_torchvision.py build --model resnet18 --data DATA --out /tmp/bench
   python scripts/benchmark_torchvision.py device --out ~/bench

On ResNet18 and 1024 calibration samples, the device reached the
same top-1 as FP32 within sampling noise (argmax agreement 93% on 500 Imagenette
images), 97% agreement with the emulator, and about 2,500 FPS for the HEF alone
(``hailortcli benchmark``). ``forward()`` on a single image is slower because of
host-side layout conversion and copies.

Advanced APIs
-------------

For step-by-step control:

1. ``torch.export.export(...).module()``
2. :func:`torch_hailo.prepare_pt2e` (re-exported from torchao)
3. Run calibration under ``torch.no_grad()``
4. :func:`torch_hailo.convert_pt2e` (re-exported from torchao)
5. :func:`torch_hailo.lower_to_hailo`

Quantizer helpers live under :mod:`torch_hailo.quantizer`
(:class:`~torch_hailo.HailoQuantizer`,
:func:`~torch_hailo.get_hailo_quantization_config`).

Version check
-------------

:func:`torch_hailo.version.warn_if_untested_versions` emits warnings when the
installed DFC / HailoRT / PyTorch / torchao major.minor versions are outside the
tested set (DFC 3.34, HailoRT 4.24, torch 2.9, torchao 0.17). It
runs automatically inside the DFC compiler path.

Limits and pitfalls
-------------------

- Calibration must use ``torch.no_grad()``. ``torch.inference_mode()`` breaks
  observers.
- Rank-4 inputs are NCHW in PyTorch; DFC calibration is converted to NHWC.
- ``layer_norm``, ``group_norm``, ``scaled_dot_product_attention``,
  ``embedding``, and ``native_multi_head_attention`` are rejected before
  compile unless ``allow_unsupported_ops=True``.
- Without a real DFC, unit tests inject a fake compiler so CI can run without
  Hailo packages.
