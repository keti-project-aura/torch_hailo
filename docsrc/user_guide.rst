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
| Batch size | Fixed to 1 |
| Default ``hw_arch`` | ``hailo8`` |

Compilation
-----------

Pass a ready example input tuple and a calibration iterable of the same shape.
Optional keyword arguments:

- ``hw_arch`` — Hailo architecture string (default ``hailo8``).
- ``model_script`` — optional ALLS / model-script text loaded by the DFC.
- ``quantizer`` — configured :class:`~torch_hailo.HailoQuantizer` (defaults to a
  global Hailo int8 config).
- ``compiler`` — inject a custom compiler (tests use a fake backend).
- ``allow_unsupported_ops`` — skip the pre-check that rejects ops such as
  ``layer_norm`` and ``embedding``.

.. code-block:: python

   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       hw_arch="hailo10h",  # needs DFC 5.x and a Hailo-10H device
       model_script="performance_param(compiler_optimization_level=max)",
   )

Target architecture and ``allow_hailo8()``
------------------------------------------

The default target is Hailo-8 (``hw_arch="hailo8"``), built with DFC 3.x and run
with HailoRT 4.24. Pass ``hw_arch="hailo10h"`` for Hailo-10H with DFC 5.x and
HailoRT 5.x. The DFC installed on the host must match the architecture.

.. code-block:: python

   hailo_model = compile(model, example_inputs, calibration)                      # Hailo-8
   hailo_model = compile(model, example_inputs, calibration, hw_arch="hailo10h")  # Hailo-10H

``allow_hailo8()`` is a Hailo model-script (``.alls``) command, not a Python
API. DFC 5.x treats ``hailo8`` as a legacy architecture that must opt in with
that command, while DFC 3.x rejects it as an unknown command. This package asks
the installed DFC (``HWArch.LEGACY_OPT_IN_HW_ARCHS``) and adds the command only
when it is required, so you never pass it yourself.

Even with the opt-in, DFC 5.5 cannot build a Hailo-8 HEF: its allocator fails
with ``unexpected/unsupported HW arch 8``. A Hailo-8 HEF needs DFC 3.x on the
host and HailoRT 4.x on the device.

Use ``model_script=`` only for other ``.alls`` commands (normalization, NMS,
performance params, and so on).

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

   python scripts/benchmark_torchvision.py build --model resnet18 --hw-arch hailo8 --data DATA --out /tmp/bench
   python scripts/benchmark_torchvision.py device --out ~/bench

On Hailo-8 with ResNet18 and 1024 calibration samples, the device reached the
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
tested set (DFC 3.34 or 5.5, HailoRT 4.24 or 5.5, torch 2.9, torchao 0.17). It
runs automatically inside the DFC compiler path.

Limits and pitfalls
-------------------

- Calibration must use ``torch.no_grad()``. ``torch.inference_mode()`` breaks
  observers.
- Keep ONNX / DFC opset at 17 or below for DFC 5.5.
- Rank-4 inputs are NCHW in PyTorch; DFC calibration is converted to NHWC.
- ``layer_norm``, ``group_norm``, ``scaled_dot_product_attention``,
  ``embedding``, and ``native_multi_head_attention`` are rejected before
  compile unless ``allow_unsupported_ops=True``.
- Without a real DFC, unit tests inject a fake compiler so CI can run without
  Hailo packages.
