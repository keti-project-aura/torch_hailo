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

.. list-table::
   :header-rows: 1

   * - Item
     - Status
   * - Graph
     - Full graph to one HEF
   * - Quantization
     - DFC static PTQ (default ``a8_w8``); optional ``a8_w4`` / ``a16_w16`` via
       ``model_script`` (see :ref:`mixed-precision`)
   * - Dynamic shapes
     - Not supported
   * - Batch size
     - Compiled for 1; ``forward()`` and ``emulate()`` accept ``N`` frames
   * - Target device
     - Hailo-8 (DFC 3.34, HailoRT 4.24)

Compilation
-----------

Pass a ready example input tuple and a calibration iterable of the same shape.
Optional keyword arguments:

- ``model_script`` — optional ALLS / model-script text loaded by the DFC.
- ``model_script_builder`` — callable ``(runner) -> str`` invoked **after** DFC
  ``translate_onnx_model``. Use it when ALLS needs HN layer names that exist
  only after translate (for example HailoRT NMS). The returned text is merged
  after ``model_script``.
- ``end_node_names`` — ONNX node names passed to DFC translate to cut the graph
  before an unsupported tail (decode heads, etc.).
- ``quantizer`` — configured :class:`~torch_hailo.HailoQuantizer` (defaults to a
  global Hailo int8 config).
- ``compiler`` — inject a custom compiler (tests use a fake backend).
- ``allow_unsupported_ops`` — skip the pre-check that rejects ops such as
  ``layer_norm`` and ``embedding``.
- ``verbose`` — ``0``, ``1`` (default) or ``2``; see :ref:`output-and-logs`.
- ``log_dir`` — folder that keeps the Hailo SDK log files.
- ``optimization_level`` — ``0`` to ``4``, how much effort the DFC spends on
  quantization. Unset, the DFC uses level 0 on a machine without a GPU; level 1
  runs on a CPU and can recover much of the lost accuracy (see
  :ref:`tested-models`).

.. code-block:: python

   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       model_script="performance_param(compiler_optimization_level=max)",
   )

.. _mixed-precision:

Mixed precision (model script)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The NPU does not support float32 compute. ``FormatType.FLOAT32`` on HailoRT
vstreams (what :meth:`~torch_hailo.HailoModel.forward` uses) is host I/O only:
buffers stay float on the host while the HEF still runs integer math.

Default HEF precision is **a8_w8**. Pass DFC ``quantization_param`` commands in
``model_script`` to change selected layers:

.. list-table::
   :header-rows: 1

   * - ``precision_mode``
     - Effect
   * - ``a8_w8``
     - Default 8-bit activations and weights
   * - ``a8_w4``
     - 4-bit weights (less memory; often pair with finetune)
   * - ``a16_w16``
     - 16-bit activations and weights on **supported** layers; slower

.. code-block:: python

   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       optimization_level=1,
       model_script="quantization_param({*conv*}, precision_mode=a16_w16)\n",
   )

Use HN layer names (or supported wildcards). Unsupported combinations fail at
optimize. Prefer a few layers with high quantization noise rather than forcing
the whole network to 16-bit. Tutorial :doc:`tutorials/04_quantization` exercise E
walks through the same knob.

Partial graphs
~~~~~~~~~~~~~~

To accelerate only part of a larger network (for example a 3D detector backbone),
export a **submodule** whose ``forward`` matches the Hailo inputs/outputs and
call :func:`~torch_hailo.compile` on that module. That is the PyTorch analogue of
cutting a TensorRT engine; see :doc:`tutorials/07_partial_model`. Prefer
``end_node_names`` only when the exported ONNX still contains a tail you cannot
strip in Python (:ref:`compile-onnx`).

.. _compile-onnx:

Compiling from ONNX
~~~~~~~~~~~~~~~~~~~

:func:`~torch_hailo.compile_onnx` skips PT2E and sends an existing ONNX file to
the DFC. Use it when the floating-point export already comes from another tool,
or when you must cut the graph with ``end_node_names`` and attach postprocess
ALLS through ``model_script_builder``. There is no CPU ``reference_model``.

Calibration is either a single ``float32`` array shaped ``(N, H, W, C)`` (NHWC,
typical for letterboxed RGB) or a mapping of input name to array (rank-4 values
are treated as NCHW). With Hailo
``normalization([0, 0, 0], [255, 255, 255])`` in the script, pass values in
``0..255``.

Example (YOLOv8 detect pattern; Ultralytics is only used to produce ONNX — it is
not a torch-hailo dependency). End-node names must match **your** ONNX graph:

.. code-block:: python

   import json
   from pathlib import Path

   import numpy as np
   from torch_hailo import compile_onnx

   onnx_path = "yolov8n.onnx"
   # Letterboxed RGB uint8/float in 0..255, shape (N, 640, 640, 3).
   calibration = np.random.rand(128, 640, 640, 3).astype(np.float32) * 255
   end_nodes = [
       f"/model.22/cv{branch}.{i}/cv{branch}.{i}.2/Conv"
       for i in range(3)
       for branch in (2, 3)
   ]
   nms_json = Path("nms_config.json")


   def add_nms(runner):
       outputs = [
           layer.inputs[0].rsplit("/", 1)[-1]
           for layer in runner.get_hn_model().get_output_layers()
       ]
       nms_json.write_text(
           json.dumps(
               {
                   "nms_scores_th": 0.25,
                   "nms_iou_th": 0.5,
                   "image_dims": [640, 640],
                   "max_proposals_per_class": 100,
                   "classes": 80,
                   "regression_length": 16,
                   "background_removal": False,
                   "background_removal_index": 0,
                   "bbox_decoders": [
                       {
                           "name": f"bbox_decoder_{stride}",
                           "stride": stride,
                           "reg_layer": outputs[i * 2],
                           "cls_layer": outputs[i * 2 + 1],
                       }
                       for i, stride in enumerate((8, 16, 32))
                   ],
               },
               indent=2,
           )
       )
       lines = [
           "normalization1 = normalization([0, 0, 0], [255, 255, 255])",
           *[
               f"change_output_activation({outputs[i]}, sigmoid)"
               for i in range(1, len(outputs), 2)
           ],
           f'nms_postprocess("{nms_json.resolve()}", meta_arch=yolov8, engine=cpu)',
           "allocator_param(width_splitter_defuse=disabled)",
       ]
       return "\n".join(lines) + "\n"


   hailo_model = compile_onnx(
       onnx_path,
       calibration,
       net_name="yolov8n",
       end_node_names=end_nodes,
       model_script_builder=add_nms,
       optimization_level=2,
   )

Full-graph :func:`~torch_hailo.compile` on YOLOv8 detect typically fails at DFC
parse because of the DFL decode tail; the ONNX + end-node + NMS pattern above is
the supported approach for that family.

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

If the SDK fails, :class:`~torch_hailo.HailoCompilerError` carries the original
exception, optional **Suggested next steps** for common parse failures
(``Flatten`` / shuffle tails, DFC-recommended ``end_node_names``, unsupported
norms), and the end of the hidden SDK output (also at ``verbose=0``). Progress
lines use the standard ``logging`` logger ``"torch_hailo"``; when your
application has set up no logging, they go to stderr. Output is captured at the
file-descriptor level, so it is hidden for native code too, but the capture is
process-wide and also swallows output of other threads while ``compile()`` runs.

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

Multi-context HEFs (for example resnet50) need this batching even more:
``N=1`` stays near 22 FPS, while ``N=8`` reaches about 153 FPS and ``N=32``
about 370 FPS, because HailoRT amortizes context switches across the batch.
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


.. _tested-models:

Tested models
-------------

Torchvision ImageNet classifiers compiled with the default settings (1024
calibration images) and run on a Hailo-8 in a Raspberry Pi 5, scored on 500
Imagenette validation images mapped to ImageNet classes. "Agree" is the share
of images where the device and FP32 give the same top-1 class. FPS is
``forward()`` with NCHW input at 1 and 8 frames per call.

.. list-table::
   :header-rows: 1

   * - Model
     - FP32 top-1
     - Device top-1
     - Agree
     - Cosine
     - FPS (1 / 8)
     - Verdict
   * - resnet18
     - 66.0
     - 69.0
     - 93%
     - 0.993
     - 411 / 1005
     - works
   * - mnasnet1_0
     - 67.8
     - 67.6
     - 91%
     - 0.988
     - 275 / 806
     - works
   * - shufflenet_v2_x1_0
     - 66.0
     - 65.4
     - 91%
     - 0.980
     - 152 / 701
     - works, 2 contexts
   * - resnet50
     - 79.8
     - 79.8
     - 86%
     - 0.905
     - 22 / 153
     - works, 2 contexts
   * - regnet_x_400mf
     - 70.4
     - 65.0
     - 79%
     - 0.913
     - 345 / 948
     - works, some loss
   * - mobilenet_v2
     - 62.8
     - 52.6
     - 72%
     - 0.874
     - 329 / 927
     - large loss
   * - mobilenet_v3_large
     - 70.2
     - 36.2
     - 41%
     - 0.528
     - 107 / 408
     - not usable at the default settings
   * - efficientnet_b0
     - 73.8
     - 0.0
     - 0%
     - -0.002
     - 50 / 51
     - not usable, 3 contexts
   * - squeezenet1_1
     -
     -
     -
     -
     -
     - full graph fails (``Flatten``); see notes for a submodule workaround

- The conversion is not the cause of the losses. For the three models with the
  largest loss, the DFC's floating-point emulation of the compiled graph matches
  PyTorch exactly (cosine 1.000). The loss comes from the DFC's quantization,
  which on a machine without a GPU runs at optimization level 0.
- ``compile(..., optimization_level=1)`` works on a
  CPU and helps a lot for some models: mobilenet_v2 goes from cosine 0.86 to
  0.99 in the host emulator (compile time from 1 to 6 minutes),
  mobilenet_v3_large from 0.56 to 0.77. efficientnet_b0 only reaches 0.36.
  Level 2 gave no further gain on mobilenet_v2 and took 9 minutes. On
  mobilenet_v2, adding Hailo Model Zoo-style
  ``post_quantization_optimization(bias_correction, policy=enabled)`` on top of
  level 1 did not raise emulator cosine further (still ~0.99).
- ``squeezenet1_1``: full ``compile()`` fails because ONNX emits ``Flatten``
  after global pooling. Compiling only ``model.features`` and running
  ``model.classifier`` on the host succeeds; the hybrid emulator matched FP32
  logits at cosine ≈ 1.0 on an Imagenette subset (same idea as
  :doc:`tutorials/07_partial_model`).
- A model with more than one context is limited by context switches when run
  one frame at a time (about 22 FPS for resnet50). Passing several frames in
  one ``forward()`` call sets HailoRT's configure ``batch_size`` to that frame
  count, so the switches are amortized: about 153 FPS at 8 frames and 370 FPS
  at 32 frames for resnet50 (close to ``hailortcli benchmark --batch-size``).
  Changing the frame count inside an open ``session()`` reconfigures the
  device for the new size.
- Pass ``--model-script`` to ``scripts/benchmark_torchvision.py build`` to try
  a model script on any of these models.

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
