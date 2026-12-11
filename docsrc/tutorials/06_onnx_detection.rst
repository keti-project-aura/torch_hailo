06. ONNX path for detection
===========================

**Goal.** Compile a detection network (YOLOv8n as the worked example) with
:func:`~torch_hailo.compile_onnx`, cutting the graph before the decode tail and
attaching HailoRT NMS through ``model_script_builder``.

**You need.** The DFC 3.34 host from :doc:`../getting_started`, an ONNX file for
the detector, and calibration images in NHWC ``0..255``. A Hailo-8 board is
optional until you run the HEF. Ultralytics is used only to **export** ONNX in
this tutorial; it is not a torch-hailo dependency.

Why not ``compile()``?
----------------------

:func:`~torch_hailo.compile` exports the full PyTorch graph through PT2E and
sends that ONNX to the DFC. YOLOv8-style detect heads include a DFL decode with
``Reshape`` / ``Transpose`` patterns the DFC rejects
(``UnsupportedShuffleLayerError``).

The working pattern is the same idea Ultralytics and the Hailo Model Zoo use:

1. Export ONNX with the decode still in the graph (or accept those node names).
2. Tell the DFC to **stop** at the last reg/cls convolutions (``end_node_names``).
3. Add HailoRT NMS in the model script **after** translate, when HN layer names
   exist (``model_script_builder``).

torch-hailo stays model-agnostic: there is no ``yolo_*`` API. Detection is just
ONNX + end nodes + a builder.

.. code-block:: text

   ONNX (full export)
        |
        v
   translate + end_node_names   --->  cut before DFL
        |
        v
   model_script_builder(runner) --->  NMS ALLS using HN names
        |
        v
   optimize + compile  --->  HEF / HAR

Step 1 — Export ONNX
--------------------

Any tool that writes a static ONNX with fixed ``640×640`` (or your deploy size)
is fine. With Ultralytics:

.. code-block:: python

   from ultralytics import YOLO

   YOLO("yolov8n.pt").export(format="onnx", imgsz=640, opset=11, simplify=True)

You should get ``yolov8n.onnx``. Confirm the graph input name (often
``images``) and that the Detect head nodes look like
``/model.22/cv2.0/cv2.0.2/Conv`` and ``/model.22/cv3.0/cv3.0.2/Conv``. **Your**
export may use different indices; always match names to the file you will
compile.

Step 2 — Calibration set (NHWC, 0..255)
---------------------------------------

:func:`~torch_hailo.compile_onnx` accepts a single ``float32`` array shaped
``(N, H, W, C)``. With Hailo
``normalization([0, 0, 0], [255, 255, 255])`` in the script, pass **0..255**
letterboxed RGB (same protocol as Ultralytics Hailo export). Prefer on the order
of **128–1024** domain images; fewer than 1024 makes the DFC drop effort on
CPU-only hosts.

.. code-block:: python

   import numpy as np

   # Placeholder: replace with real letterboxed validation images.
   calibration = np.random.rand(128, 640, 640, 3).astype(np.float32) * 255.0

Step 3 — Choose end nodes
-------------------------

For YOLOv8 COCO detect, the usual cut is the last ``1×1`` conv of each
reg (``cv2``) and cls (``cv3``) branch, **scale-outer** order
(stride 8, 16, 32):

.. code-block:: python

   head_index = 22  # last module index in the default YOLOv8n graph
   end_nodes = [
       f"/model.{head_index}/cv{branch}.{i}/cv{branch}.{i}.2/Conv"
       for i in range(3)
       for branch in (2, 3)
   ]

If translate fails with ``MisspellNodeError``, list ONNX node names and fix the
strings. The DFC error text sometimes suggests alternate end nodes when the full
graph fails to parse.

Step 4 — ``model_script_builder`` for NMS
-----------------------------------------

HN output names such as ``conv41`` appear only **after**
``translate_onnx_model``. Pass a builder that:

1. Reads those names from ``runner.get_hn_model().get_output_layers()``.
2. Writes a Hailo ``nms_config.json`` (scores, IoU, strides, reg/cls pairing).
3. Returns ALLS: normalization, ``change_output_activation`` on cls outputs,
   ``nms_postprocess(..., meta_arch=yolov8, engine=cpu)``, and the usual
   allocator flag.

.. code-block:: python

   import json
   from pathlib import Path

   from torch_hailo import compile_onnx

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

Use an **absolute** path inside ``nms_postprocess(...)`` so the DFC finds the
JSON after it changes working directories.

Step 5 — Compile
----------------

.. code-block:: python

   hailo_model = compile_onnx(
       "yolov8n.onnx",
       calibration,
       net_name="yolov8n",
       end_node_names=end_nodes,
       model_script_builder=add_nms,
       optimization_level=0,  # try 2 for production (much slower)
       output_path="yolov8n_hailo",
       verbose=1,
   )

There is no ``reference_model`` on this path. Use the HAR emulator or on-device
metrics instead of ``compare_to_reference``.

``optimization_level``
~~~~~~~~~~~~~~~~~~~~~~

Measured on a CPU host with coco128-style calibration (128 images), Hailo-8:

.. list-table::
   :header-rows: 1

   * - ``optimization_level``
     - Compile time (approx.)
     - HEF size
     - Pi 5 ``hailortcli`` FPS
   * - ``0``
     - ~1 minute
     - ~4.4 MB
     - ~213
   * - ``2`` (+ finetune in ``model_script``)
     - ~7 minutes
     - ~4.4 MB
     - ~213

Throughput is the same; level mainly changes quantization quality and compile
time. For level 2 with finetune, also pass something like:

.. code-block:: python

   model_script = (
       "post_quantization_optimization(finetune, policy=enabled, "
       f"dataset_size={len(calibration)})\n"
   )
   hailo_model = compile_onnx(
       ...,
       model_script=model_script,
       model_script_builder=add_nms,
       optimization_level=2,
   )

Do not put ``model_optimization_flavor`` in both ``model_script`` and
``optimization_level``.

Step 6 — Run on the device
--------------------------

Copy the save directory (or at least ``model.hef``) to the board.

.. code-block:: bash

   # Throughput smoke test
   hailortcli run model.hef -t 5

Or load with torch-hailo (HailoRT required):

.. code-block:: python

   import torch
   from torch_hailo import HailoModel

   model = HailoModel.load("yolov8n_hailo")
   # NHWC uint8/float matching the HEF; layout details depend on your pipeline.
   # Prefer the Ultralytics Hailo runtime or hailortcli until you wire preprocess.
   with model.session():
       pass  # fill with your NHWC batch once preprocess matches the HEF

NMS runs on the **host CPU** inside HailoRT (``engine=cpu``). The HEF output is
the post-NMS tensor (for YOLOv8, typically per-class boxes), not the raw
multi-scale maps.

Expected outcome
-----------------

- ``compile_onnx`` finishes without parse errors when end nodes are correct.
- ``yolov8n_hailo/`` contains ``model.hef``, ``model.har``, and ``model.json``.
- On a Raspberry Pi 5 + Hailo-8, ``hailortcli run`` sits near **210–220 FPS** for
  YOLOv8n at 640 (PCIe ×1). Reference x86 PCIe ×4 numbers are much higher.

Next
----

- :doc:`07_partial_model` — prefer a PyTorch submodule when you can cut in code
  instead of ONNX end nodes.
- :ref:`compile-onnx` in the user guide — short API summary of the same path.
- :doc:`04_quantization` — ``optimization_level`` and mixed precision.
- :doc:`05_device_batching` — sessions and frame batches (less critical for this
  single-context YOLO HEF, still useful for multi-context nets).
