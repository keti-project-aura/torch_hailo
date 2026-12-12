07. Partial models (submodules)
===============================

**Goal.** Compile only a slice of a larger PyTorch network — the same idea as
building a TensorRT engine from a PointPillars backbone while leaving voxel
encode / detect head on the host (or another accelerator).

**You need.** The DFC host from :doc:`../getting_started`. No ONNX tooling is
required for this path.

Two ways to cut a graph
-----------------------

.. list-table::
   :header-rows: 1

   * - Approach
     - When to use
   * - **Submodule** + :func:`~torch_hailo.compile`
     - You control the Python graph. Wrap or extract ``backbone`` (or any
       ``nn.Module``) so ``forward`` already starts and ends where Hailo should.
   * - ONNX + ``end_node_names``
     - The export still contains an unsupported tail (decode, NMS, DFL). See
       :doc:`06_onnx_detection`.

Prefer the submodule path when you can. DFC cuts are for graphs you cannot (or
should not) rewrite before export.

.. code-block:: text

   Full PyTorch model
        |
        +-- preprocess / encode     --> CPU (or other)
        +-- backbone                --> compile() --> HEF on Hailo
        +-- head / decode           --> CPU (or other)

Step 1 — Define a full model with a clear backbone
--------------------------------------------------

Keep the Hailo piece as a real ``nn.Module`` attribute. A tiny stand-in:

.. code-block:: python

   import torch
   from torch import nn
   from torch_hailo import compile


   class Backbone(nn.Module):
       def __init__(self):
           super().__init__()
           self.stem = nn.Sequential(
               nn.Conv2d(3, 16, 3, stride=2, padding=1),
               nn.ReLU(inplace=True),
               nn.Conv2d(16, 32, 3, stride=2, padding=1),
               nn.ReLU(inplace=True),
           )

       def forward(self, x):
           return self.stem(x)


   class Detector(nn.Module):
       def __init__(self):
           super().__init__()
           self.backbone = Backbone()
           self.head = nn.Conv2d(32, 10, 1)

       def forward(self, x):
           features = self.backbone(x)
           return self.head(features)


   full = Detector().eval()

In a real PointPillars-style stack, ``backbone`` would take the dense
pseudo-image (or BEV feature map) your host encoder already produced.

Step 2 — Compile only the submodule
-----------------------------------

Example inputs and calibration must match the **submodule** I/O, not the full
detector:

.. code-block:: python

   torch.manual_seed(0)
   # Shape entering the backbone (host already did voxel / pillar encode).
   example_inputs = (torch.randn(1, 3, 64, 64),)
   calibration = (torch.randn(1, 3, 64, 64) for _ in range(64))

   hailo_backbone = compile(
       full.backbone,  # not `full`
       example_inputs,
       calibration,
       net_name="detector_backbone",
       optimization_level=1,
   )
   hailo_backbone.save("detector_backbone_hailo")

Constraints from the rest of the series still apply: static shapes, compile-time
batch 1, NCHW tensors into ``compile()``, prefer ~1024 real calibration samples
for production nets.

Step 3 — Run the hybrid pipeline
--------------------------------

On the host (or device with HailoRT), call the HEF where the backbone used to
sit:

.. code-block:: python

   from torch_hailo import HailoModel

   model = HailoModel.load("detector_backbone_hailo")
   head = full.head.eval()  # stays on CPU (or another engine)

   x = torch.randn(1, 3, 64, 64)  # same layout the backbone expects
   with model.session():
       features = model(x)
   logits = head(features)

``features`` is float32 on the host (HailoRT I/O format). The HEF itself remains
integer. Multi-frame batches follow :doc:`05_device_batching`.

Optional — tighten accuracy on the slice
----------------------------------------

If the emulator / device diverges from FP32 on the backbone alone, use the same
knobs as for full models:

- ``optimization_level=1`` (or higher) on ``compile()``
- More calibration tensors that match **backbone** inputs
- Selective ``a16_w16`` on noisy convolutions (:doc:`04_quantization` exercise E)

Do **not** pass the full detector into ``compile()`` and hope ``end_node_names``
will invent a clean cut unless you are on the ONNX path and know the node names.

Worked example — SqueezeNet features
------------------------------------

Full ``torchvision.models.squeezenet1_1`` fails DFC parse
(``UnsupportedShuffleLayerError`` on the ``Flatten`` after pooling). Compiling
only ``model.features`` and running ``model.classifier`` on the host succeeds.
On an Imagenette subset the hybrid path (Hailo emulator features + CPU head)
matched FP32 logits at cosine ≈ 1.0. The numeric columns in the tested-models
table stay empty for SqueezeNet because that table is full-graph device scores
at default settings; this workaround is the supported path for that network.

When to switch to ONNX cuts
---------------------------

Stay on submodules if you can delete or bypass the unsupported tail in Python.
Switch to :doc:`06_onnx_detection` when:

- A vendor export (Ultralytics, Model Zoo, …) only gives you a full ONNX file.
- Postprocess must run as HailoRT NMS ALLS that need HN names after translate.
- Rewriting the PyTorch module would be more expensive than naming end nodes.

Expected outcome
----------------

- ``compile(full.backbone, …)`` produces a HEF whose I/O match the backbone.
- Host encode → Hailo backbone → host head runs without exporting ONNX by hand.
- Accuracy debugging targets the **slice** (emulator vs FP32 backbone), not the
  whole detector at once.

Next
----

- :doc:`04_quantization` — ``optimization_level`` and mixed precision for the
  slice.
- :doc:`06_onnx_detection` — when you must cut ONNX instead of a submodule.
- :doc:`02_workflow` — host compile vs device ``HailoModel.load``.
