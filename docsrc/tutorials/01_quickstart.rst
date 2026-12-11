01. Quickstart
==============

**Goal.** In one sitting, compile a small CNN to a Hailo HEF on the host, check
it against the PT2E reference, and save the artifact. No Hailo device is
required for this tutorial.

**You need.** The DFC 3.34 environment from :doc:`../getting_started`.

What ``compile()`` does
-----------------------

One call runs the full product path:

1. ``torch.export`` with your example input (static shape, batch size 1).
2. PT2E prepare → calibrate → convert (static int8). The converted graph is kept
   as ``hailo_model.reference_model`` for CPU checks.
3. Lowering through the Hailo Dataflow Compiler: the batch-norm-folded FP32 graph
   plus the captured calibration tensors become a HEF (and a HAR for emulation).

The DFC does **not** import the PT2E Q/DQ scales. It re-quantizes from the
calibration data you passed in. That split matters later in
:doc:`03_accuracy` and :doc:`04_quantization`.

Constraints to remember
-----------------------

- Example and calibration tensors must use the **same static shape**.
- The leading axis of those tensors must be **1** at compile time. At run time
  you may pass ``N`` frames; see :doc:`05_device_batching`.
- Calibrate under ``torch.no_grad()``. ``torch.inference_mode()`` breaks
  observers.
- Rank-4 images are **NCHW** in PyTorch. The package converts calibration to
  NHWC for the DFC.

Step 1 — Define a tiny model
----------------------------

.. code-block:: python

   import torch
   from torch import nn
   from torch_hailo import HailoModel, compile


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

Keep the model in ``eval()`` mode. Residual CNNs work the same way; ops such as
``layer_norm`` and ``embedding`` are rejected before compile unless you pass
``allow_unsupported_ops=True`` (not recommended for a first run).

Step 2 — Prepare calibration data
---------------------------------

Pass an iterable of tensors (or tuples / name mappings) with the same shape as
``example_inputs``. Sixty-four random tensors are enough to exercise the path;
for real models prefer on the order of **1024** representative images so the DFC
does not drop its optimization effort.

.. code-block:: python

   calibration = (torch.randn(1, 3, 32, 32) for _ in range(64))

``compile()`` consumes the iterable under ``torch.no_grad()``. If you already
ran ``prepare_pt2e`` yourself, samples recorded on the quantizer are reused.

Step 3 — Compile
----------------

.. code-block:: python

   hailo_model = compile(model, example_inputs, calibration)

With the default ``verbose=1`` you should see a few ``[torch_hailo]`` lines
(export, calibrate, translate, optimize, compile) and almost none of the Hailo
SDK's own console output. Set ``verbose=2`` if you need the full SDK log, or
``log_dir="sdk_logs"`` to keep the SDK log files. See :ref:`output-and-logs`.

On success:

- ``hailo_model.hef`` holds the HEF bytes.
- ``hailo_model.har`` holds the HAR used by ``emulate()``.
- ``hailo_model.reference_model`` is the PT2E graph on CPU.
- ``hailo_model.diagnostics["calibration_samples"]`` reports how many samples
  were recorded.

Step 4 — Check on the host
--------------------------

Compare the emulator (DFC quantized graph) to the PT2E reference:

.. code-block:: python

   report = hailo_model.compare_to_reference(*example_inputs)
   print(report.max_abs_error, report.mean_abs_error)

   with torch.no_grad():
       emulated = hailo_model.emulate(*example_inputs)
       reference = hailo_model.reference_model(*example_inputs)
   print(emulated.shape, reference.shape)

For this tiny network the absolute errors are usually small (well below ``1.0``
on random inputs). Larger classifiers need dataset metrics; that is
:doc:`03_accuracy`.

Step 5 — Save and load
----------------------

.. code-block:: python

   hailo_model.save("tiny_hailo")
   loaded = HailoModel.load("tiny_hailo")

The directory contains ``model.hef``, ``model.har`` (when present), and
``model.json`` (architecture, names, output shapes). The CPU
``reference_model`` is **not** written; only the in-memory object from
``compile()`` still has it. After ``load()``, use ``emulate()`` and
``forward()``, not ``compare_to_reference()``, unless you keep the reference
yourself.

Optional — run on a device
--------------------------

If HailoRT sees a Hailo-8:

.. code-block:: python

   with loaded.session():
       out = loaded(*example_inputs)
       frames = torch.randn(8, 3, 32, 32)
       outs = loaded(frames)  # shape (8, 8, 32, 32) for this Tiny net
   print(out.shape, outs.shape)

Prefer ``session()`` so the device stays configured across calls. Frame
batching and layout tips are in :doc:`05_device_batching`.

Expected outcome
----------------

- ``compile()`` finishes without writing ``hailo_sdk.*.log`` into your working
  directory (unless you passed ``log_dir``).
- ``emulate()`` and ``reference_model`` return tensors with the same shape.
- ``tiny_hailo/`` contains ``model.hef``, ``model.har``, and ``model.json``.

Next
----

- :doc:`02_workflow` — how host compile and device run fit together.
- :doc:`../user_guide` — full option list once the happy path works.
