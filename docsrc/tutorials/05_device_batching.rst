05. Device inference and batching
=================================

**Goal.** Run a saved HEF efficiently on Hailo-8: keep a session open, pass
several frames per call, and avoid unnecessary layout copies.

**You need.** HailoRT 4.24, a visible Hailo-8, and a directory from
``HailoModel.save`` (:doc:`02_workflow`).

Step 1 — Load and open a session
--------------------------------

.. code-block:: python

   import torch
   from torch_hailo import HailoModel

   model = HailoModel.load("models/resnet18")  # directory with model.hef / .json
   x = torch.randn(1, 3, 224, 224)

   with model.session():
       y = model(x)
   print(y.shape)

``session()`` configures the VDevice once and reuses it for every
``forward()`` inside the block. One-shot ``model(x)`` without a session opens
and closes the device every call (fine for a smoke test, slow in a loop).

Step 2 — Pass N frames on the first axis
----------------------------------------

The HEF is compiled for batch 1, but ``forward()`` accepts ``N`` frames:

.. code-block:: python

   frames = torch.randn(8, 3, 224, 224)
   with model.session():
       outs = model(frames)  # leading axis stays 8
   print(outs.shape)

Every input must share the same ``N``. Outputs keep that leading axis and match
single-frame results bit-for-bit for the models we tested. HailoRT's configure
``batch_size`` is set to ``N`` for that call; if you change ``N`` inside the
same session, the package reconfigures the device.

Why this matters for multi-context HEFs
---------------------------------------

Large graphs may split across more than one Hailo context. Context switches
dominate when ``N=1``. Measured ``forward()`` throughput on a Raspberry Pi 5
(NCHW input):

.. list-table::
   :header-rows: 1

   * - Model
     - Contexts
     - FPS at ``N=1``
     - FPS at ``N=8``
     - FPS at ``N=32``
   * - resnet18
     - 1
     - ~411
     - ~1005
     - (use 8–16 in practice)
   * - resnet50
     - 2
     - ~22
     - ~153
     - ~370
   * - shufflenet_v2_x1_0
     - 2
     - ~152
     - ~701
     - ~952

These track ``hailortcli benchmark --batch-size``. Accuracy metrics stayed the
same across ``N``.

Step 3 — Prefer ``channels_last`` when you can
----------------------------------------------

The NPU wants NHWC frames. A plain NCHW tensor is permuted (and copied) on the
host. If the tensor is already ``torch.channels_last``, that copy is skipped:

.. code-block:: python

   x = torch.randn(8, 3, 224, 224).contiguous(memory_format=torch.channels_last)
   # Elementwise ops such as normalize keep the layout.
   with model.session():
       y = model(x)

On ResNet18, ``channels_last`` raised throughput from about 430→520 FPS at
``N=1`` and from about 1,160→2,010 FPS at ``N=16``. The HEF-only CLI benchmark
still sits near 2,500 FPS; the gap is host-side work around HailoRT.

Step 4 — Emulator batching is different
---------------------------------------

``emulate()`` also accepts ``N`` frames, but runs them **one frame at a time**
on the host. Use it for correctness, not for throughput.

Logging while debugging device issues
-------------------------------------

Compilation logging (``verbose``, ``log_dir``) applies on the host. On the
device, focus on HailoRT visibility (``hailortcli fw-control identify``) and on
keeping undervoltage away from the Pi — a throttled board can disconnect the
Hailo chip mid-run.

Mini benchmark sketch
---------------------

.. code-block:: python

   import time
   import torch
   from torch_hailo import HailoModel

   model = HailoModel.load("models/resnet50")
   batch = 8
   x = torch.randn(batch, 3, 224, 224)
   with model.session():
       for _ in range(5):
           model(x)  # warmup
       t0 = time.perf_counter()
       steps = 50
       for _ in range(steps):
           model(x)
       elapsed = time.perf_counter() - t0
   print("images/s", steps * batch / elapsed)

Next
----

- :ref:`tested-models` — which networks were worth deploying.
- :doc:`../user_guide` — persistence, unsupported ops, and the full option list.
- Further tutorials (benchmark script walkthrough, selective PT2E deep dive,
  troubleshooting) can follow this series.
