02. Development workflow
========================

**Goal.** Use a clear host/device split: compile and check on an x86_64 machine
with the DFC, then copy a small artifact directory to the Hailo device for
``forward()``.

**You need.** A working quickstart (:doc:`01_quickstart`) and, for the device
half, HailoRT 4.24 on the board.

Why two machines
----------------

.. list-table::
   :header-rows: 1

   * - Role
     - Machine
     - Software
   * - Compile + emulate
     - x86_64 Linux
     - DFC 3.34, torch, torchao, torch-hailo
   * - Run HEF
     - Raspberry Pi 5 + Hailo-8 (typical)
     - HailoRT 4.24, torch, torch-hailo

The DFC wheel is x86_64-only. The device never needs the DFC if you only load a
saved HEF/HAR pair.

Checklist
---------

1. Fix the **static shape** and batch size 1 for ``torch.export``.
2. Gather **calibration** images (same shape; prefer ~1024 for real models).
3. On the host, ``compile(...)`` and call ``emulate()`` /
   ``compare_to_reference()``.
4. ``save("my_model")`` and copy that directory to the device.
5. On the device, ``HailoModel.load`` → ``session()`` → ``forward()``.
6. Optionally score with ``scripts/benchmark_torchvision.py``.

Step 1 — Host compile
---------------------

Same pattern as the quickstart, with a named output directory:

.. code-block:: python

   from torch_hailo import compile

   hailo_model = compile(model, example_inputs, calibration, net_name="tiny")
   hailo_model.save("artifacts/tiny")

Inspect ``artifacts/tiny/``:

- ``model.hef`` — runs on the NPU.
- ``model.har`` — host emulator (optional on the device, useful for debug).
- ``model.json`` — ``hw_arch``, input/output names, recorded output shapes.

Step 2 — Sanity-check before you copy
-------------------------------------

.. code-block:: python

   report = hailo_model.compare_to_reference(*example_inputs)
   assert report.mean_abs_error < 1.0  # tight enough for Tiny; real nets differ
   print(hailo_model.diagnostics)

If the host emulator already disagrees badly with the PT2E reference, fixing
the device run will not help. Raise DFC effort first (:doc:`04_quantization`)
or improve calibration.

Step 3 — Copy to the device
---------------------------

.. code-block:: bash

   rsync -a artifacts/tiny/ device:~/models/tiny/

Only those three files are required for ``forward()``. You do **not** need the
original ``.pt`` weights on the device.

Step 4 — Device run
-------------------

On the board (HailoRT installed, ``torch-hailo`` on ``PYTHONPATH`` or installed):

.. code-block:: python

   import torch
   from torch_hailo import HailoModel

   model = HailoModel.load("models/tiny")
   x = torch.randn(1, 3, 32, 32)
   with model.session():
       y = model(x)
   print(y.shape)

``load()`` does not restore ``reference_model``. Accuracy against PT2E on the
device means either keeping host-side numpy dumps or re-running the reference on
the host from saved eval tensors (as the torchvision benchmark script does).

Step 5 — Optional: torchvision benchmark stages
-----------------------------------------------

For ImageNet-style classifiers the repo ships a two-stage script:

.. code-block:: bash

   # Host (needs DFC + torchvision + a dataset such as Imagenette)
   python scripts/benchmark_torchvision.py build \
       --model resnet18 --data DATA --out /tmp/bench

   rsync -a /tmp/bench/ device:~/bench/

   # Device
   python scripts/benchmark_torchvision.py device --out ~/bench --batch 8

``build`` writes ``model/``, ``eval.npz``, and ``host_results.json``.
``device`` appends ``device_results.json`` with top-1, agreement, cosine, and
throughput. Use ``--batch`` so multi-context HEFs get HailoRT's configure
batch size (:doc:`05_device_batching`).

Flow diagram
------------

.. code-block:: text

   PyTorch model
        |
        v
   compile() on host  --->  emulate / compare_to_reference
        |
        v
   save(HEF+HAR+json)
        |
        v
   copy directory -------->  load + session + forward on device

Next
----

- :doc:`03_accuracy` — how to read FP32 / PT2E / emulator / device numbers.
- :doc:`05_device_batching` — make ``forward()`` fast once the artifact is on
  the board.
