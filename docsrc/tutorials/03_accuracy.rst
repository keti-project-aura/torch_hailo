03. Check accuracy
==================

**Goal.** Tell apart four different outputs so you know which stage lost
accuracy.

**You need.** A compiled ``HailoModel`` with a HAR and, for device numbers, a
board with HailoRT. The figures below come from Hailo-8 measurements on
Imagenette (500 images) unless noted.

Four outputs, four jobs
-----------------------

.. list-table::
   :header-rows: 1

   * - Output
     - Where it runs
     - What it represents
   * - FP32 PyTorch
     - Host CPU/GPU
     - Original floating-point model
   * - PT2E ``reference_model``
     - Host CPU
     - torchao static int8 after ``convert_pt2e``
   * - ``emulate()``
     - Host (DFC HAR)
     - Hailo quantized graph, no NPU
   * - ``forward()``
     - Hailo device
     - Same HEF as production inference

Important: the DFC does **not** load PT2E scales. A good PT2E reference and a
bad emulator means the **DFC quantization** (calibration, optimization level)
is the problem, not the ONNX translation. Conversely, if the emulator matches
FP32 but the device does not, look at runtime layout and HEF loading.

Host check with ``compare_to_reference``
----------------------------------------

.. code-block:: python

   report = hailo_model.compare_to_reference(*example_inputs)
   print(report.max_abs_error, report.mean_abs_error)

This compares ``emulate()`` to ``reference_model`` on the tensors you pass.
It is the fastest gate after ``compile()``. It is **not** top-1 accuracy on a
dataset.

Dataset-style metrics
---------------------

For classifiers, also track:

- **top-1** against labels (or against a mapped subset such as Imagenette).
- **agree** — share of images where argmax matches FP32.
- **cosine** — mean cosine similarity of logits versus FP32.

The torchvision benchmark script prints all three for FP32, PT2E, emulator, and
device (:doc:`02_workflow`).

What “good” looked like on Hailo-8
----------------------------------

ResNet18 (default compile, 1024 calibration images):

.. list-table::
   :header-rows: 1

   * - Stage
     - top-1
     - Agree with FP32
     - Cosine
   * - FP32
     - 66.0
     - 100%
     - 1.000
   * - PT2E reference
     - 66.2
     - 95%
     - 0.998
   * - Device ``forward()``
     - 69.0
     - 93%
     - 0.993

Absolute top-1 on Imagenette is not ImageNet top-1; use agreement and cosine to
compare stages. Device versus emulator on a 100-image subset agreed about 97%
with cosine ~0.999, so the emulator is a fair stand-in for the NPU on this
model.

When the numbers are bad
------------------------

Walk the chain:

1. **PT2E already far from FP32** — calibration data or PT2E config; the HEF
   will not fix it. See selective quantizer APIs in :doc:`04_quantization`
   (they mainly affect the reference).
2. **PT2E fine, emulator bad** — DFC quantization. Try
   ``optimization_level=1``, more calibration images, or a different model
   script (:doc:`04_quantization`). MobileNetV2 moved from cosine ~0.86 to
   ~0.99 in the emulator after level 1 on a CPU host.
3. **Emulator fine, device bad** — layout / preprocessing mismatch, or a stale
   HEF. Confirm NCHW inputs and the same normalization as training.
4. **Model not in the “works” set** — see :ref:`tested-models`. EfficientNet-B0
   and MobileNetV3-Large stay poor at the default DFC settings even when the
   floating-point Hailo graph matches PyTorch exactly.

Quick host-only experiment
--------------------------

Prove that translation is not the culprit (same idea we used in bring-up):

.. code-block:: python

   # After compile, emulate() uses SDK_QUANTIZED.
   # If you inspect the HAR with ClientRunner directly, SDK_NATIVE /
   # SDK_FP_OPTIMIZED matching FP32 while SDK_QUANTIZED does not
   # points at quantization, not parsing.

Stay inside torch-hailo for day-to-day work: ``emulate()`` plus a dataset score
is enough. Drop to raw ``ClientRunner`` only when debugging the DFC.

Next
----

- :doc:`04_quantization` — knobs that change DFC effort versus PT2E-only knobs.
- :ref:`tested-models` — full table of models that worked or failed on Hailo-8.
