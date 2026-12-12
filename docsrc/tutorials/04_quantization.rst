04. Quantization options
========================

**Goal.** Use the knobs that change the **HEF**, and understand which APIs only
change the **CPU PT2E reference**.

**You need.** The DFC host environment. Examples use the same Tiny network as
:doc:`01_quickstart`; the measured MobileNet numbers are from the tested-models
sweep.

Two quantizers in one pipeline
------------------------------

.. code-block:: text

   PyTorch FP32
        |
        +--> PT2E (HailoQuantizer) --> reference_model   [CPU accuracy reference]
        |
        +--> folded FP32 + calibration tensors
                    |
                    v
              Hailo DFC optimize/compile --> HEF / HAR   [what the chip runs]

The DFC **re-quantizes**. Editing only the PT2E config rarely changes device
accuracy. Editing ``optimization_level`` or ``model_script`` does.

Exercise A — Raise DFC optimization level
-----------------------------------------

On a machine **without a GPU**, the DFC defaults to optimization level 0.
Level 1 still runs on CPU, takes longer, and often recovers accuracy.

.. code-block:: python

   from torch_hailo import compile

   # Default: leave optimization_level unset (DFC picks level 0 without a GPU).
   baseline = compile(model, example_inputs, calibration, net_name="tiny_l0")

   # Explicit level 1 — several times slower compile on CPU hosts.
   stronger = compile(
       model,
       example_inputs,
       calibration,
       net_name="tiny_l1",
       optimization_level=1,
   )

   print(baseline.compare_to_reference(*example_inputs))
   print(stronger.compare_to_reference(*example_inputs))

What we measured on real classifiers (host emulator vs FP32 logits, Hailo-8
toolchain):

.. list-table::
   :header-rows: 1

   * - Model
     - Default (level 0) cosine
     - ``optimization_level=1`` cosine
     - Compile time (approx.)
   * - mobilenet_v2
     - ~0.86
     - ~0.99
     - 1 min → 6 min
   * - mobilenet_v3_large
     - ~0.56
     - ~0.77
     - still not production-ready
   * - efficientnet_b0
     - ~0.00
     - ~0.36
     - still not usable

Level 2 did not help MobileNetV2 further and took about 9 minutes. Adding
Hailo Model Zoo-style ``bias_correction`` on top of level 1 also left cosine
near 0.99 (no further gain). Valid values are ``0``–``4``. Do not also put
``model_optimization_flavor`` in ``model_script``; ``compile()`` raises if both
are set.

Exercise B — Pass a raw model script
------------------------------------

Any other ALLS / model-script command goes through ``model_script``:

.. code-block:: python

   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       model_script="performance_param(compiler_optimization_level=max)\n",
   )

Use this for normalization layers, NMS, or compiler performance flags. Prefer
``optimization_level=`` for the common “try harder at quantization” case so the
package can keep scripts consistent with ``calibset_size``.

Exercise C — PT2E quantizer (reference only)
--------------------------------------------

Override the default int8 config or quantize selectively. These settings feed
``prepare_pt2e`` / ``convert_pt2e`` and therefore ``reference_model``. The HEF
still comes from DFC calibration unless you change exercises A/B.

.. code-block:: python

   from torch_hailo import (
       HailoQuantizer,
       compile,
       get_hailo_quantization_config,
   )

   quantizer = HailoQuantizer(hw_arch="hailo8").set_global(
       get_hailo_quantization_config(is_per_channel=True)
   )
   # Example: leave a module in floating point for the reference graph.
   # quantizer.set_module_name("layer4", None)

   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       quantizer=quantizer,
   )

``set_module_name``, ``set_module_type``, and ``set_object_type`` follow the
torchao Quantizer patterns. Use them to study which layers hurt the **PT2E**
reference. Closing a gap on the device still means better DFC settings or a
different architecture.

Exercise D — Calibration set size
---------------------------------

Without a GPU the DFC reads only **64** calibration entries unless told
otherwise. When you pass more samples, ``compile()`` adds
``model_optimization_config(calibration, calibset_size=N)`` automatically
(unless your ``model_script`` already configures calibration).

.. code-block:: python

   # Prefer a real dataset iterator with ~1024 images for classifiers.
   calibration = (next_batch() for _ in range(1024))
   hailo_model = compile(model, example_inputs, calibration)
   print(hailo_model.diagnostics["calibration_samples"])

If ``diagnostics`` warns that fewer than 1024 samples were recorded, expect the
DFC to run a lighter optimization path.

Exercise E — Mixed precision (16-bit layers)
--------------------------------------------

Hailo-8 does **not** run float32 math on the NPU. Default HEF precision is
**a8_w8** (8-bit activations and weights). Host
``FormatType.FLOAT32`` on vstreams only means HailoRT quantizes/dequantizes at
the I/O boundary; torch-hailo already opens those streams as float32.

To raise **internal** precision on selected layers, pass DFC
``quantization_param`` through ``model_script``. Supported modes include
``a8_w8`` (default), ``a8_w4`` (smaller weights), and ``a16_w16`` (better
accuracy, lower throughput). Apply ``a16_w16`` only to layers the DFC lists as
supported (convolutions, many pools, output layers, … — see the Hailo Model
Script docs). Prefer a few noisy layers, not the whole net.

.. code-block:: python

   # Layer names are HN names after translate. For a first try, use a wildcard
   # on supported ops, or inspect the HAR / parse-hef after a level-0 compile.
   hailo_model = compile(
       model,
       example_inputs,
       calibration,
       optimization_level=1,
       model_script=(
           "quantization_param({*conv*}, precision_mode=a16_w16)\n"
           # Or a single layer: quantization_param(conv1, precision_mode=a16_w16)
       ),
   )

Expect compile to fail if a matched layer does not support that mode. Use the
layer-analysis / SNR tools from the Hailo SDK when choosing candidates. This
path changes the **HEF**; it is unrelated to PT2E ``set_module_name``.

Which exercise should I run first?
----------------------------------

.. list-table::
   :header-rows: 1

   * - Symptom
     - Try first
     - Then
   * - Device / emulator far below FP32, but PT2E is fine
     - ``optimization_level=1``
     - More calibration data, then exercise E on noisy layers
   * - PT2E already far below FP32
     - Better calibration / selective PT2E
     - Architecture change
   * - Not sure yet
     - Score emulator vs FP32 (:doc:`03_accuracy`)
     - Then exercise A or C from the table above

Next
----

- :doc:`05_device_batching` — once accuracy is acceptable, get throughput up.
- :doc:`07_partial_model` — compile only a PyTorch submodule (backbone).
- :ref:`tested-models` — which torchvision models were usable on Hailo-8.
