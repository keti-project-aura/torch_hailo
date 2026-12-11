Getting Started
===============

Prerequisites
-------------

- Python 3.10+
- x86_64 Linux for HEF compilation
- A Hailo Dataflow Compiler wheel from the
  `Hailo Developer Zone <https://hailo.ai/developer-zone/>`_.
  ``hailo_sdk_client`` is not on PyPI.
- Compilation and :meth:`~torch_hailo.HailoModel.emulate` work without a Hailo
  device. :meth:`~torch_hailo.HailoModel.forward` needs HailoRT and a visible device.

Hailo-8 and Hailo-10H use different toolchains:

.. list-table::
   :header-rows: 1

   * - Device
     - Compile (host)
     - Run (device)
     - Status
   * - Hailo-8
     - DFC 3.34
     - HailoRT 4.24
     - HEF verified on hardware (``hailortcli``)
   * - Hailo-10H
     - DFC 5.5
     - HailoRT 5.5
     - Compile and ``emulate()`` verified, no hardware test yet

DFC 5.5 cannot build a Hailo-8 HEF. Its allocator fails with
``unexpected/unsupported HW arch 8`` even with ``allow_hailo8()``, and the
HailoRT 5.5 driver and firmware cover Hailo-10 only.

This repository does not redistribute Hailo installers, wheels, or drivers.

Install
-------

Install ``torch-hailo`` into the environment that holds your DFC. Both
toolchains work with PyTorch 2.9.1 and ``torchao==0.17.0``.

**Hailo-10H.** The suite creates ``hailo_venv``:

.. code-block:: bash

   source /path/to/hailo_ai_sw_suite/hailo_venv/bin/activate
   pip install torchao==0.17.0
   pip install -e /path/to/torch_hailo
   python -m unittest tests.test_pt2e_flow

**Hailo-8.** Create a separate environment for DFC 3.34. Clear ``PYTHONPATH``
so other workspaces do not leak into it. DFC 3.34 pins ``numpy``, ``onnx``, and
``protobuf``, so install the rest with constraints:

.. code-block:: bash

   python3.12 -m venv hailo_dfc3_venv && source hailo_dfc3_venv/bin/activate
   unset PYTHONPATH
   pip install ./hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl
   pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
   printf 'numpy==1.26.4\nonnx==1.16.0\nprotobuf==3.20.3\nml-dtypes<0.5\n' > constraints.txt
   pip install -c constraints.txt torchao==0.17.0 onnxscript
   pip install -e /path/to/torch_hailo --no-deps
   pip check && python -m unittest tests.test_pt2e_flow

Quick start
-----------

Batch size must be 1 with a static shape. Run calibration under
``torch.no_grad()``, not ``torch.inference_mode()``.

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
   calibration = (torch.randn(1, 3, 32, 32) for _ in range(64))

   hailo_model = compile(model, example_inputs, calibration)  # hw_arch="hailo8" by default
   report = hailo_model.compare_to_reference(*example_inputs)
   print(report.max_abs_error, report.mean_abs_error)

   hailo_model.save("tiny_hailo")
   loaded = HailoModel.load("tiny_hailo")

On a device, keep the runtime session open for repeated calls:

.. code-block:: python

   with hailo_model.session():
       out = hailo_model(*example_inputs)

Build this documentation
------------------------

.. code-block:: bash

   pip install -r docsrc/requirements.txt
   sphinx-build -b html docsrc docsrc/_build/html
