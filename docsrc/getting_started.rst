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

The supported target is **Hailo-8** only. Hailo-10H is not supported.

.. list-table::
   :header-rows: 1

   * - Compile (host)
     - Run (device)
     - Status
   * - DFC 3.34
     - HailoRT 4.24
     - Verified on hardware (ResNet18, ``hailortcli``, ``forward()``)

This repository does not redistribute Hailo installers, wheels, or drivers.

Install
-------

Install ``torch-hailo`` into the environment that holds your DFC. It works
with PyTorch 2.9.1 and ``torchao==0.17.0``.

Create a virtual environment for DFC 3.34. Clear ``PYTHONPATH``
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

Compile with a static shape and batch size 1. Run calibration under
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

   hailo_model = compile(model, example_inputs, calibration)
   report = hailo_model.compare_to_reference(*example_inputs)
   print(report.max_abs_error, report.mean_abs_error)

   hailo_model.save("tiny_hailo")
   loaded = HailoModel.load("tiny_hailo")

On a device, keep the runtime session open for repeated calls:

.. code-block:: python

   with hailo_model.session():
       out = hailo_model(*example_inputs)
       frames = torch.randn(16, 3, 32, 32)  # N frames on the first axis
       outs = hailo_model(frames)           # shape (16, ...)

Build this documentation
------------------------

.. code-block:: bash

   pip install -r docsrc/requirements.txt
   sphinx-build -b html docsrc docsrc/_build/html
