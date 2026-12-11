Getting Started
===============

Install the toolchain, then follow the :doc:`tutorials/index`.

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
     - Verified on hardware (ResNet18 and other torchvision classifiers)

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

On the Hailo device, install HailoRT 4.24, PyTorch (CPU is enough), and
``torch-hailo`` the same way (without the DFC wheel). You only need the DFC on
the compile host.

Next steps
----------

1. :doc:`tutorials/01_quickstart` — compile a tiny model and check it on the host.
2. :doc:`tutorials/02_workflow` — host compile versus device run.
3. :doc:`user_guide` — options, limits, and the tested-models table.

Build this documentation
------------------------

.. code-block:: bash

   pip install -r docsrc/requirements.txt
   sphinx-build -W -b html docsrc docsrc/_build/html
