"""Build a Hailo NPU model with the PyTorch 2 Export PTQ flow.

Example::

    import torch
    from torch_hailo import compile

    model = Tiny().eval()
    example_inputs = (torch.randn(1, 3, 32, 32),)
    calibration = (torch.randn(1, 3, 32, 32) for _ in range(64))
    hailo_model = compile(model, example_inputs, calibration)
    report = hailo_model.compare_to_reference(*example_inputs)
    hailo_model.save("tiny_hailo")

``prepare_pt2e`` and ``convert_pt2e`` are re-exported from torchao.
The ``convert_pt2e`` result is the quantized reference model used to check
accuracy on CPU. The Hailo Dataflow Compiler does not import external Q/DQ
scales, so ``lower_to_hailo`` / ``compile`` send the batch-norm-folded FP32
graph and the inputs captured during calibration to the DFC.

For graphs that need DFC end-node cuts or post-translate ALLS (for example
detection + HailoRT NMS), use :func:`~torch_hailo.compile_onnx` with
``end_node_names`` and ``model_script_builder``.
"""

from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from torch_hailo._logs import HailoCompilerError
from torch_hailo._version import __version__
from torch_hailo.compile import compile, compile_onnx
from torch_hailo.lower import AccuracyReport, HailoModel, ModelScriptBuilder, lower_to_hailo
from torch_hailo.qconfig import get_hailo_quantization_config
from torch_hailo.quantizer import HailoQuantizer

__all__ = [
    "AccuracyReport",
    "HailoCompilerError",
    "HailoModel",
    "HailoQuantizer",
    "ModelScriptBuilder",
    "compile",
    "compile_onnx",
    "convert_pt2e",
    "get_hailo_quantization_config",
    "lower_to_hailo",
    "__version__",
    "prepare_pt2e",
]
