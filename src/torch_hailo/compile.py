"""One-call export, static int8 PTQ, and Hailo lowering."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import onnx
import torch
from torch import nn
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from torch_hailo._logs import DEFAULT_VERBOSITY, check_verbosity, progress
from torch_hailo.lower import (
    HailoCompiler,
    HailoCompileRequest,
    HailoDFCCompiler,
    HailoModel,
    ModelScriptBuilder,
    _names_from_hef,
    _normalize_compile_result,
    _sample_count,
    _with_optimization_level,
    lower_to_hailo,
)
from torch_hailo.qconfig import get_hailo_quantization_config
from torch_hailo.quantizer import HailoQuantizer


def compile(
    model: nn.Module,
    example_inputs: torch.Tensor | Sequence[torch.Tensor],
    calibration_inputs: Iterable[Any],
    *,
    hw_arch: str = "hailo8",
    quantizer: HailoQuantizer | None = None,
    output_path: str | os.PathLike | None = None,
    model_script: str | None = None,
    model_script_builder: ModelScriptBuilder | None = None,
    end_node_names: Sequence[str] | None = None,
    net_name: str = "model",
    allow_unsupported_ops: bool = False,
    compiler: HailoCompiler | None = None,
    verbose: int = DEFAULT_VERBOSITY,
    log_dir: str | os.PathLike | None = None,
    optimization_level: int | None = None,
) -> HailoModel:
    """Export, calibrate, convert, and lower a model to a Hailo HEF.

    ``calibration_inputs`` yields either a tensor, a tuple of tensors matching
    ``example_inputs``, or a mapping keyed by input name. Calibration runs under
    ``torch.no_grad()``.

    ``optimization_level`` (0 to 4) sets how much effort the DFC puts into
    quantization. Left unset, the DFC uses level 0 on a machine without a GPU.
    Level 1 also runs on a CPU, takes about five times longer for MobileNetV2,
    and raised its cosine similarity to the FP32 output from 0.86 to 0.99. See
    the tested models table in the user guide.

    ``end_node_names`` cuts the ONNX graph at DFC translate time.
    ``model_script_builder`` runs after translate with the DFC runner and can
    return extra ALLS text (for postprocess that needs HN layer names).

    ``verbose`` controls what is printed while compiling:

    * ``0``: no progress lines and no SDK output; warnings and errors only.
    * ``1`` (default): one ``torch_hailo`` line per step; SDK output hidden.
    * ``2``: the progress lines plus everything the Hailo SDK prints.

    This covers the Hailo SDK and the ``torch_hailo`` progress lines, not
    PyTorch or torchao warnings. If the SDK fails,
    :class:`~torch_hailo.HailoCompilerError` includes suggested next steps for
    common parse failures when recognized, plus the end of the hidden SDK
    output. Progress lines use the standard ``logging`` logger ``"torch_hailo"``.
    No log files are written unless ``log_dir`` names a folder to keep the SDK's
    log files in.
    """

    check_verbosity(verbose)
    inputs = _as_tuple(example_inputs)
    progress(verbose, "Exporting the model")
    exported = torch.export.export(model.eval(), inputs).module()
    active = quantizer
    if active is None:
        active = HailoQuantizer(hw_arch=hw_arch).set_global(get_hailo_quantization_config())
    elif active.global_config is None and not (
        active.module_name_config or active.module_type_config or active.operator_type_config
    ):
        active.set_global(get_hailo_quantization_config())
    prepared = prepare_pt2e(exported, active)
    progress(verbose, "Calibrating")
    sample_count = 0
    with torch.no_grad():
        for batch in calibration_inputs:
            prepared(*_batch_as_args(batch, inputs))
            sample_count += 1
    quantized = convert_pt2e(prepared)
    hailo_model = lower_to_hailo(
        quantized,
        inputs,
        active,
        hw_arch=hw_arch or active.hw_arch,
        output_path=output_path,
        model_script=model_script,
        model_script_builder=model_script_builder,
        end_node_names=end_node_names,
        net_name=net_name,
        allow_unsupported_ops=allow_unsupported_ops,
        compiler=compiler,
        verbose=verbose,
        log_dir=log_dir,
        optimization_level=optimization_level,
    )
    hailo_model.reference_model = quantized
    hailo_model.diagnostics = _diagnostics(sample_count, active)
    return hailo_model


def compile_onnx(
    onnx_path: str | os.PathLike,
    calibration: np.ndarray | Mapping[str, np.ndarray],
    *,
    hw_arch: str = "hailo8",
    net_name: str = "model",
    end_node_names: Sequence[str] | None = None,
    model_script: str | None = None,
    model_script_builder: ModelScriptBuilder | None = None,
    optimization_level: int | None = None,
    input_names: Sequence[str] | None = None,
    input_shapes: Mapping[str, Sequence[int]] | None = None,
    output_path: str | os.PathLike | None = None,
    compiler: HailoCompiler | None = None,
    verbose: int = DEFAULT_VERBOSITY,
    log_dir: str | os.PathLike | None = None,
) -> HailoModel:
    """Compile an ONNX file to a Hailo HEF without the PT2E path.

    Use this when the graph needs DFC ``end_node_names`` or post-translate ALLS
    (for example detection heads that HailoRT NMS finishes on the host). There
    is no CPU ``reference_model``.

    ``calibration`` is either:

    * a single ``float32`` array shaped ``(N, H, W, C)`` in **NHWC** / BHWC
      layout (typical for image models already letterboxed for Hailo), or
    * a mapping of input name → ``float32`` array. Rank-4 values are treated as
      **NCHW** and transposed to NHWC for the DFC unless the array looks NHWC
      already via the single-array form above.

    When the model script includes ``normalization(..., [255, 255, 255])``,
    pass calibration in the ``0..255`` range.
    """

    check_verbosity(verbose)
    path = os.fspath(onnx_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ONNX file not found: {path}")

    progress(verbose, "Preparing ONNX compile for %s", net_name)
    model_script = _with_optimization_level(model_script, optimization_level)
    resolved_names, resolved_shapes, calib_map, already_nhwc = _onnx_calibration_and_meta(
        path, calibration, input_names=input_names, input_shapes=input_shapes
    )
    request = HailoCompileRequest(
        onnx_path=path,
        calibration=calib_map,
        hw_arch=hw_arch,
        net_name=net_name,
        input_names=list(resolved_names),
        output_names=["output"],  # replaced from HEF after compile when possible
        input_shapes={name: list(shape) for name, shape in resolved_shapes.items()},
        model_script=model_script,
        end_node_names=list(end_node_names) if end_node_names is not None else None,
        model_script_builder=model_script_builder,
        verbose=verbose,
        log_dir=os.fspath(log_dir) if log_dir is not None else None,
        calibration_nhwc=already_nhwc,
    )
    backend = compiler if compiler is not None else HailoDFCCompiler()
    progress(verbose, "Lowering ONNX through the Hailo compiler")
    result = _normalize_compile_result(backend.compile(request))

    hef_inputs, hef_outputs = _names_from_hef(result.hef)
    # Prefer HEF names when the runtime stack can read them; keep ONNX input
    # names if HEF introspection is unavailable (placeholder defaults).
    if hef_inputs != ["input"] or hef_outputs != ["output"]:
        input_names_out = hef_inputs
        output_names_out = hef_outputs
    else:
        input_names_out = list(resolved_names)
        output_names_out = ["output"]

    diagnostics = {
        "calibration_samples": _sample_count(calib_map),
        "notes": [
            "Compiled from ONNX via compile_onnx; no PT2E reference_model is attached.",
        ],
        "end_node_names": list(end_node_names) if end_node_names else None,
    }
    hailo_model = HailoModel(
        result.hef,
        hw_arch=hw_arch,
        input_names=input_names_out,
        output_names=output_names_out,
        har=result.har,
        reference_model=None,
        diagnostics=diagnostics,
        output_shapes=None,
    )
    if output_path is not None:
        hailo_model.save(output_path)
    return hailo_model


def _onnx_calibration_and_meta(
    onnx_path: str,
    calibration: np.ndarray | Mapping[str, np.ndarray],
    *,
    input_names: Sequence[str] | None,
    input_shapes: Mapping[str, Sequence[int]] | None,
) -> tuple[list[str], dict[str, list[int]], dict[str, np.ndarray], bool]:
    graph_inputs = _onnx_graph_inputs(onnx_path)
    if input_names is not None:
        names = [str(name) for name in input_names]
    else:
        names = [name for name, _ in graph_inputs]
    if not names:
        raise ValueError(f"No graph inputs found in ONNX file {onnx_path}")

    shapes: dict[str, list[int]] = {}
    if input_shapes is not None:
        shapes = {str(k): [int(d) for d in v] for k, v in input_shapes.items()}
    else:
        inferred = {name: shape for name, shape in graph_inputs}
        for name in names:
            if name in inferred and inferred[name] is not None:
                shapes[name] = list(inferred[name])

    already_nhwc = False
    if isinstance(calibration, np.ndarray):
        if calibration.ndim != 4:
            raise ValueError(
                "A single calibration array must be rank-4 NHWC with shape (N, H, W, C)."
            )
        array = np.ascontiguousarray(calibration.astype(np.float32, copy=False))
        if len(names) != 1:
            raise ValueError(
                "A single calibration array requires exactly one ONNX input; "
                f"found {len(names)}: {names}."
            )
        calib_map = {names[0]: array}
        already_nhwc = True
        if names[0] not in shapes:
            # DFC net_input_shapes often wants NCHW for ONNX; store NCHW hint.
            n, h, w, c = (int(d) for d in array.shape)
            shapes[names[0]] = [1, c, h, w]
    elif isinstance(calibration, Mapping):
        if set(calibration) != set(names) and len(calibration) == 1 and len(names) == 1:
            calib_map = {names[0]: np.ascontiguousarray(
                next(iter(calibration.values())).astype(np.float32, copy=False)
            )}
        else:
            missing = [name for name in names if name not in calibration]
            if missing:
                raise ValueError(f"Calibration mapping missing inputs: {missing}")
            calib_map = {
                name: np.ascontiguousarray(calibration[name].astype(np.float32, copy=False))
                for name in names
            }
        for name, array in calib_map.items():
            if name not in shapes and array.ndim == 4:
                shapes[name] = [1, int(array.shape[1]), int(array.shape[2]), int(array.shape[3])]
    else:
        raise TypeError(
            "calibration must be a numpy ndarray (N,H,W,C) or a mapping of input name to array."
        )

    if _sample_count(calib_map) < 1:
        raise ValueError("calibration must contain at least one sample.")
    return names, shapes, calib_map, already_nhwc


def _onnx_graph_inputs(onnx_path: str) -> list[tuple[str, list[int] | None]]:
    model = onnx.load(onnx_path)
    initializer = {tensor.name for tensor in model.graph.initializer}
    results: list[tuple[str, list[int] | None]] = []
    for value in model.graph.input:
        if value.name in initializer:
            continue
        shape: list[int] | None = None
        try:
            dims = value.type.tensor_type.shape.dim
            shape = []
            for dim in dims:
                if dim.HasField("dim_value"):
                    shape.append(int(dim.dim_value))
                else:
                    shape.append(1)
        except Exception:
            shape = None
        results.append((value.name, shape))
    return results


def _diagnostics(sample_count: int, quantizer: HailoQuantizer) -> dict[str, Any]:
    recorded = quantizer.calibration_store.num_samples()
    notes: list[str] = []
    if recorded < 1024:
        notes.append(
            f"Calibration recorded {recorded} samples (forward batches: {sample_count}). "
            "The Hailo DFC may reduce the optimization level below the recommended set size of 1024."
        )
    return {
        "calibration_samples": recorded,
        "calibration_batches": sample_count,
        "notes": notes,
    }


def _as_tuple(example_inputs: torch.Tensor | Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,)
    return tuple(example_inputs)


def _batch_as_args(
    batch: Any,
    example: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    if isinstance(batch, torch.Tensor):
        return (batch,)
    if isinstance(batch, Mapping):
        if len(batch) != len(example):
            raise ValueError(
                f"Calibration mapping has {len(batch)} entries, expected {len(example)}."
            )
        return tuple(batch[key] for key in batch)
    if isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        return tuple(batch)
    raise TypeError(
        "Each calibration item must be a tensor, a sequence of tensors, or a mapping."
    )

