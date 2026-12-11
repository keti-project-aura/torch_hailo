"""Break down where ``HailoModel.forward`` spends its time on a real device.

Run on the device (HailoRT, torch, torch_hailo installed) with a saved model::

    python scripts/profile_forward.py --model ~/resnet18_bench2/model

Stages timed for the current FLOAT32 path:

* ``feeds``    tensor to NumPy plus NCHW to NHWC (``_feeds_for_vstreams``)
* ``infer``    ``InferVStreams.infer`` (host conversion, DMA, NPU, DMA, host conversion)
* ``outputs``  NumPy to tensor plus reshape (``_outputs_from_result``)

Then ``infer`` is compared with raw UINT8 vstreams (no host-side float
conversion) and with batched frames to show what pipelining recovers.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch


def stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(ordered) * 1e3,
        "p95_ms": ordered[int(0.95 * (len(ordered) - 1))] * 1e3,
        "min_ms": ordered[0] * 1e3,
    }


def show(name: str, samples: list[float]) -> None:
    s = stats(samples)
    print(f"{name:<34} median {s['median_ms']:7.3f} ms   p95 {s['p95_ms']:7.3f} ms   min {s['min_ms']:7.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="directory written by HailoModel.save")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()

    from hailo_platform import (
        FormatType,
        InferVStreams,
        InputVStreamParams,
        OutputVStreamParams,
    )

    from torch_hailo import HailoModel
    from torch_hailo.lower import _feeds_for_vstreams, _outputs_from_result

    model = HailoModel.load(args.model)
    torch.manual_seed(0)
    first_shape = None
    n = args.iterations

    with model.session():
        session = model._session
        in_info = session._input_infos[0]
        first_shape = tuple(in_info.shape)  # (H, W, C)
        height, width, channels = first_shape
        x = torch.randn(1, channels, height, width)

        for _ in range(args.warmup):
            model(x)

        t_total, t_feeds, t_infer, t_outputs = [], [], [], []
        for _ in range(n):
            t0 = time.perf_counter()
            feeds = _feeds_for_vstreams((x,), model.input_names, session._input_infos)
            t1 = time.perf_counter()
            result = session._pipeline.infer(feeds)
            t2 = time.perf_counter()
            _outputs_from_result(result, session._output_infos, x.device, model.output_shapes)
            t3 = time.perf_counter()
            t_feeds.append(t1 - t0)
            t_infer.append(t2 - t1)
            t_outputs.append(t3 - t2)
            t_total.append(t3 - t0)
        t_forward = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            t_forward.append(time.perf_counter() - t0)

        print(f"input frame (H, W, C) = {first_shape}, iterations = {n}\n")
        print("== forward() stages, FLOAT32 vstreams ==")
        show("forward() end to end", t_forward)
        show("  feeds (to numpy + transpose)", t_feeds)
        show("  pipeline.infer", t_infer)
        show("  outputs (to tensor + reshape)", t_outputs)
        show("  sum of stages", t_total)

        # Batched frames through the same pipeline: shows pipelining gains.
        print("\n== pipeline.infer with batched frames, FLOAT32 ==")
        for batch in (1, 4, 8, 16):
            frames = np.repeat(feeds[in_info.name], batch, axis=0)
            feed = {in_info.name: np.ascontiguousarray(frames)}
            for _ in range(10):
                session._pipeline.infer(feed)
            samples = []
            for _ in range(max(20, n // batch)):
                t0 = time.perf_counter()
                session._pipeline.infer(feed)
                samples.append(time.perf_counter() - t0)
            per_call = statistics.median(samples)
            print(
                f"batch {batch:>2}: {per_call * 1e3:7.3f} ms/call  "
                f"{per_call / batch * 1e3:7.3f} ms/frame  {batch / per_call:8.1f} FPS"
            )

    # Raw UINT8 vstreams: skips the host-side float <-> int8 conversion.
    import os
    import tempfile

    from hailo_platform import HEF, VDevice

    with tempfile.TemporaryDirectory() as directory:
        hef_path = os.path.join(directory, "model.hef")
        with open(hef_path, "wb") as handle:
            handle.write(model.hef)
        hef = HEF(hef_path)
        with VDevice() as target:
            group = target.configure(hef)[0]
            in_params = InputVStreamParams.make(group, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make(group, format_type=FormatType.UINT8)
            name = hef.get_input_vstream_infos()[0].name
            with group.activate(), InferVStreams(group, in_params, out_params) as pipeline:
                print("\n== pipeline.infer with raw UINT8 vstreams ==")
                for batch in (1, 4, 8, 16):
                    frames = np.random.randint(0, 255, size=(batch, height, width, channels), dtype=np.uint8)
                    feed = {name: frames}
                    for _ in range(10):
                        pipeline.infer(feed)
                    samples = []
                    for _ in range(max(20, n // batch)):
                        t0 = time.perf_counter()
                        pipeline.infer(feed)
                        samples.append(time.perf_counter() - t0)
                    per_call = statistics.median(samples)
                    print(
                        f"batch {batch:>2}: {per_call * 1e3:7.3f} ms/call  "
                        f"{per_call / batch * 1e3:7.3f} ms/frame  {batch / per_call:8.1f} FPS"
                    )

    # Pure host cost of the FLOAT32 conversion pieces.
    print("\n== host-only costs ==")
    arr = np.random.randn(1, channels, height, width).astype(np.float32)
    show("np.transpose + ascontiguous", _time(lambda: np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1))), n))
    tensor = torch.from_numpy(arr)
    show("tensor.detach().cpu().contiguous()", _time(lambda: tensor.detach().cpu().contiguous().float().numpy(), n))
    quantize = lambda: np.clip(np.rint(arr / 0.02) + 128, 0, 255).astype(np.uint8)  # noqa: E731
    show("float32 -> uint8 quantize (numpy)", _time(quantize, n))


def _time(fn, count: int) -> list[float]:
    for _ in range(10):
        fn()
    samples = []
    for _ in range(count):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples


if __name__ == "__main__":
    main()
