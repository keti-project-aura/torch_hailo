"""Measure HailoRT's InferModel API (sync and async) against the CLI benchmark.

Run on the device with a saved model::

    python scripts/profile_infer_model.py --model ~/resnet18_bench2/model

Reports, for UINT8 and FLOAT32 host formats:

* sync ``run`` latency for one frame
* async ``run_async`` throughput with 1..16 frames in flight

It also tries ``set_format_order(NCHW)`` on the input, which would remove the
host-side transpose, and checks that its output equals the NHWC path.

This is an investigation tool: it uses HailoRT directly and does not touch
``torch_hailo``'s runtime.
"""

from __future__ import annotations

import argparse
import functools
import os
import queue
import statistics
import tempfile
import time

import numpy as np

ERRORS: list[BaseException] = []


def record(completion_info) -> None:
    """Async callbacks are the only place HailoRT reports a failed job."""

    if completion_info.exception is not None:
        ERRORS.append(completion_info.exception)


def check_errors(what: str) -> None:
    if ERRORS:
        raise RuntimeError(f"{what}: {len(ERRORS)} jobs failed, first: {ERRORS[0]!r}")


def median_ms(samples: list[float]) -> float:
    return statistics.median(samples) * 1e3


def activate(configured, scheduler: bool) -> None:
    """Without a scheduler the configured model must be activated by hand."""

    if not scheduler:
        configured.activate()


def open_model(vdevice, hef_path: str, dtype_name: str, input_order=None):
    from hailo_platform import FormatType

    infer_model = vdevice.create_infer_model(hef_path)
    fmt = {"uint8": FormatType.UINT8, "float32": FormatType.FLOAT32}[dtype_name]
    infer_model.input().set_format_type(fmt)
    infer_model.output().set_format_type(fmt)
    if input_order is not None:
        infer_model.input().set_format_order(input_order)
    return infer_model


def make_buffers(infer_model, dtype_name: str, rng: np.random.Generator):
    dtype = {"uint8": np.uint8, "float32": np.float32}[dtype_name]
    in_shape = tuple(infer_model.input().shape)
    out_shape = tuple(infer_model.output().shape)
    if dtype == np.uint8:
        data = rng.integers(0, 255, size=in_shape, dtype=np.uint8)
    else:
        data = rng.standard_normal(in_shape).astype(np.float32)
    return data, np.empty(out_shape, dtype=dtype)


def sync_latency(configured, infer_model, dtype_name: str, iterations: int) -> float:
    rng = np.random.default_rng(0)
    data, out = make_buffers(infer_model, dtype_name, rng)
    bindings = configured.create_bindings()
    bindings.input().set_buffer(data)
    bindings.output().set_buffer(out)
    # ``run`` does not raise for a failed job, so wait on an async job with a callback.
    def once() -> None:
        configured.run_async([bindings], callback=record).wait(1000)

    for _ in range(50):
        once()
    check_errors("sync warm-up")
    samples = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        once()
        samples.append(time.perf_counter() - t0)
    check_errors("sync run")
    return median_ms(samples)


def async_fps(configured, infer_model, dtype_name: str, depth: int, frames: int) -> float:
    rng = np.random.default_rng(0)
    slots = []
    for _ in range(depth):
        data, out = make_buffers(infer_model, dtype_name, rng)
        bindings = configured.create_bindings()
        bindings.input().set_buffer(data)
        bindings.output().set_buffer(out)
        slots.append(bindings)
    free: queue.SimpleQueue[int] = queue.SimpleQueue()
    for index in range(depth):
        free.put(index)

    def done(index: int, completion_info) -> None:
        record(completion_info)
        free.put(index)

    def run(count: int) -> None:
        for _ in range(count):
            index = free.get()
            configured.run_async([slots[index]], callback=functools.partial(done, index))
        for _ in range(depth):  # drain: every slot is free again
            free.get()
        for index in range(depth):
            free.put(index)

    run(min(100, frames))
    check_errors("async warm-up")
    t0 = time.perf_counter()
    run(frames)
    elapsed = time.perf_counter() - t0
    check_errors("async run")
    return frames / elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--frames", type=int, default=3000)
    parser.add_argument("--scheduler", action="store_true", help="use the ROUND_ROBIN scheduler")
    args = parser.parse_args()

    from hailo_platform import FormatOrder, HailoSchedulingAlgorithm, VDevice

    with tempfile.TemporaryDirectory() as directory:
        hef_path = os.path.join(directory, "model.hef")
        with open(os.path.join(args.model, "model.hef"), "rb") as source, open(hef_path, "wb") as target:
            target.write(source.read())

        params = VDevice.create_params()
        if args.scheduler:
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        with VDevice(params) as vdevice:
            for dtype_name in ("uint8", "float32"):
                infer_model = open_model(vdevice, hef_path, dtype_name)
                in_shape, out_shape = tuple(infer_model.input().shape), tuple(infer_model.output().shape)
                print(f"\n== {dtype_name}: input {in_shape} output {out_shape}")
                with infer_model.configure() as configured:
                    activate(configured, args.scheduler)
                    latency = sync_latency(configured, infer_model, dtype_name, args.iterations)
                    print(f"sync run latency        {latency:7.3f} ms")
                    print(f"async queue size        {configured.get_async_queue_size()}")
                    for depth in (1, 2, 4, 8, 16):
                        fps = async_fps(configured, infer_model, dtype_name, depth, args.frames)
                        print(f"async in flight {depth:>2}      {fps:8.1f} FPS  ({1e3 / fps:6.3f} ms/frame)")

            print("\n== float32 input with NCHW format order")
            try:
                reference_model = open_model(vdevice, hef_path, "float32")
                h, w, c = tuple(reference_model.input().shape)
                rng = np.random.default_rng(1)
                nchw = rng.standard_normal((c, h, w)).astype(np.float32)
                nhwc = np.ascontiguousarray(nchw.transpose(1, 2, 0))

                with reference_model.configure() as configured:
                    activate(configured, args.scheduler)
                    bindings = configured.create_bindings()
                    out_ref = np.full(tuple(reference_model.output().shape), np.nan, dtype=np.float32)
                    bindings.input().set_buffer(nhwc)
                    bindings.output().set_buffer(out_ref)
                    configured.run_async([bindings], callback=record).wait(1000)
                    check_errors("NHWC reference")
                    assert np.isfinite(out_ref).all(), "reference output was never written"

                nchw_model = open_model(vdevice, hef_path, "float32", input_order=FormatOrder.NCHW)
                print(f"input shape after set_format_order(NCHW): {tuple(nchw_model.input().shape)}")
                with nchw_model.configure() as configured:
                    activate(configured, args.scheduler)
                    bindings = configured.create_bindings()
                    out_nchw = np.full(tuple(nchw_model.output().shape), np.nan, dtype=np.float32)
                    bindings.input().set_buffer(nchw)
                    bindings.output().set_buffer(out_nchw)
                    configured.run_async([bindings], callback=record).wait(1000)
                    check_errors("NCHW")
                    assert np.isfinite(out_nchw).all(), "NCHW output was never written"
                    print(f"max |NCHW - NHWC| output diff: {float(np.abs(out_nchw - out_ref).max()):.6f}")
                    samples = []
                    for _ in range(args.iterations):
                        t0 = time.perf_counter()
                        configured.run_async([bindings], callback=record).wait(1000)
                        samples.append(time.perf_counter() - t0)
                    check_errors("NCHW timing")
                    print(f"sync run latency (NCHW) {median_ms(samples):7.3f} ms")
            except Exception as exc:  # noqa: BLE001 - report whatever HailoRT says
                print(f"NCHW input not usable: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
