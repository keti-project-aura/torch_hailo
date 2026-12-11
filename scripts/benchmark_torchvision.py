"""Compile a torchvision classifier for Hailo and measure accuracy and speed.

Two stages, because the compile host and the Hailo device are usually different
machines:

``build`` (compile host, needs a Dataflow Compiler and torchvision)
    Compiles the model with ``torch_hailo.compile``, then scores FP32, the PT2E
    reference, and the DFC emulator on an evaluation set. It writes the model
    and the evaluation tensors to ``--out``.

``device`` (machine with the Hailo device, needs HailoRT and torch_hailo)
    Runs the saved model through ``HailoModel.forward`` on every evaluation
    image and reports accuracy and throughput.

Images come from Imagenette (a 10-class subset of ImageNet), so the pretrained
1000-way torchvision weights can be scored without the full ImageNet dataset.
https://github.com/fastai/imagenette

    python scripts/benchmark_torchvision.py build  --model resnet18 --hw-arch hailo8 \
        --data /tmp/data/imagenette2-160 --out /tmp/resnet18_bench
    python scripts/benchmark_torchvision.py device --out ~/resnet18_bench
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

# Imagenette WordNet ids -> ImageNet-1k class indices.
IMAGENETTE_CLASSES = {
    "n01440764": 0,  # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def load_split(root: str, split: str, per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images, labels)``: uint8 ``N x 224 x 224 x 3`` center crops and ImageNet labels."""

    from PIL import Image

    rng = np.random.default_rng(seed)
    images, labels = [], []
    for wnid, label in IMAGENETTE_CLASSES.items():
        folder = os.path.join(root, split, wnid)
        names = sorted(name for name in os.listdir(folder) if name.lower().endswith((".jpeg", ".jpg")))
        for name in rng.permutation(names)[:per_class]:
            with Image.open(os.path.join(folder, name)) as image:
                image = image.convert("RGB")
                scale = 256 / min(image.size)
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
                left, top = (image.width - 224) // 2, (image.height - 224) // 2
                images.append(np.asarray(image.crop((left, top, left + 224, top + 224))))
            labels.append(label)
    return np.stack(images), np.asarray(labels)


def normalize(images: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> normalized float32 NCHW."""

    x = torch.from_numpy(images).float().div(255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


def metrics(logits: np.ndarray, labels: np.ndarray, fp32: np.ndarray) -> dict[str, float]:
    """Top-1 against the labels, agreement with FP32, and logit cosine similarity."""

    pred = logits.argmax(axis=1)
    cosine = (logits * fp32).sum(axis=1) / (np.linalg.norm(logits, axis=1) * np.linalg.norm(fp32, axis=1))
    return {
        "top1": float((pred == labels).mean() * 100),
        "agree_fp32": float((pred == fp32.argmax(axis=1)).mean() * 100),
        "cosine": float(cosine.mean()),
    }


def build(args: argparse.Namespace) -> None:
    import torchvision.models as tvm

    from torch_hailo import compile

    os.makedirs(args.out, exist_ok=True)
    model = tvm.get_model(args.model, weights="DEFAULT").eval()
    calib_images, _ = load_split(args.data, "train", args.calib_per_class, seed=0)
    eval_images, eval_labels = load_split(args.data, "val", args.eval_per_class, seed=1)
    print(f"calibration images: {len(calib_images)}, evaluation images: {len(eval_images)}")

    example = (normalize(eval_images[:1]),)
    calibration = (normalize(calib_images[i : i + 1]) for i in range(len(calib_images)))
    started = time.perf_counter()
    hailo_model = compile(
        model,
        example,
        calibration,
        hw_arch=args.hw_arch,
        net_name=args.model,
        model_script=args.model_script,
    )
    compile_seconds = time.perf_counter() - started
    hailo_model.save(os.path.join(args.out, "model"))
    print(f"compiled in {compile_seconds:.0f}s, HEF {len(hailo_model.hef) / 1e6:.2f} MB")

    fp32, reference = [], []
    with torch.no_grad():
        for i in range(len(eval_images)):
            x = normalize(eval_images[i : i + 1])
            fp32.append(model(x).numpy()[0])
            reference.append(hailo_model.reference_model(x).numpy()[0])
    fp32, reference = np.stack(fp32), np.stack(reference)

    # Images are grouped by class, so take evenly spaced ones instead of the first few.
    count = min(args.emulate_samples, len(eval_images))
    emulate_idx = np.linspace(0, len(eval_images) - 1, count).round().astype(int)
    emulated = []
    started = time.perf_counter()
    with torch.no_grad():
        for i in emulate_idx:
            emulated.append(hailo_model.emulate(normalize(eval_images[i : i + 1])).numpy()[0])
    emulated = np.stack(emulated)
    print(f"emulated {count} images in {time.perf_counter() - started:.0f}s")

    # Save the expensive outputs before scoring so a metrics error loses nothing.
    np.savez(
        os.path.join(args.out, "eval.npz"),
        images=eval_images,
        labels=eval_labels,
        fp32=fp32,
        reference=reference,
        emulated=emulated,
        emulate_idx=emulate_idx,
    )
    results = {
        "model": args.model,
        "hw_arch": args.hw_arch,
        "model_script": args.model_script,
        "calibration_samples": hailo_model.diagnostics.get("calibration_samples"),
        "compile_seconds": compile_seconds,
        "hef_mb": len(hailo_model.hef) / 1e6,
        "eval_images": len(eval_images),
        "fp32": metrics(fp32, eval_labels, fp32),
        "pt2e_reference": metrics(reference, eval_labels, fp32),
        # The emulator is slow, so it scores a subset. The same subset is scored
        # for FP32 and the PT2E reference so the three can be compared directly.
        f"subset_{count}_fp32": metrics(fp32[emulate_idx], eval_labels[emulate_idx], fp32[emulate_idx]),
        f"subset_{count}_pt2e_reference": metrics(reference[emulate_idx], eval_labels[emulate_idx], fp32[emulate_idx]),
        f"subset_{count}_emulator": metrics(emulated, eval_labels[emulate_idx], fp32[emulate_idx]),
    }
    with open(os.path.join(args.out, "host_results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


def device(args: argparse.Namespace) -> None:
    from torch_hailo import HailoModel

    data = np.load(os.path.join(args.out, "eval.npz"))
    images, labels, fp32 = data["images"], data["labels"], data["fp32"]
    model = HailoModel.load(os.path.join(args.out, "model"))
    step = args.batch
    inputs = [normalize(images[i : i + step]) for i in range(0, len(images), step)]

    logits = []
    with model.session():
        for x in inputs[:5]:  # warm up
            model(x)
        started = time.perf_counter()
        for x in inputs:
            logits.append(model(x).numpy())
        elapsed = time.perf_counter() - started
    logits = np.concatenate(logits)

    idx = data["emulate_idx"]
    count = len(idx)
    results = {
        "model": os.path.basename(os.path.normpath(args.out)),
        "hw_arch": model.hw_arch,
        "batch": step,
        "eval_images": len(images),
        "device": metrics(logits, labels, fp32),
        "fp32": metrics(fp32, labels, fp32),
        "pt2e_reference": metrics(data["reference"], labels, fp32),
        f"subset_{count}_device": metrics(logits[idx], labels[idx], fp32[idx]),
        # Agreement of the device with the emulator on the same images.
        f"subset_{count}_device_vs_emulator": metrics(logits[idx], data["emulated"].argmax(axis=1), data["emulated"]),
        "ms_per_image": elapsed / len(images) * 1000,
        "images_per_second": len(images) / elapsed,
    }
    with open(os.path.join(args.out, "device_results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    build_parser = sub.add_parser("build", help="Compile and score on the compile host.")
    build_parser.add_argument("--model", default="resnet18")
    build_parser.add_argument("--hw-arch", default="hailo8")
    build_parser.add_argument(
        "--model-script",
        default=None,
        help='DFC model script, for example "model_optimization_flavor(optimization_level=1)".',
    )
    build_parser.add_argument("--data", required=True, help="Imagenette root (contains train/ and val/).")
    build_parser.add_argument("--out", required=True)
    build_parser.add_argument("--calib-per-class", type=int, default=103, help="103 x 10 classes is about 1024.")
    build_parser.add_argument("--eval-per-class", type=int, default=50)
    build_parser.add_argument("--emulate-samples", type=int, default=100)
    build_parser.set_defaults(func=build)

    device_parser = sub.add_parser("device", help="Run the saved model on the Hailo device.")
    device_parser.add_argument("--out", required=True, help="Directory written by the build stage.")
    device_parser.add_argument("--batch", type=int, default=1, help="Frames per forward() call.")
    device_parser.set_defaults(func=device)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
