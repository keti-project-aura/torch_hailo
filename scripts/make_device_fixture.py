"""Build a Hailo HEF and golden outputs on the compile host for the device test.

Run this where a Dataflow Compiler is installed, then copy the output directory
to the machine that has the Hailo device and run ``tests/test_device_forward.py``
with ``TORCH_HAILO_FIXTURE`` pointing at it.

    python scripts/make_device_fixture.py --hw-arch hailo8 --out /tmp/fixture
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from torch import nn

from torch_hailo import compile


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 8, 3, padding=1)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu2(self.conv2(self.relu1(self.conv1(x))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hw-arch", default="hailo8")
    parser.add_argument("--out", required=True, help="Directory to write the fixture into.")
    args = parser.parse_args()

    torch.manual_seed(0)
    model = Tiny().eval()
    example = (torch.randn(1, 3, 64, 64),)
    calibration = [torch.randn(1, 3, 64, 64) for _ in range(256)]
    hailo_model = compile(model, example, calibration, hw_arch=args.hw_arch, net_name="tiny")

    os.makedirs(args.out, exist_ok=True)
    hailo_model.save(os.path.join(args.out, "model"))

    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        reference = hailo_model.reference_model(x)
        emulated = hailo_model.emulate(x)
        fp32 = model(x)
    np.savez(
        os.path.join(args.out, "golden.npz"),
        x=x.numpy(),
        reference=reference.numpy(),
        emulate=emulated.numpy(),
        fp32=fp32.numpy(),
    )
    print(f"fixture written to {args.out} ({args.hw_arch})")


if __name__ == "__main__":
    main()
