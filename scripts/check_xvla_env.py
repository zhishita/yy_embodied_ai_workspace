#!/usr/bin/env python3
"""Check the pinned strategy environment without loading a model."""

import argparse
import importlib
import importlib.metadata
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


CORE_IMPORTS = (
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "peft",
    "accelerate",
    "safetensors",
    "numpy",
    "scipy.spatial.transform",
    "PIL.Image",
    "einops",
    "timm",
    "mmengine.fileio",
    "av",
    "pyarrow",
    "h5py",
    "cv2",
    "yaml",
    "websockets",
    "msgpack",
    "msgpack_numpy",
    "pydantic",
    "XPolicyLab.client_server.ws.model_server",
    "XPolicyLab.policy.X_VLA.model",
)

CONFLICTING_IMAGE_PACKAGES = (
    "mmengine",
    "opencv-python",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
)


def gpu_ordinal(value: str) -> int:
    try:
        ordinal = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU must be a non-negative CUDA ordinal") from exc
    if ordinal < 0:
        raise argparse.ArgumentTypeError("GPU must be a non-negative CUDA ordinal")
    return ordinal


def check_versions() -> dict[str, str]:
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "xvla"
    errors = []
    versions = {}
    for filename in ("requirements-cu128.txt", "requirements.txt"):
        for line in (config_dir / filename).read_text(encoding="utf-8").splitlines():
            spec = line.partition("#")[0].strip()
            if not spec or spec.startswith("-c "):
                continue
            name, expected = spec.split("==", maxsplit=1)
            try:
                installed = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                installed = "missing"
            if installed != expected:
                errors.append(f"{name} {installed}, expected {expected}")
            versions[name] = installed
    if errors:
        raise RuntimeError("Pinned package versions differ:\n  " + "\n  ".join(errors))
    return versions


def conflicting_image_packages() -> list[str]:
    installed = []
    for name in CONFLICTING_IMAGE_PACKAGES:
        try:
            importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        installed.append(name)
    return installed


def check_xpolicylab_editable(source: Path) -> None:
    distribution = importlib.metadata.distribution("xpolicylab")
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    if direct_url.get("dir_info", {}).get("editable") is not True:
        raise RuntimeError("XPolicyLab is not installed in editable mode")
    xpolicylab = importlib.import_module("XPolicyLab")
    if Path(xpolicylab.__file__).resolve() != source.resolve() / "XPolicyLab.py":
        raise RuntimeError("XPolicyLab was imported from a different checkout")


def check_image_processing() -> None:
    import cv2
    from mmengine import fileio
    import numpy as np

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[2:6, 3:5] = (40, 90, 150)
    encoded_ok, encoded = cv2.imencode(".png", image)
    if not encoded_ok:
        raise RuntimeError("OpenCV could not encode the test PNG")
    with TemporaryDirectory() as directory:
        path = fileio.join_path(directory, "probe.png")
        fileio.put(encoded.tobytes(), path)
        data = fileio.get(path)
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if not np.array_equal(decoded, image):
        raise RuntimeError("OpenCV/MMEngine fileio PNG round-trip changed the pixels")
    print(f"OpenCV {cv2.__version__} and MMEngine fileio PNG round-trip passed")


def check_pyav_video() -> None:
    import av
    import numpy as np

    expected = np.empty((2, 16, 16, 3), dtype=np.uint8)
    expected[0].fill(32)
    expected[1].fill(192)
    buffer = BytesIO()
    with av.open(buffer, mode="w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=2)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        for image in expected:
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    # Exercise the same demux, decode and RGB conversion as XPolicyLab's reader.
    buffer.seek(0)
    with av.open(buffer, options={"threads": "2"}) as video:
        images = [
            frame.to_ndarray(format="rgb24")
            for packet in video.demux(video=0)
            for frame in packet.decode()
        ]
    if len(images) != len(expected) or any(
        image.shape != expected.shape[1:] or image.dtype != expected.dtype for image in images
    ):
        raise RuntimeError("PyAV video check returned unexpected frame count, shape or dtype")
    if not np.allclose(np.stack(images), expected, rtol=0, atol=8):
        raise RuntimeError("PyAV MP4 round-trip changed the frame order or pixel values")
    print(f"PyAV {av.__version__} MP4 round-trip passed (two RGB frames)")


def check_gpu(torch, ordinal: int) -> None:
    if not torch.cuda.is_available() or ordinal >= torch.cuda.device_count():
        raise RuntimeError(f"cuda:{ordinal} is not visible to PyTorch")
    device = torch.device(f"cuda:{ordinal}")
    properties = torch.cuda.get_device_properties(device)
    uuid = f"GPU-{properties.uuid}"
    occupancy = subprocess.run(
        [
            "nvidia-smi",
            "--id",
            uuid,
            "--query-gpu=uuid,memory.used,memory.free,utilization.gpu",
            "--format=csv",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    print(occupancy.stdout.strip(), flush=True)
    result = torch.arange(4, device=device, dtype=torch.float32).square().sum().item()
    if result != 14.0:
        raise RuntimeError(f"unexpected CUDA tensor result: {result}")
    print(f"CUDA tensor check passed on cuda:{ordinal} ({properties.name})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, help="expected Conda prefix")
    parser.add_argument("--source", type=Path, help="expected XPolicyLab checkout")
    parser.add_argument("--gpu", type=gpu_ordinal, help="authorized CUDA-visible ordinal for the tensor check")
    parser.add_argument("--list-conflicting-image-packages", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        if sys.version_info[:2] != (3, 10):
            raise RuntimeError(f"Python 3.10 is required, found {sys.version.split()[0]}")
        if args.prefix is not None and Path(sys.prefix).resolve() != args.prefix.resolve():
            raise RuntimeError("Python is running outside the expected Conda prefix")
        conflicts = conflicting_image_packages()
        if args.list_conflicting_image_packages:
            print(" ".join(conflicts))
            return 0
        if conflicts:
            raise RuntimeError("Conflicting image packages are installed: " + ", ".join(conflicts))
        print(f"Python {sys.version.split()[0]} at {sys.prefix}")
        check_versions()

        os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
        if args.source is not None:
            check_xpolicylab_editable(args.source)
        for name in CORE_IMPORTS:
            try:
                importlib.import_module(name)
            except Exception as exc:
                raise RuntimeError(f"import {name} failed: {exc}") from exc

        check_image_processing()
        check_pyav_video()
        torch = importlib.import_module("torch")
        if torch.__version__ != "2.7.0+cu128" or torch.version.cuda != "12.8":
            raise RuntimeError(f"unexpected torch/CUDA build: {torch.__version__}, {torch.version.cuda}")
        print(f"Core imports passed. PyTorch {torch.__version__}, CUDA build {torch.version.cuda}.")
        print(f"CUDA runtime available: {torch.cuda.is_available()}")
        if args.gpu is not None:
            check_gpu(torch, args.gpu)
        else:
            print("CUDA tensor check requires an explicit --gpu.")
    except (OSError, RuntimeError, ValueError, ImportError, subprocess.SubprocessError) as exc:
        print(f"Environment check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
