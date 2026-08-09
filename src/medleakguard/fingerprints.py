# SPDX-License-Identifier: Apache-2.0
"""Deterministic image fingerprints and optional embeddings."""

from __future__ import annotations

import hashlib
import io
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from medleakguard import __version__
from medleakguard.config import AuditConfig

CANONICAL_VERSION = "raster-v1"
RASTER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without loading it entirely into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _standardize_pillow(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode in {"1", "L"}:
        return image.convert("L")
    if image.mode in {"I;16", "I;16L", "I;16B", "I"}:
        return image.convert("I")
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        return image.convert("RGBA")
    return image.convert("RGB")


def _dicom_array(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError(
            "DICOM pixel fingerprinting requires 'medleakguard[dicom]' and a decoder "
            "for the file's transfer syntax"
        ) from exc
    dataset = pydicom.dcmread(path, force=False)
    frames = int(getattr(dataset, "NumberOfFrames", 1))
    if frames != 1:
        raise RuntimeError("multi-frame DICOM pixel fingerprinting is outside v0.1.0 scope")
    try:
        array = np.asarray(dataset.pixel_array)
    except Exception as exc:
        raise RuntimeError(
            "DICOM pixels could not be decoded; install an appropriate pylibjpeg/GDCM decoder"
        ) from exc
    meta = {
        "mode": str(getattr(dataset, "PhotometricInterpretation", "DICOM")),
        "bit_depth": int(getattr(dataset, "BitsAllocated", array.dtype.itemsize * 8)),
    }
    return array, meta


def canonical_pixels(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode a file into a stable pixel array and descriptive metadata."""

    if path.suffix.lower() in RASTER_EXTENSIONS:
        with Image.open(path) as source:
            image = _standardize_pillow(source)
            array = np.asarray(image)
            if array.dtype.byteorder == ">":
                array = array.byteswap().view(array.dtype.newbyteorder("<"))
            array = np.ascontiguousarray(array)
            bit_depth = array.dtype.itemsize * 8
            return array, {
                "width": int(image.width),
                "height": int(image.height),
                "mode": image.mode,
                "bit_depth": bit_depth,
                "frame_count": int(getattr(source, "n_frames", 1)),
            }
    array, meta = _dicom_array(path)
    if array.dtype.byteorder == ">":
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    array = np.ascontiguousarray(array)
    meta.update(
        {
            "width": int(array.shape[-1]),
            "height": int(array.shape[-2]),
            "frame_count": 1,
        }
    )
    return array, meta


def decoded_pixel_sha256(array: np.ndarray, meta: dict[str, Any]) -> str:
    """Hash canonical decoded pixels including representation metadata."""

    header = (
        f"{CANONICAL_VERSION}|{array.shape}|{array.dtype.str}|{meta.get('mode', '')}|"
        f"{meta.get('bit_depth', '')}|"
    ).encode()
    digest = hashlib.sha256(header)
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _as_luminance(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and array.shape[-1] >= 3:
        values = (
            0.299 * array[..., 0].astype(np.float64)
            + 0.587 * array[..., 1].astype(np.float64)
            + 0.114 * array[..., 2].astype(np.float64)
        )
    else:
        values = array.astype(np.float64)
    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))
    if maximum <= minimum:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - minimum) * 255.0 / (maximum - minimum), 0, 255).astype(np.uint8)


def _resize_luminance(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(_as_luminance(array), mode="L")
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS), dtype=np.float64)


def dhash(array: np.ndarray, hash_size: int = 8) -> str:
    """Compute a horizontal difference hash."""

    pixels = _resize_luminance(array, (hash_size + 1, hash_size))
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = sum(int(bit) << index for index, bit in enumerate(bits.ravel()))
    return f"{value:0{hash_size * hash_size // 4}x}"


def phash(array: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute a DCT perceptual hash without importing an embedding stack."""

    size = hash_size * highfreq_factor
    pixels = _resize_luminance(array, (size, size))
    coordinates = np.arange(size)
    frequencies = np.arange(size)[:, None]
    transform = np.cos((math.pi / size) * (coordinates + 0.5) * frequencies)
    transform[0, :] *= 1.0 / math.sqrt(2.0)
    dct = (2.0 / size) * transform @ pixels @ transform.T
    low = dct[:hash_size, :hash_size]
    median = float(np.median(low[1:, :]))
    bits = low > median
    value = sum(int(bit) << index for index, bit in enumerate(bits.ravel()))
    return f"{value:0{hash_size * hash_size // 4}x}"


def whash(array: np.ndarray, hash_size: int = 8) -> str:
    """Compute an optional Haar wavelet hash."""

    try:
        import pywt
    except ImportError as exc:
        raise RuntimeError("wHash requires the optional 'medleakguard[wavelet]' extra") from exc
    pixels = _resize_luminance(array, (hash_size * 2, hash_size * 2))
    approximation, _ = pywt.dwt2(pixels, "haar")
    median = float(np.median(approximation))
    bits = approximation > median
    value = sum(int(bit) << index for index, bit in enumerate(bits.ravel()))
    return f"{value:0{hash_size * hash_size // 4}x}"


class EmbeddingProvider(ABC):
    """Interface for optional image embedding backends."""

    name: str
    version: str

    @abstractmethod
    def embed(self, paths: Iterable[Path]) -> np.ndarray:
        """Return one normalized embedding per path."""


class ResNet18EmbeddingProvider(EmbeddingProvider):
    """Lazy torchvision ResNet-18 feature provider."""

    name = "torchvision-resnet18"

    def __init__(self, batch_size: int = 16) -> None:
        try:
            import torch
            import torchvision
        except ImportError as exc:
            raise RuntimeError(
                "ResNet-18 embeddings require the optional 'medleakguard[embeddings]' extra"
            ) from exc
        self._torch = torch
        self._torchvision = torchvision
        self.batch_size = batch_size
        self.version = str(torchvision.__version__)
        model = torchvision.models.resnet18(weights=None)
        self.model = torch.nn.Sequential(*list(model.children())[:-1]).eval()
        self.transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize((224, 224)),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def embed(self, paths: Iterable[Path]) -> np.ndarray:
        path_list = list(paths)
        output: list[np.ndarray] = []
        with self._torch.inference_mode():
            for start in range(0, len(path_list), self.batch_size):
                images = []
                for path in path_list[start : start + self.batch_size]:
                    with Image.open(path) as source:
                        images.append(self.transform(source.convert("RGB")))
                batch = self._torch.stack(images)
                features = self.model(batch).flatten(1)
                features = self._torch.nn.functional.normalize(features, dim=1)
                output.append(features.cpu().numpy())
        return np.concatenate(output) if output else np.empty((0, 512), dtype=np.float32)


def fingerprint_manifest(
    config: AuditConfig,
    manifest: pd.DataFrame,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Fingerprint every decodable image and return errors separately."""

    inputs = [
        (config, str(row.sample_id), str(row.path))
        for row in manifest[["sample_id", "path"]].itertuples(index=False)
    ]
    workers = config.runtime.resolved_workers
    # Process startup and scientific-stack imports dominate small manifests,
    # especially with Windows spawn. Keep those on the exact serial path.
    if workers > 1 and len(inputs) >= 256:
        chunksize = max(1, min(64, len(inputs) // max(1, workers * 4)))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            completed = []
            for index, completed_value in enumerate(
                executor.map(_fingerprint_record, inputs, chunksize=chunksize), start=1
            ):
                completed.append(completed_value)
                if progress_callback is not None:
                    progress_callback(index, len(inputs))
    else:
        completed = []
        for index, fingerprint_input in enumerate(inputs, start=1):
            completed.append(_fingerprint_record(fingerprint_input))
            if progress_callback is not None:
                progress_callback(index, len(inputs))
    records = [record for record, _ in completed]
    errors = [error for _, error in completed if error]
    result = pd.DataFrame.from_records(records)
    if config.fingerprints.embedding_provider == "resnet18" and not result.empty:
        provider = ResNet18EmbeddingProvider(config.fingerprints.embedding_batch_size)
        valid = result["error"].eq("")
        vectors = provider.embed(Path(str(value)) for value in manifest.loc[valid, "path"])
        result["embedding"] = None
        result.loc[valid, "embedding"] = pd.Series(
            [vector.astype(float).tolist() for vector in vectors], index=result.index[valid]
        )
        result["embedding_provider"] = provider.name
        result["embedding_version"] = provider.version
    return result, errors


def _fingerprint_record(
    value: tuple[AuditConfig, str, str],
) -> tuple[dict[str, Any], str]:
    """Compute one record in a process-safe, order-independent worker."""

    config, sample_id, path_value = value
    path = Path(path_value)
    try:
        stat_result = path.stat()
        file_size: int | Any = stat_result.st_size
        file_mtime_ns: int | Any = stat_result.st_mtime_ns
    except OSError:
        file_size = pd.NA
        file_mtime_ns = pd.NA
    record: dict[str, Any] = {
        "sample_id": sample_id,
        "raw_sha256": "",
        "pixel_sha256": "",
        "width": pd.NA,
        "height": pd.NA,
        "mode": "",
        "bit_depth": pd.NA,
        "file_size": file_size,
        "file_mtime_ns": file_mtime_ns,
        "phash": "",
        "dhash": "",
        "whash": "",
        "detector_version": __version__,
        "canonical_version": CANONICAL_VERSION,
        "config_hash": config.config_hash(),
        "fingerprint_config_hash": config.stage_hash("fingerprint"),
        "error": "",
    }
    try:
        try:
            from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]
        except ImportError:
            limit_context: Any = None
        else:
            limit_context = threadpool_limits(limits=1)
        if limit_context is not None:
            limit_context.__enter__()
        try:
            if config.fingerprints.raw_sha256:
                record["raw_sha256"] = file_sha256(path)
            array, metadata = canonical_pixels(path)
            record.update(metadata)
            if config.fingerprints.pixel_sha256:
                record["pixel_sha256"] = decoded_pixel_sha256(array, metadata)
            if config.fingerprints.phash:
                record["phash"] = phash(array)
            if config.fingerprints.dhash:
                record["dhash"] = dhash(array)
            if config.fingerprints.whash:
                record["whash"] = whash(array)
        finally:
            if limit_context is not None:
                limit_context.__exit__(None, None, None)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        record["error"] = message
        if config.runtime.fail_on_corrupt:
            raise ValueError("fingerprinting failed for a configured input file") from exc
        return record, message
    return record, ""


def image_bytes(array: np.ndarray, format_name: str = "PNG") -> bytes:
    """Serialize a test/demo array deterministically."""

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=format_name)
    return buffer.getvalue()
