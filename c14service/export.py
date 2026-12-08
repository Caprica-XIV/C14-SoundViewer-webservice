"""Écriture de fichiers WAV et PNG avec la bibliothèque standard uniquement (pas de Pillow)."""
import struct
import wave
import zlib
from pathlib import Path

import numpy as np


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    """Écrit un WAV PCM 16 bits. ``samples`` : float32 (n, canaux) dans [-1, 1]."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(samples.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def write_png(path: Path, image: np.ndarray) -> None:
    """Écrit un PNG 8 bits. ``image`` : uint8 (h, w) en niveaux de gris ou (h, w, 3) en RGB."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if image.ndim == 2:
        color_type = 0
    elif image.ndim == 3 and image.shape[2] == 3:
        color_type = 2
    else:
        raise ValueError("image (h, w) ou (h, w, 3) attendue")
    h, w = image.shape[:2]
    rows = image.reshape(h, -1)
    raw = np.hstack([np.zeros((h, 1), np.uint8), rows]).tobytes()  # filtre 0 sur chaque ligne
    header = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 6))
        + _chunk(b"IEND", b"")
    )


def colormap(levels_u8: np.ndarray) -> np.ndarray:
    """Palette noir -> violet -> orange -> jaune pâle (lisible pour un spectrogramme). Retourne (…, 3) uint8."""
    stops = np.array([
        [0, 0, 0],
        [40, 10, 90],
        [150, 30, 110],
        [235, 100, 40],
        [255, 230, 150],
    ], dtype=np.float32)
    x = np.linspace(0, 255, len(stops))
    lut = np.stack([np.interp(np.arange(256), x, stops[:, c]) for c in range(3)], axis=1).astype(np.uint8)
    return lut[levels_u8]
