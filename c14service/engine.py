"""Moteur audio indépendant du matériel : tampon circulaire + analyse + export.

``AudioEngine.feed()`` reçoit les blocs d'échantillons (depuis la carte son ou un test),
le reste du service lit les résultats via les méthodes ``wave``, ``envelope_since``,
``spectrum_since`` et ``save``.
"""
import base64
import math
import threading
import time
from pathlib import Path

import numpy as np

from . import analysis, export
from .ring import RingBuffer


class AudioEngine:
    def __init__(self, rate: int, channels: int, buffer_seconds: float = 30.0,
                 n_fft: int = 2048, hop: int = 512) -> None:
        self.rate = int(rate)
        self.channels = int(channels)
        self.buffer_seconds = float(buffer_seconds)
        self.audio = RingBuffer(max(1, int(self.rate * self.buffer_seconds)), self.channels)
        self.spectro = analysis.Spectrogram(
            self.rate, n_fft, hop,
            capacity_frames=int(self.rate * self.buffer_seconds / hop) + 1,
        )
        self._proc_lock = threading.Lock()

    # --- Entrée -------------------------------------------------------------
    def feed(self, block: np.ndarray) -> None:
        """Ajoute un bloc float32 de forme (n, canaux)."""
        self.audio.write(block)

    def process(self) -> int:
        """Met à jour le spectrogramme avec les nouveaux échantillons."""
        with self._proc_lock:
            return self.spectro.process(self.audio)

    # --- Lecture ------------------------------------------------------------
    def levels(self, seconds: float = 0.05) -> tuple[float, float]:
        end = self.audio.written
        _, s = self.audio.read(end - int(self.rate * seconds), end)
        return analysis.levels(s)

    def wave(self, ms: float, points: int) -> dict:
        """Enveloppe min/max des ``ms`` dernières millisecondes sur ``points`` intervalles."""
        end = self.audio.written
        start, s = self.audio.read(end - int(self.rate * ms / 1000.0), end)
        mins, maxs = analysis.envelope(s.mean(axis=1), points)
        return {"start": start, "end": end,
                "min": np.round(mins, 4).tolist(), "max": np.round(maxs, 4).tolist()}

    def envelope_since(self, since: int | None, bucket: int, max_buckets: int = 4000) -> dict:
        """Enveloppe min/max par paquets de ``bucket`` échantillons, depuis la position ``since``.

        Seuls les paquets complets sont renvoyés ; ``next`` est la position à redemander.
        Si le client a trop de retard, on saute au plus récent (``skipped`` = true).
        """
        bucket = max(1, int(bucket))
        end = self.audio.written
        skipped = False
        if since is None or since < 0 or since > end:
            since = end - (end % bucket)
        if end - since > max_buckets * bucket or since < self.audio.oldest:
            since = end - max_buckets * bucket
            since = max(since, self.audio.oldest)
            since += (-since) % bucket   # aligné sur bucket
            skipped = True
        n = (end - since) // bucket
        if n <= 0:
            return {"first": since, "next": since, "skipped": skipped, "min": [], "max": []}
        _, s = self.audio.read(since, since + n * bucket)
        mono = s.mean(axis=1).reshape(n, bucket)
        return {"first": since, "next": since + n * bucket, "skipped": skipped,
                "min": np.round(mono.min(axis=1), 4).tolist(),
                "max": np.round(mono.max(axis=1), 4).tolist()}

    def spectrum_since(self, since: int | None, limit: int, bins: int,
                       fmin: float, fmax: float, db_min: float, db_max: float,
                       scale: str = "linear") -> dict:
        """Nouvelles trames du spectrogramme depuis l'indice ``since``.

        Chaque trame est réduite à ``bins`` bandes (``scale`` : linear ou log) entre fmin et fmax, convertie
        en niveaux 0-255 (db_min -> 0, db_max -> 255). ``data`` : base64 de
        ``count * bins`` octets, trame par trame, basses fréquences en premier.
        """
        self.process()
        frames = self.spectro.frames
        end = frames.written
        limit = max(1, int(limit))
        skipped = False
        if since is None or since < 0 or since > end:
            since = end
        if end - since > limit or since < frames.oldest:
            since = max(end - limit, frames.oldest)
            skipped = True
        first, rows = frames.read(since, end)
        reduced = analysis.reduce_bins(rows, self.spectro.freqs, bins, fmin, fmax, scale)
        levels = analysis.db_to_u8(reduced, db_min, db_max)
        return {"first": first, "next": first + len(rows), "count": len(rows), "bins": int(bins), "scale": scale,
                "skipped": skipped, "frame_rate": self.spectro.frame_rate,
                "data": base64.b64encode(levels.tobytes()).decode("ascii")}

    # --- Export (uniquement sur demande explicite) ---------------------------
    def save(self, directory: Path, seconds: float, wav: bool = True, png: bool = True,
             fmax: float | None = None, db_min: float = -100.0, db_max: float = 0.0) -> list[str]:
        """Enregistre les ``seconds`` dernières secondes en WAV et/ou PNG. Retourne les chemins créés."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        seconds = min(max(float(seconds), 0.1), self.buffer_seconds)
        stamp = time.strftime("c14_%Y%m%d_%H%M%S")
        end = self.audio.written
        start, samples = self.audio.read(end - int(self.rate * seconds), end)
        if len(samples) == 0:
            raise ValueError("aucun son capturé pour l'instant")
        files = []
        if wav:
            p = directory / f"{stamp}.wav"
            export.write_wav(p, samples, self.rate)
            files.append(str(p))
        if png:
            self.process()
            hop = self.spectro.hop
            _, rows = self.spectro.frames.read(math.ceil(start / hop), self.spectro.frames.written)
            if len(rows):
                freqs = self.spectro.freqs
                top = len(freqs) if fmax is None else int(np.searchsorted(freqs, fmax, side="right"))
                img = analysis.db_to_u8(rows[:, :max(top, 1)], db_min, db_max).T[::-1]  # aigus en haut
                p = directory / f"{stamp}.png"
                export.write_png(p, export.colormap(img))
                files.append(str(p))
        return files
