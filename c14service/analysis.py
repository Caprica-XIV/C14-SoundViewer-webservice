"""Traitement du signal : spectrogramme (FFT glissante, fréquence linéaire), enveloppe, niveaux."""
import functools
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .ring import RingBuffer

DB_FLOOR = -200.0   # valeur plancher (dBFS) : silence numérique
_EPS = 1e-10        # évite log10(0)


def to_dbfs(amplitude):
    """Amplitude linéaire -> dBFS (1.0 = 0 dBFS)."""
    return 20.0 * np.log10(np.maximum(amplitude, _EPS))


class Spectrogram:
    """Spectrogramme calculé au fil de l'eau à partir d'un tampon audio.

    La trame d'indice ``k`` couvre les échantillons ``[k*hop, k*hop + n_fft)``.
    Les trames sont stockées en dBFS (un sinus pleine échelle donne ~0 dBFS)
    dans un tampon circulaire : la trame ``k`` est à la position absolue ``k``.
    """

    def __init__(self, rate: int, n_fft: int = 2048, hop: int = 512, capacity_frames: int = 4096) -> None:
        if n_fft < 16 or hop < 1:
            raise ValueError("n_fft >= 16 et hop >= 1 requis")
        self.rate = int(rate)
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        k = np.arange(self.n_fft)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * k / self.n_fft)).astype(np.float32)  # Hann périodique
        self._scale = 2.0 / float(self.window.sum())
        self.freqs = np.fft.rfftfreq(self.n_fft, 1.0 / self.rate)
        self.frames = RingBuffer(capacity_frames, len(self.freqs))
        self._next = 0  # indice de la prochaine trame à calculer

    @property
    def frame_rate(self) -> float:
        """Nombre de trames par seconde."""
        return self.rate / self.hop

    def process(self, audio: RingBuffer, batch: int = 256) -> int:
        """Calcule toutes les trames dont les échantillons sont disponibles. Retourne le nombre de trames ajoutées."""
        added = 0
        while True:
            last = (audio.written - self.n_fft) // self.hop  # dernière trame calculable
            if last < self._next:
                return added
            # Si le calcul a pris trop de retard, les échantillons ont été écrasés :
            # on remplit les trames perdues avec le plancher pour garder l'indexation.
            first_avail = math.ceil(audio.oldest / self.hop)
            if self._next < first_avail:
                lost = first_avail - self._next
                self.frames.fill(lost, DB_FLOOR)
                self._next = first_avail
                added += lost
                continue
            k0 = self._next
            k1 = min(last + 1, k0 + batch)
            _, samples = audio.read(k0 * self.hop, (k1 - 1) * self.hop + self.n_fft)
            mono = samples.mean(axis=1, dtype=np.float32)
            segs = sliding_window_view(mono, self.n_fft)[::self.hop]
            spec = np.abs(np.fft.rfft(segs * self.window, axis=1)) * self._scale
            self.frames.write(to_dbfs(spec).astype(np.float32))
            self._next = k1
            added += k1 - k0


LOG_FMIN = 50.0   # Hz : borne basse de l'échelle logarithmique (en dessous, rien d'utile et log(0) impossible)
SCALES = ("linear", "log")


def reduce_bins(db_rows: np.ndarray, freqs: np.ndarray, n_out: int, fmin: float, fmax: float,
                scale: str = "linear") -> np.ndarray:
    """Réduit chaque trame à ``n_out`` bandes de fréquence entre fmin et fmax.

    ``linear`` : bandes de même largeur en Hz (les motifs gardent leurs proportions) ;
    ``log`` : bandes de même largeur en octaves (graves détaillés, proche de l'oreille).
    Chaque bande garde le maximum de ses composantes (un pic étroit reste visible).
    Retourne un tableau (n_trames, n_out), basses fréquences en premier.
    """
    n_out = max(1, int(n_out))
    if scale == "log":
        return _reduce_bins_log(db_rows, freqs, n_out, fmin, fmax)
    sel = np.nonzero((freqs >= fmin) & (freqs <= fmax))[0]
    if len(sel) == 0:
        return np.full((len(db_rows), n_out), DB_FLOOR, dtype=np.float32)
    lo, hi = int(sel[0]), int(sel[-1]) + 1
    if len(db_rows) == 0:
        return np.empty((0, n_out), dtype=np.float32)
    edges = np.floor(np.linspace(lo, hi, n_out + 1)[:-1]).astype(np.intp)
    edges = np.minimum(edges, hi - 1) - lo
    return np.maximum.reduceat(db_rows[:, lo:hi], edges, axis=1).astype(np.float32)


def log_band_edges(fmin: float, fmax: float, n_out: int) -> np.ndarray:
    """Limites (Hz) des ``n_out`` bandes logarithmiques, ``n_out + 1`` valeurs croissantes."""
    lo = max(float(fmin), LOG_FMIN)
    hi = max(float(fmax), lo * 1.01)
    return np.geomspace(lo, hi, n_out + 1)


@functools.lru_cache(maxsize=32)
def _log_index(fmin: float, fmax: float, n_out: int, df: float, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Composantes FFT de chaque bande log : (indices concaténés, début de chaque bande dans ces indices).

    Une bande prend les composantes dont la fréquence est dans [bord bas, bord haut) ; si elle n'en
    contient aucune (bande plus étroite que la résolution FFT, dans les graves), elle prend la
    composante la plus proche de son centre géométrique : pas de trou, pas de décalage.
    """
    e = log_band_edges(fmin, fmax, n_out)
    lo = np.ceil(e[:-1] / df).astype(np.intp)
    hi = np.ceil(e[1:] / df).astype(np.intp)
    center = np.round(np.sqrt(e[:-1] * e[1:]) / df).astype(np.intp)
    empty = hi <= lo
    starts = np.clip(np.where(empty, center, lo), 0, n_bins - 1)
    ends = np.clip(np.where(empty, starts + 1, hi), starts + 1, n_bins)
    index = np.concatenate([np.arange(s, t) for s, t in zip(starts, ends)])
    offsets = np.concatenate([[0], np.cumsum(ends - starts)[:-1]]).astype(np.intp)
    return index, offsets


def _reduce_bins_log(db_rows: np.ndarray, freqs: np.ndarray, n_out: int, fmin: float, fmax: float) -> np.ndarray:
    if len(db_rows) == 0:
        return np.empty((0, n_out), dtype=np.float32)
    index, offsets = _log_index(float(fmin), float(fmax), n_out, float(freqs[1] - freqs[0]), len(freqs))
    return np.maximum.reduceat(db_rows[:, index], offsets, axis=1).astype(np.float32)


def db_to_u8(db: np.ndarray, db_min: float, db_max: float) -> np.ndarray:
    """Convertit des dB en niveaux 0-255 (db_min -> 0, db_max -> 255)."""
    span = max(float(db_max) - float(db_min), 1e-6)
    return (np.clip((db - db_min) / span, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def envelope(mono: np.ndarray, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Enveloppe min/max du signal sur ``n_points`` intervalles égaux."""
    n = len(mono)
    if n == 0 or n_points <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    n_points = min(int(n_points), n)
    edges = np.linspace(0, n, n_points + 1)[:-1].astype(np.intp)
    return np.minimum.reduceat(mono, edges), np.maximum.reduceat(mono, edges)


def levels(samples: np.ndarray) -> tuple[float, float]:
    """Crête et RMS (dBFS) d'un bloc d'échantillons, tous canaux confondus."""
    if samples.size == 0:
        return DB_FLOOR, DB_FLOOR
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return float(to_dbfs(peak)), float(to_dbfs(rms))
