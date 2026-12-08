"""Tampon circulaire en mémoire, de taille fixe : la mémoire utilisée ne grossit jamais."""
import threading

import numpy as np


class RingBuffer:
    """Tampon circulaire 2D indexé par position absolue.

    La position absolue d'une ligne est son rang depuis la création du tampon
    (0 pour la première ligne jamais écrite). Seules les ``capacity`` dernières
    lignes restent disponibles ; les plus anciennes sont écrasées.
    """

    def __init__(self, capacity: int, width: int, dtype=np.float32) -> None:
        if capacity <= 0 or width <= 0:
            raise ValueError("capacity et width doivent être > 0")
        self.capacity = int(capacity)
        self.width = int(width)
        self._buf = np.zeros((self.capacity, self.width), dtype=dtype)
        self._written = 0
        self._lock = threading.Lock()

    @property
    def written(self) -> int:
        """Nombre total de lignes écrites depuis la création (position de la prochaine ligne)."""
        return self._written

    @property
    def oldest(self) -> int:
        """Position absolue de la plus ancienne ligne encore disponible."""
        return max(0, self._written - self.capacity)

    def write(self, rows) -> None:
        """Ajoute des lignes (tableau de forme (n, width))."""
        rows = np.asarray(rows, dtype=self._buf.dtype)
        if rows.ndim != 2 or rows.shape[1] != self.width:
            raise ValueError(f"forme attendue (n, {self.width}), reçu {rows.shape}")
        n = len(rows)
        if n == 0:
            return
        with self._lock:
            start = self._written
            if n > self.capacity:
                # Seule la fin du bloc tient dans le tampon.
                start += n - self.capacity
                rows = rows[-self.capacity:]
            m = len(rows)
            i = start % self.capacity
            first = min(m, self.capacity - i)
            self._buf[i:i + first] = rows[:first]
            if first < m:
                self._buf[:m - first] = rows[first:]
            self._written += n

    def fill(self, n: int, value: float) -> None:
        """Avance de ``n`` positions en les remplissant avec ``value`` (seules les dernières sont stockées)."""
        n = int(n)
        if n <= 0:
            return
        keep = min(n, self.capacity)
        with self._lock:
            self._written += n - keep
        self.write(np.full((keep, self.width), value, dtype=self._buf.dtype))

    def read(self, start: int, stop: int) -> tuple[int, np.ndarray]:
        """Copie des lignes de positions [start, stop).

        ``start`` est ramené à la plus ancienne ligne disponible et ``stop`` à la
        dernière écrite. Retourne ``(start_effectif, lignes)``.
        """
        with self._lock:
            start = max(int(start), self.oldest)
            stop = min(int(stop), self._written)
            if stop <= start:
                return start, np.empty((0, self.width), dtype=self._buf.dtype)
            n = stop - start
            i = start % self.capacity
            first = min(n, self.capacity - i)
            out = np.empty((n, self.width), dtype=self._buf.dtype)
            out[:first] = self._buf[i:i + first]
            if first < n:
                out[first:] = self._buf[:n - first]
            return start, out
