"""A causal empirical RESET reference for one physically identified acquisition stream.

Supply only completed scans on the same voltage grid. The caller starts a
new object for each device, gate or acquisition session. A missing ID
breaks the recent history. No predicted scan is fed back implicitly.
"""
from collections import deque
import numpy as np


class ObservedResetHistory:
    def __init__(self, voltage, window=5):
        self.v = np.asarray(voltage, dtype=float).copy()
        if self.v.ndim != 1 or not np.all(np.isfinite(self.v)) or len(self.v) < 3:
            raise ValueError('a finite full RESET waveform is required')
        if not isinstance(window, int) or window < 1:
            raise ValueError('window must be a positive integer')
        self._scans = deque(maxlen=window)
        self._last = None

    def update(self, cycle, voltage, current_a):
        if not isinstance(cycle, (int, np.integer)) or cycle < 1:
            raise ValueError('invalid acquisition ID')
        if self._last is not None and cycle <= self._last:
            raise ValueError('ordered unique acquisition IDs are required')
        cur = np.abs(np.asarray(current_a, dtype=float))
        if (not np.array_equal(self.v, voltage) or cur.shape != self.v.shape
                or not np.all(np.isfinite(cur))):
            raise ValueError('a complete measured current on the same grid is required')
        if self._last is not None and cycle != self._last + 1:
            self._scans.clear()
        self._scans.append(cur)
        self._last = int(cycle)

    def predict(self, cycle, entry_a=None, entry_v=.15):
        """Return samples and central 70% quantiles in A. With an entry, score only its suffix."""
        if self._last is None or cycle != self._last + 1:
            raise ValueError('no immediately preceding observation')
        x = np.abs(self.v)
        k = int(np.argmin(abs(x[:x.argmax()+1]-entry_v)))
        y = np.stack(self._scans)
        if entry_a is not None:
            if not np.isfinite(entry_a) or entry_a <= 0 or k == 0:
                raise ValueError('invalid absolute RESET entry read')
            # Weight nearby entry currents twice, without any look-ahead.
            distance = np.abs(np.log(np.maximum(y[:,k],1e-18)/entry_a))
            count = (len(y)+1)//2
            y = np.vstack((y,y[np.argsort(distance,kind='stable')[:count]]))
        start = k+1 if entry_a is not None else 0
        y = y[:,start:]
        return dict(n_history=len(self._scans), start_index=start,
                    current_draws_a=y, quantiles_a=10**np.quantile(
                        np.log10(np.maximum(y,1e-18)),[.15,.5,.85],axis=0))
