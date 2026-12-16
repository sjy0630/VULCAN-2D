"""Pair screened Origin scans within a single source sheet and gate.

The sheet name is part of the device key: e.g. 图17_322 and 图24_阵列_322
must never be merged.  These IDs establish acquisition order, not timestamps.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import re

import numpy as np


def origin_cycle_number(name: str) -> int:
    """Origin omits @1 on the first scan. Reject malformed or ambiguous IDs."""
    match = re.fullmatch(r"[^@\s]+(?:@([1-9][0-9]*))?", name)
    if not match:
        raise ValueError(f"Invalid Origin curve name: {name!r}")
    return int(match.group(1) or 1)


@dataclass(frozen=True)
class PairedCycles:
    sheet_name: str
    gate_v: float
    ids: tuple
    sets: tuple
    resets: tuple
    missing_set: tuple
    missing_reset: tuple
    positional_mismatches: int

    @property
    def segments(self):
        """Consecutive IDs. Start a fresh state at the beginning of each segment."""
        return tuple(tuple(k for _, k in group)
                     for _, group in groupby(enumerate(self.ids), key=lambda x: x[1] - x[0]))

    def report(self):
        return {
            "sheet": self.sheet_name,
            "gate_V": self.gate_v,
            "n_pairs": len(self.ids),
            "missing_SET_after_screen": self.missing_set,
            "missing_RESET_after_screen": self.missing_reset,
            "legacy_positional_mismatches": self.positional_mismatches,
            "continuous_ranges_inclusive": [[s[0], s[-1]] for s in self.segments],
            "cycle_SET_label_RESET_label": [
                [k, str(s.label), str(r.label)] for k, s, r in zip(self.ids, self.sets, self.resets)
            ],
        }


def pair_origin_cycles(index, sheet: int, gate: float, cohort) -> PairedCycles:
    """Join the SET and RESET retained by refit_iv41.load_cohort on Origin ID."""
    if not 1 <= sheet <= len(index["names"]):
        raise ValueError(f"Invalid Origin sheet number {sheet}")
    name = index["names"][sheet - 1]
    if re.search(r"(?:fig(?:ure)?|图)[\s._-]*2[\s._-]*c", name, re.I):
        raise ValueError("Fig. 2c was independently selected by branch and cannot be paired")
    metadata = {}
    for row in index["curves"][1:]:
        if row[13] != name:
            continue
        # A graph reproduced on multiple slides can change color but not source.
        label = str(row[4])
        source = (float(row[5]), row[6], row[7], row[8], row[9])
        if metadata.setdefault(label, source) != source:
            raise ValueError(f"Conflicting Origin metadata in {name}/{label}")

    def keyed(phase, polarity):
        keyed_rows = {}
        for scan in cohort[phase]:
            label = str(scan.label)
            if label not in metadata or metadata[label][:2] != (gate, polarity):
                raise ValueError(f"Invalid {phase} source in {name}/{label} at {gate} V")
            cycle = origin_cycle_number(metadata[label][2])
            if cycle in keyed_rows:
                raise ValueError(f"Duplicate {phase} in {name} at {gate} V, cycle {cycle}")
            keyed_rows[cycle] = scan
        return keyed_rows

    s, r = keyed("SET", "正"), keyed("RESET", "负")
    ids = tuple(sorted(s.keys() & r.keys()))
    if not ids:
        raise ValueError(f"No same-cycle SET and RESET in {name} at {gate} V")
    return PairedCycles(
        name, gate, ids, tuple(s[k] for k in ids), tuple(r[k] for k in ids),
        tuple(sorted(r.keys() - s.keys())), tuple(sorted(s.keys() - r.keys())),
        sum(a != b for a, b in zip(s, r)),
    )


def scoring_mask(rows, phase):
    """Unclamped SET above +0.55 V or RESET above 0.05 V in magnitude."""
    if phase not in ("SET", "RESET"):
        raise ValueError(phase)
    voltage = np.stack([s.voltage for s in rows])
    use = np.stack([s.masks["use_unclamped"] for s in rows]).astype(bool)
    return use & ((voltage > 0.55) if phase == "SET" else (np.abs(voltage) > 0.05))


def log_current(current):
    return np.log10(np.maximum(np.abs(current), 1e-18))


def rmse(pred, meas, mask):
    if not mask.any():
        raise ValueError("No points to score")
    err = log_current(pred[mask]) - log_current(meas[mask])
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite current at a scored point")
    return float(np.sqrt(np.mean(err ** 2)))


def interval_metrics(measured, lower, upper, mask):
    """Score unmodified marginal p15–p85 bands for |I| in log-current space."""
    y, lo, hi = (a[mask] for a in np.broadcast_arrays(np.abs(measured), lower, upper))
    if not y.size or not all(np.isfinite(a).all() for a in (y, lo, hi)):
        raise ValueError("No points or nonfinite current in interval scoring")
    if np.any(lo < 0) or np.any(lo > hi):
        raise ValueError("Invalid p15–p85 interval for current magnitude")
    hits = int(np.count_nonzero((lo <= y) & (y <= hi)))
    y, lo, hi = map(log_current, (y, lo, hi))
    width = hi - lo
    penalty = (2 / 0.30) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {
        "points": int(y.size),
        "hits": hits,
        "coverage_pct": 100.0 * hits / y.size,
        "mean_width_decade": float(np.mean(width)),
        "interval_score_decade": float(np.mean(width + penalty)),
    }
