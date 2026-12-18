"""The detector: a system-wide setting of a design (its size, pixels, spectral
responsivity and color filters), used by the image simulation (imagesim.simulate) and
by the field maps of other analyses (polarization.field_maps over the detector, band
averages weighted by its responsivity).

The detector is centered on the image of field (0, 0) on the image surface; its columns
run along the image surface's local x, its rows along y."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CHANNELS = ("mono", "R", "G", "B")


@dataclass
class Detector:
    name: str = ""
    columns: int = 640
    rows: int = 480
    pixel_um: float = 10.0
    # spectral responsivity: {"mono" or "R", "G", "B": (wavelengths [um], values)}
    channels: dict = field(default_factory=dict)
    cfa: str = None  # a Bayer pattern (imagesim.CFA_PATTERNS) or None
    path: str = ""  # the sensor file it was loaded from

    def __post_init__(self):
        self.columns, self.rows = int(self.columns), int(self.rows)
        self.pixel_um = float(self.pixel_um)
        if self.columns < 1 or self.rows < 1 or not self.pixel_um > 0:
            raise ValueError("the detector needs at least one pixel of positive size")
        self.channels = {k: (np.asarray(v[0], float), np.asarray(v[1], float))
                         for k, v in (self.channels or {}).items()}

    def half_size_mm(self):
        """Half width and half height [mm]."""
        p = self.pixel_um * 1e-3
        return self.columns * p / 2.0, self.rows * p / 2.0

    @property
    def color(self):
        return "R" in self.channels

    def responsivity(self):
        """(wavelengths [um], values) of the detector as one channel (mono, or the sum
        of R, G and B), or None for a flat responsivity."""
        ch = self.channels
        if "mono" in ch:
            return ch["mono"]
        if "R" in ch:
            wl = np.unique(np.concatenate([ch[c][0] for c in "RGB"]))
            return wl, sum(np.interp(wl, *ch[c], left=0.0, right=0.0) for c in "RGB")
        return None

    def describe(self):
        """One line: name, pixels, pixel size, responsivity, Bayer pattern."""
        parts = [self.name] if self.name else []
        parts.append(f"{self.columns} × {self.rows}")
        parts.append(f"{self.pixel_um:g} µm")
        hw, hh = self.half_size_mm()
        parts.append(f"{2 * hw:.4g} × {2 * hh:.4g} mm")
        if self.channels:
            wl = next(iter(self.channels.values()))[0]
            kind = "R, G, B" if self.color else "mono"
            parts.append(f"{kind} {wl[0]:.3g}–{wl[-1]:.3g} µm")
        else:
            parts.append("flat responsivity")
        if self.cfa:
            parts.append(f"Bayer {self.cfa}")
        return ", ".join(parts)

    def with_sensor(self, sen, path=""):
        """This detector updated from imagesim.load_sensor's result (values the sensor
        file leaves out are kept, except its responsivity and Bayer pattern)."""
        return Detector(sen.get("name") or self.name, sen.get("columns") or self.columns,
                        sen.get("rows") or self.rows, sen.get("pixel_um") or self.pixel_um,
                        dict(sen.get("channels") or {}), sen.get("cfa"), str(path))

    def to_dict(self):
        return {"name": self.name, "columns": self.columns, "rows": self.rows,
                "pixel_um": self.pixel_um, "cfa": self.cfa, "path": self.path,
                "channels": {k: [np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()]
                             for k, v in self.channels.items()}}

    @classmethod
    def from_dict(cls, d):
        if not d:
            return cls()
        d = dict(d)
        return cls(d.get("name", ""), d.get("columns", 640), d.get("rows", 480),
                   d.get("pixel_um", 10.0), d.get("channels") or {}, d.get("cfa"),
                   d.get("path", ""))
