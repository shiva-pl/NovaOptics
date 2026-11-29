"""Off-axis mirrors without coordinate breaks: an off-axis paraboloid section followed by
a fold mirror, placed as objects along the beam axis.

    python examples/off_axis_mirrors.py      -> examples/output/off_axis_mirrors.png

The paraboloid's parent axis is decentered 30 mm below the beam: the folded axis runs
from where the beam hits the mirror through the parent focus, so the image sits at the
focal distance along the reflected beam and perpendicular to it.  A flat fold mirror
tilted 20 degrees sends the beam sideways; distances stay positive after each mirror.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from novaoptics.engine import Builder, Spec, analysis, rs  # noqa: E402
from novaoptics.engine.plots import draw_system  # noqa: E402

f, h = 200.0, 30.0  # parent focal length, off-axis distance
b = Builder()
b.stop(t=50.0, label="aperture")
k = b.pose(dy=-h, label="OAP placement")
b.mirror(c=-1 / (2 * f), k=-1.0, t=0.0, label="OAP")
b.fold(k, t=120.0)  # along the reflected beam to the fold mirror
k2 = b.pose(tx=20.0, label="fold placement")
b.mirror(c=0.0, t=0.0, label="fold")
b.fold(k2, t=f + h * h / (4 * f) - 120.0)  # the rest of the focal distance
b.image()
system, params = b.build()
spec = Spec(epd=25.0, fields=((0.0, 0.0), (0.0, 0.1)), wavelengths=(0.55,), wl_weights=(1.0,))

sp = analysis.spot_diagram(params, system, spec, (0.0, 0.0))
r = rs.psf(params, system, spec, 0.55)
print(f"on axis: RMS spot {sp['rms_um']:.2e} um, Rayleigh-Sommerfeld Strehl "
      f"{r.profile()[1][0]:.4f}")
sp1 = analysis.spot_diagram(params, system, spec, (0.0, 0.1))
print(f"0.1 deg field: RMS spot {sp1['rms_um']:.2f} um (off-axis coma of the section)")

fig, ax = plt.subplots(figsize=(8, 5))
draw_system(ax, params, system, spec, title="off-axis paraboloid + fold mirror")
out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)
fig.savefig(out / "off_axis_mirrors.png", dpi=120, bbox_inches="tight")
print("wrote", out / "off_axis_mirrors.png")
