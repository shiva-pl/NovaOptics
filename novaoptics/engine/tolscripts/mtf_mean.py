"""Mean diffraction MTF at 30 cycles/mm over the fields (sagittal and tangential).

A tolerancing criterion script defines criterion(ev) -> float, where `ev` is one
perturbed (and refocused) design: engine.tolerance.Evaluation, with params / problem /
spec / system and the helpers rms_opd(), rms_spot(), merit() and
mtf(freq, field=0, config=0, wavelength=None, direction="mean").  NAME, UNIT and
HIGHER_IS_BETTER describe the criterion in reports and charts.  Copy this file and
change FREQ (or the whole criterion) for your own.
"""

NAME = "MTF at 30 c/mm"
UNIT = ""
HIGHER_IS_BETTER = True
FREQ = 30.0  # cycles/mm


def criterion(ev):
    n = len(ev.spec.fields)
    return sum(ev.mtf(FREQ, field=f) for f in range(n)) / n
