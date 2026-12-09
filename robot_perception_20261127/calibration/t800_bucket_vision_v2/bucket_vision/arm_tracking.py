"""Bounded position-bias correction for unloaded arm smoke tests, no IO."""
import numpy as np


def corrected_target(nominal, commanded, measured):
    vectors=[np.asarray(v,float) for v in (nominal,commanded,measured)]
    if any(v.shape!=(43,) or not np.isfinite(v).all() for v in vectors):
        raise ValueError('Need finite 43-joint vectors')
    nominal,commanded,measured=vectors
    if np.max(np.abs(nominal[13:20]-measured[13:20]))>.03:
        raise ValueError('Tracking error too large for small bias correction')
    out=nominal.copy()
    step=np.clip(.5*(nominal[13:20]-measured[13:20]),-.006,.006)
    bias=np.clip(commanded[13:20]-nominal[13:20]+step,-.015,.015)
    out[13:20]+=bias
    return out.tolist()
