"""Optional later sensory-augmentation adapter. Not used in the primary spatial benchmark; not calibrated audio or HRTF."""
import numpy as np

def rates(ranges, minimum=2., span=8., decay=.7):
    return minimum + span*np.exp(-np.asarray(ranges)/decay)

def inverse_rate(rate, minimum=2., span=8., decay=.7, cap=8.):
    # Saturating inverse avoids numerical failure with noisy rates. Censoring is
    # part of the evaluation; near cap the compressed mapping is ill-conditioned.
    ratio=np.clip((np.asarray(rate)-minimum)/span,np.exp(-cap/decay),1.)
    return np.clip(-decay*np.log(ratio),0.,cap)
