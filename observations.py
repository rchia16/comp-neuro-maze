"""Modality-neutral sensory observations, independent of an auditory renderer.

The default mapping compresses and mixes capped body-relative range channels.
These are dimensionless synthetic sensor features, NOT audio or neural signals.
The decoder knows the mapping by construction and is only a sanity check.
"""
import numpy as np

# Orthonormal, fixed linear mixture (norm-preserving, known inverse).
MIX = np.array([[1., 1., 1.], [1., 0., -1.], [1., -2., 1.]])
MIX /= np.linalg.norm(MIX, axis=1, keepdims=True)


def encode(ranges, cap=8., mapping='mixed_log'):
    d = np.clip(np.asarray(ranges, dtype=float), 0., cap)
    if mapping == 'mixed_log':
        return np.log1p(d) / np.log1p(cap) @ MIX.T
    if mapping == 'mixed_linear':
        # Alternative observation rule, not automatically invariant to remapping.
        return (d / cap) @ MIX.T
    raise ValueError(f'Unknown synthetic mapping: {mapping}')


def inverse(features, cap=8., mapping='mixed_log'):
    q = np.asarray(features, dtype=float) @ MIX
    q = np.clip(q, 0., 1.)
    if mapping == 'mixed_log':
        return np.expm1(q * np.log1p(cap))
    if mapping == 'mixed_linear':
        return q * cap
    raise ValueError(f'Unknown synthetic mapping: {mapping}')
