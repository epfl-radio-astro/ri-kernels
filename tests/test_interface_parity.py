"""Each compiled operator and its pure JAX reference must offer one interface.

A parameter added to, or changed in, only one of a pair fails here. The calls
are only traced to their output shapes, so no FFI library is needed. Whether an
option has the same effect in both is for the value comparisons in
``test_rfi_vis_op.py`` and ``test_rfi_analytic_vis_op.py``.
"""
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import DEFAULT_SHAPE, PRECISIONS, make_analytic_inputs, make_baselines, make_signal
from ri_kernels.jax_api import RFIAnalyticVisOp, RFIAnalyticVisOpRef, RFIVisOp, RFIVisOpRef

PAIRS = [(RFIVisOp, RFIVisOpRef), (RFIAnalyticVisOp, RFIAnalyticVisOpRef)]

# Defaults that differ on purpose, as (compiled, reference). The reference
# ignores scratch_mb.
DEFAULT_EXCEPTIONS = {(RFIAnalyticVisOp, "eval", "scratch_mb"): (256, None)}


@pytest.mark.parametrize("method", ["__init__", "eval"])
@pytest.mark.parametrize("op,ref", PAIRS, ids=lambda c: c.__name__)
def test_signatures_match(op, ref, method):
    """Names, order, kinds and defaults of the parameters."""
    compiled, reference = (list(inspect.signature(getattr(c, method)).parameters.values()) for c in (op, ref))

    assert [(p.name, p.kind) for p in compiled] == [(p.name, p.kind) for p in reference]
    differing = {(op, method, p.name): (p.default, q.default)
                 for p, q in zip(compiled, reference) if p.default != q.default}
    allowed = {key: value for key, value in DEFAULT_EXCEPTIONS.items() if key[:2] == (op, method)}
    assert differing == allowed


def assert_both_accept(op, ref, n_ant, a1, a2, args, options, shape, dtype):
    for cls in (op, ref):
        out = jax.eval_shape(lambda: cls(n_ant, a1, a2).eval(*args, **options))
        assert (out.shape, out.dtype) == (shape, dtype), cls.__name__


@pytest.mark.parametrize("precision", PRECISIONS, ids=["f32", "f64"])
@pytest.mark.parametrize("case", ["jax", "numpy", "int64-baselines", "no-baselines"])
def test_vis_ops_accept_the_same_inputs(case, precision):
    n_ant, n_freq, n_time = DEFAULT_SHAPE[:3]
    a1, a2 = make_baselines(n_ant)
    args = make_signal(DEFAULT_SHAPE, precision)
    if case == "numpy":
        a1, a2, args = np.asarray(a1), np.asarray(a2), [np.asarray(x) for x in args]
    elif case == "int64-baselines":
        a1, a2 = a1.astype(jnp.int64), a2.astype(jnp.int64)
    elif case == "no-baselines":
        a1, a2 = a1[:0], a2[:0]

    assert_both_accept(RFIVisOp, RFIVisOpRef, n_ant, a1, a2, args, {},
                       (len(a1), n_freq, n_time), precision.complex)


N_ANT, N_RFI, N_FREQ, N_TIME = 5, 2, 3, 6  # make_analytic_inputs' defaults
TIME_MASK, FREQ_MASK = np.ones((N_RFI, N_TIME), bool), np.ones((N_RFI, N_FREQ), bool)

# Every option of eval() appears here; test_every_option_is_exercised holds
# the table to that.
OPTIONS = {
    "defaults": {},
    "series": dict(segments=4, terms=16, cubic_terms=0),
    "numpy-integers": dict(segments=np.int64(2), terms=np.int64(6), cubic_terms=np.int64(3)),
    "scratch": dict(scratch_mb=1),
    "time-mask": dict(time_mask=TIME_MASK),
    "freq-mask": dict(freq_mask=FREQ_MASK),
    "shared-freq-mask": dict(freq_mask=FREQ_MASK[0]),
    "both-masks": dict(time_mask=TIME_MASK, freq_mask=FREQ_MASK),
    "jax-masks": dict(time_mask=jnp.asarray(TIME_MASK), freq_mask=jnp.asarray(FREQ_MASK)),
}


def test_every_option_is_exercised():
    accepted = {p.name for cls in (RFIAnalyticVisOp, RFIAnalyticVisOpRef)
                for p in inspect.signature(cls.eval).parameters.values() if p.kind is p.KEYWORD_ONLY}
    assert set().union(*OPTIONS.values()) == accepted


@pytest.mark.parametrize("precision", PRECISIONS, ids=["f32", "f64"])
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_analytic_ops_accept_the_same_options(options, precision):
    args = make_analytic_inputs(precision.real, precision.complex)
    a1, a2 = make_baselines(N_ANT)

    assert_both_accept(RFIAnalyticVisOp, RFIAnalyticVisOpRef, N_ANT, a1, a2, args, options,
                       (len(a1), N_FREQ, N_TIME), precision.complex)


@pytest.mark.parametrize("precision", PRECISIONS, ids=["f32", "f64"])
@pytest.mark.parametrize("case", ["numpy", "python-int-time", "delay-only", "no-baselines"])
def test_analytic_ops_accept_the_same_inputs(case, precision):
    args = make_analytic_inputs(precision.real, precision.complex, n_path=1 if case == "delay-only" else 4)
    a1, a2 = make_baselines(N_ANT)
    if case == "numpy":
        a1, a2, args = np.asarray(a1), np.asarray(a2), [np.asarray(x) for x in args]
    elif case == "python-int-time":
        args[8] = 2.0
    elif case == "no-baselines":
        a1, a2 = a1[:0], a2[:0]

    assert_both_accept(RFIAnalyticVisOp, RFIAnalyticVisOpRef, N_ANT, a1, a2, args, {},
                       (len(a1), N_FREQ, N_TIME), precision.complex)
