"""Tests for :class:`ri_kernels.jax_api.RFIAnalyticVisOpRef`, the reference the
:class:`RFIAnalyticVisOp` tests check against.

The reference needs no FFI library. Its closed form is checked against brute
force quadrature of the same integral, and the derivatives JAX forms for it
against central differences.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from helpers import (
    ANALYTIC_SHAPES as SHAPES,
    assert_analytic_close as assert_close,
    make_analytic_baselines as make_baselines,
    make_analytic_inputs as make_inputs,
    upcast,
)
from ri_kernels.jax_api import RFIAnalyticVisOpRef


def quadrature(amp, phase, delay, w_freq, start_freq, g_time, start_time, dnu_mhz, int_time,
               freq_mhz, a1, a2, *, cubic=True, pieces=64, nodes=16):
    """The visibilities by brute force, in float64.

    Each cell is split into ``pieces`` equal parts of x = 2*tau/int_time in
    [-1, 1], each with ``nodes`` Gauss-Legendre nodes. There, the signal is
    interpolated from its tables and the pair's product is averaged against
    the delay phase. The delay holds derivatives in us/s^k, so the path is
    ``sum_k delay[k] tau**k / k!`` through the cubic, or the quadratic without
    ``cubic``; its constant enters only through the fine channel's offset,
    since phase already holds its share at the channel centre.
    """
    amp, phase, delay, w_freq, g_time, dnu_mhz, freq_mhz = (
        np.asarray(x, np.complex128 if np.iscomplexobj(x) else np.float64)
        for x in (amp, phase, delay, w_freq, g_time, dnu_mhz, freq_mhz)
    )
    start_freq, start_time, a1, a2 = map(np.asarray, (start_freq, start_time, a1, a2))
    nodes, weights = np.polynomial.legendre.leggauss(nodes)
    centres = -1 + (2 * np.arange(pieces) + 1) / pieces
    x = (centres[:, None] + nodes / pieces).ravel()
    weights = np.tile(weights, pieces) / (2 * pieces)  # the mean over [-1, 1]
    tau = x * float(int_time) / 2
    n_freq, n_time = amp.shape[2], amp.shape[3]
    n_sf, n_st = w_freq.shape[1], g_time.shape[1]
    orders = min(delay.shape[-1], 4 if cubic else 3)
    vis = np.zeros((len(a1), n_freq, n_time), np.complex128)
    for t in range(n_time):
        # The time basis of each stencil cell at the nodes: (n_st, n_x).
        basis = g_time[t] @ np.power.outer(x, np.arange(g_time.shape[2])).T
        d = delay[:, :, t]
        path = sum(d[..., k, None] * tau**k / math.factorial(k) for k in range(1, orders))
        for f in range(n_freq):
            for u, offset in enumerate(dnu_mhz):
                # (n_ant, n_rfi, n_x)
                signal = sum(
                    w_freq[f, k, u] * basis[l] * amp[:, :, start_freq[f] + k, start_time[t] + l, None]
                    for k in range(n_sf) for l in range(n_st)
                )
                angle = phase[:, :, f, t, None] + 2 * np.pi * (offset * d[..., 0, None]
                                                               + (freq_mhz[f] + offset) * path)
                signal = signal * np.exp(1j * angle)
                for b, (p, q) in enumerate(zip(a1, a2)):
                    vis[b, f, t] += np.einsum("rx,rx,x->", signal[p], signal[q].conj(),
                                              weights) / len(dnu_mhz)
    return vis


def reference(args, a1, a2, **options):
    """The reference's visibilities for float64 inputs."""
    return RFIAnalyticVisOpRef(args[0].shape[0], a1, a2).eval(*args, **options)


def regime_inputs(real, complex_, a, b, c, **shape):
    """One baseline of one cell row, with these winding, curvature and cubic angles."""
    shape = dict(dict(n_ant=2, n_rfi=1, n_freq=1, n_time=3, n_int_f=1), **shape)
    args = make_inputs(real, complex_, **shape)
    nu = float(args[-1][0])
    delay = jnp.zeros_like(args[2])
    for k, value in enumerate((a / (2 * np.pi * nu), b / (np.pi * nu), c / (np.pi / 3 * nu)), 1):
        delay = delay.at[0, 0, :, k].set(value)
    args[2] = delay
    return args


CONSERVATIVE = dict(segments=4, terms=16, cubic_terms=3)


@pytest.mark.parametrize("options", [{}, CONSERVATIVE], ids=["default", "conservative"])
@pytest.mark.parametrize("shape", SHAPES.keys())
def test_matches_quadrature(shape, options):
    args = make_inputs(jnp.float64, jnp.complex128, **SHAPES[shape])
    a1, a2 = make_baselines(args[0].shape[0], shuffle=True)

    value = reference(args, a1, a2, **options)

    assert value.shape == (len(a1),) + args[0].shape[2:4]
    assert_close(value, quadrature(*args, a1, a2), jnp.float64)


@pytest.mark.parametrize("a,b,c", [
    (0., 0., 0.), (0.3, 0.01, 0.), (20.9, 0.5, .002), (21.1, -.5, -.002), (10000., .2, .002),
    (0., 4., .02), (0., -4., -.02), (10., 4., .01), (1., 4., 0.), (0., 40., .02), (0., -40., .02),
    (0., np.pi / 2 * 2.4999**2, 0.), (0., np.pi / 2 * 2.5001**2, 0.),
])
def test_phase_regimes_match_quadrature(a, b, c):
    """Each side of the moments' branch points, with enough pieces that the
    series truncations sit below the tolerance; the large winding needs
    enough quadrature pieces to resolve its fringes."""
    args = regime_inputs(jnp.float64, jnp.complex128, a, b, c)
    a1, a2 = jnp.array([0], jnp.int32), jnp.array([1], jnp.int32)

    value = reference(args, a1, a2, segments=8, terms=16, cubic_terms=3)

    assert_close(value, quadrature(*args, a1, a2, pieces=4096), jnp.float64)


def test_cubic_terms_zero_drops_the_cubic():
    args = make_inputs(jnp.float64, jnp.complex128, n_ant=2, n_rfi=1, n_freq=1, n_time=3, n_int_f=1)
    args[2] = jnp.zeros_like(args[2]).at[0, :, :, 3].set(.0005)
    a1, a2 = jnp.array([0], jnp.int32), jnp.array([1], jnp.int32)

    full = reference(args, a1, a2, **CONSERVATIVE)
    omitted = reference(args, a1, a2, **{**CONSERVATIVE, "cubic_terms": 0})

    assert_close(full, quadrature(*args, a1, a2), jnp.float64)
    assert_close(omitted, quadrature(*args, a1, a2, cubic=False), jnp.float64)
    assert np.max(np.abs(full - omitted)) > 1e-4


@pytest.mark.parametrize("masks", ["time", "freq", "both", "shared"])
def test_masks_match_quadrature(masks):
    """Each source's own quadrature, kept only in the output cells it is active in."""
    args = make_inputs(jnp.float64, jnp.complex128, n_rfi=3, n_freq=4)
    a1, a2 = make_baselines(args[0].shape[0], shuffle=True)
    time_mask = np.array([[0, 0, 1, 1, 0, 0], [1, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], bool)
    freq_mask = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]], bool)
    options = {
        "time": dict(time_mask=time_mask), "freq": dict(freq_mask=freq_mask),
        "both": dict(time_mask=time_mask, freq_mask=freq_mask), "shared": dict(freq_mask=freq_mask[0]),
    }[masks]
    active = np.ones((3, 4, 6), bool)
    if "time_mask" in options:
        active &= time_mask[:, None, :]
    if "freq_mask" in options:
        active &= np.broadcast_to(options["freq_mask"], (3, 4))[:, :, None]

    value = reference(args, a1, a2, **options)

    expected = sum(
        np.where(active[r], quadrature(*(x[:, r:r + 1] for x in args[:3]), *args[3:], a1, a2), 0)
        for r in range(3)
    )
    assert_close(value, expected, jnp.float64)


def test_hidden_cells_ignore_non_finite_inputs():
    """Placeholders in cells no visible output reads leave no trace, in the
    value or in any gradient."""
    args = make_inputs(jnp.float64, jnp.complex128, n_freq=4)
    a1, a2 = make_baselines(args[0].shape[0])
    ref = RFIAnalyticVisOpRef(args[0].shape[0], a1, a2)
    # Source 0 is visible in the last two cells, whose stencils reach back to
    # cell 3, and source 1 in all but the last channel.
    time_mask = np.ones((2, 6), bool)
    time_mask[0, :4] = False
    freq_mask = np.ones((2, 4), bool)
    freq_mask[1, 3] = False
    clean = args[:3]
    dirty = (clean[0].at[:, 0, :, :3].set(jnp.nan),
             clean[1].at[:, 0, :, :4].set(jnp.nan).at[:, 1, 3].set(jnp.inf),
             clean[2].at[:, 0, :4].set(jnp.nan))

    def run(primals):
        value, pullback = jax.vjp(
            lambda *x: ref.eval(*x, *args[3:], time_mask=time_mask, freq_mask=freq_mask), *primals)
        return value, *pullback(jnp.full_like(value, .7 - .2j))

    for actual, expected in zip(run(dirty), run(clean)):
        assert np.all(np.isfinite(expected))
        np.testing.assert_array_equal(actual, expected)


def test_derivatives_match_finite_differences():
    """The kernel tests take the reference's JAX derivatives as the truth.

    The delay is differentiated in units that move each order's angle by a
    comparable amount, so that one step size suits them all.
    """
    args = make_inputs(jnp.float64, jnp.complex128)
    a1, a2 = make_baselines(args[0].shape[0], shuffle=True)
    ref = RFIAnalyticVisOpRef(args[0].shape[0], a1, a2)
    scales = jnp.asarray([10., 1e-3, 1e-3, 1e-3])

    def fn(amp, phase, delay):
        return ref.eval(amp, phase, delay * scales, *args[3:])

    check_grads(fn, (args[0], args[1], args[2] / scales), order=1, modes=("fwd", "rev"))


@pytest.mark.parametrize("half_width,options,phase_terms", [
    (0, dict(segments=1, terms=1, cubic_terms=0), (.7, 0., 0.)),
    (1, dict(segments=2, terms=6, cubic_terms=3), (20.9, .5, .002)),
    (2, dict(segments=3, terms=16, cubic_terms=3), (0., 12., .02)),
])
def test_preserves_single_precision(half_width, options, phase_terms):
    # The kernel tests deliberately upcast their reference inputs. Exercise
    # the reference itself in single precision with x64 still enabled: turning
    # x64 off hides promotions from integer loop indices and real constants.
    assert jax.config.x64_enabled
    args = regime_inputs(jnp.float32, jnp.complex64, *phase_terms, n_time=5, half_width=half_width)
    ref = RFIAnalyticVisOpRef(2, np.array([0]), np.array([1]))

    @jax.jit
    def run(args, tangent, cotangent):
        fn = lambda amp: ref.eval(amp, *args[1:], **options)
        value, dot = jax.jvp(fn, (args[0],), (tangent,))
        return value, dot, jax.vjp(fn, args[0])[1](cotangent)[0]

    tangent = jnp.full_like(args[0], .3 + .7j)
    cotangent = jnp.full((1, 1, 5), .7 - .2j, jnp.complex64)
    single = run(args, tangent, cotangent)
    double = run([upcast(x) for x in args], upcast(tangent), upcast(cotangent))
    for actual, expected in zip(single, double):
        assert actual.dtype == jnp.complex64
        assert expected.dtype == jnp.complex128
        assert_close(actual, expected, jnp.float32)


def test_constants_have_zero_gradient():
    """eval() stops the gradient on the interval and the tables; the signal,
    the phase and the delay get cotangents."""
    args = make_inputs(jnp.float64, jnp.complex128)
    a1, a2 = make_baselines(args[0].shape[0])
    ref = RFIAnalyticVisOpRef(args[0].shape[0], a1, a2)

    value, pullback = jax.vjp(ref.eval, *args)
    bars = pullback(jnp.ones_like(value))

    for i in [0, 1, 2]:
        assert np.max(np.abs(bars[i])) > 0
    for i in [3, 5, 7, 8, 9]:
        np.testing.assert_array_equal(bars[i], jnp.zeros_like(args[i]))


def test_reversal_is_conjugate_and_autos_are_positive():
    args = make_inputs(jnp.float64, jnp.complex128, n_ant=3)
    a1, a2 = jnp.array([0, 1, 0, 2, 1], jnp.int32), jnp.array([1, 0, 0, 2, 1], jnp.int32)

    value = np.asarray(reference(args, a1, a2))

    assert_close(value[1], value[0].conj(), jnp.float64)
    autos = value[2:]
    np.testing.assert_allclose(autos.imag, 0, atol=1e-10 * np.max(np.abs(autos)))
    assert np.min(autos.real) > 0


def test_empty_baselines():
    args = make_inputs(jnp.float64, jnp.complex128)
    empty = jnp.array([], jnp.int32)
    ref = RFIAnalyticVisOpRef(5, empty, empty)

    value, pullback = jax.vjp(lambda a, d: ref.eval(a, args[1], d, *args[3:]), args[0], args[2])
    amp_bar, delay_bar = pullback(jnp.zeros_like(value))

    assert value.shape == (0, 3, 6)
    np.testing.assert_array_equal(amp_bar, jnp.zeros_like(args[0]))
    np.testing.assert_array_equal(delay_bar, jnp.zeros_like(args[2]))


@pytest.mark.parametrize("n_ant,a1,a2", [
    (5, [0, 1], [1]), (5, [0, 5], [1, 2]), (5, [-1], [0]), (5, [0.], [1.]), (0, [], []),
], ids=["mismatched", "too-large", "negative", "float", "no-antennas"])
def test_bad_baselines(n_ant, a1, a2):
    with pytest.raises(ValueError, match="antenna-index"):
        RFIAnalyticVisOpRef(n_ant, np.asarray(a1), np.asarray(a2))


@pytest.mark.parametrize("options", [dict(segments=0), dict(terms=0), dict(cubic_terms=-1),
                                     dict(terms=2.5), dict(segments=True)])
def test_bad_options(options):
    args = make_inputs(jnp.float64, jnp.complex128)
    a1, a2 = make_baselines(5)

    with pytest.raises(ValueError, match="static integer"):
        RFIAnalyticVisOpRef(5, a1, a2).eval(*args, **options)


@pytest.mark.parametrize("name,axis", [("time_mask", 3), ("freq_mask", 2)])
def test_bad_masks(name, axis):
    args = make_inputs(jnp.float64, jnp.complex128)
    ref = RFIAnalyticVisOpRef(5, *make_baselines(5))

    with pytest.raises(ValueError, match=f"{name} shape"):
        ref.eval(*args, **{name: jnp.ones((1, 1), bool)})
    with pytest.raises(TypeError, match="boolean mask"):
        ref.eval(*args, **{name: jnp.ones((args[0].shape[1], args[0].shape[axis]))})


@pytest.mark.parametrize("slot,value,match", [
    (0, jnp.zeros((5, 2, 3, 6, 1), jnp.complex128), "rank-4 signal"),
    (0, jnp.zeros((4, 2, 3, 6), jnp.complex128), "Expected 5 antennas"),
    (1, jnp.zeros((5, 2, 3, 5)), "phase shape"),
    (2, jnp.zeros((5, 2, 5, 4)), "delay_us shape"),
    (2, jnp.zeros((5, 2, 6, 0)), "delay_us needs"),
    (3, jnp.zeros((2, 3, 2)), "w_freq shape"),
    (4, jnp.zeros(2, jnp.int32), "start_freq shape"),
    (5, jnp.zeros((5, 3, 3)), "g_time shape"),
    (5, jnp.zeros((6, 3, 0)), "g_time needs"),
    (6, jnp.zeros(5, jnp.int32), "start_time shape"),
    (7, jnp.zeros(1), "w_freq shape"),
    (8, jnp.ones(1), "int_time must be a scalar"),
    (9, jnp.zeros(1), "freq_mhz shape"),
], ids=["rank", "antennas", "phase", "delay", "no-delay-orders", "w_freq", "start_freq", "g_time",
        "no-coefficients", "start_time", "dnu_mhz", "int_time", "freq_mhz"])
def test_bad_shapes(slot, value, match):
    args = make_inputs(jnp.float64, jnp.complex128)
    args[slot] = value
    a1, a2 = make_baselines(5)

    with pytest.raises(ValueError, match=match):
        RFIAnalyticVisOpRef(5, a1, a2).eval(*args)


@pytest.mark.parametrize("slot,dtype,match", [
    (1, jnp.float32, "matched precision"), (3, jnp.float32, "got w_freq"),
    (9, jnp.float32, "got freq_mhz"), (4, jnp.int64, "int32 start_freq"),
], ids=["phase", "w_freq", "freq_mhz", "start_freq"])
def test_bad_dtypes(slot, dtype, match):
    args = make_inputs(jnp.float64, jnp.complex128)
    args[slot] = args[slot].astype(dtype)

    with pytest.raises(TypeError, match=match):
        RFIAnalyticVisOpRef(5, *make_baselines(5)).eval(*args)


@pytest.mark.parametrize("slot,change,match", [
    (4, lambda x: x + 1, "Frequency stencil"), (6, lambda x: x + 3, "Time stencil"),
    (6, lambda x: x - 1, "Time stencil"), (6, lambda x: x * 0, "Time stencil"),
    (8, lambda x: -x, "finite and positive"), (8, lambda x: x * jnp.nan, "finite and positive"),
], ids=["frequency", "past-the-end", "negative", "misses-its-cell", "negative-interval", "nan-interval"])
def test_bad_values(slot, change, match):
    args = make_inputs(jnp.float64, jnp.complex128)
    ref = RFIAnalyticVisOpRef(5, *make_baselines(5))
    jax.eval_shape(lambda amp: ref.eval(amp, *args[1:]), args[0])  # valid as they are
    args[slot] = change(args[slot])

    with pytest.raises(ValueError, match=match):
        ref.eval(*args)
    # Constants closed over by a jitted function are still checked; traced
    # arguments have no values to check.
    with pytest.raises(ValueError, match=match):
        jax.eval_shape(lambda amp: ref.eval(amp, *args[1:]), args[0])
    jax.eval_shape(ref.eval, *args)
