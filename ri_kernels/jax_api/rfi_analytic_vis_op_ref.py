"""Pure JAX reference for :class:`RFIAnalyticVisOp`.

The same closed form as the compiled kernels, antenna first: each cell
interpolates the signal to the fine channels as polynomials in
x = 2*tau/int_time, multiplies a baseline's pair of polynomials, and
integrates the product against the baseline's delay phase
``phi0 + a x + b x^2 + c x^3`` on equal pieces of [-1, 1]. The quadratic
phase is integrated analytically, the residual cubic as a series.

JAX differentiates the signal, the phase and the delay directly; the
integration interval and the tables are constants, as in the compiled op. It
needs no FFI library and holds one time cell of every baseline at once, so it
is meant for checking the kernels and for small problems.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import fresnel

from ._common import _validate_analytic_inputs


def _check_values(start_freq, n_sf, n_freq, start_time, n_st, n_time, int_time):
    """The kernels' run-time checks, for the inputs that are not traced.

    JAX clamps a stencil that leaves its axis instead of failing.
    """
    for name, start, width, size in (("Frequency", start_freq, n_sf, n_freq),
                                     ("Time", start_time, n_st, n_time)):
        if not isinstance(start, jax.core.Tracer):
            start, cell = np.asarray(start), np.arange(size)
            if np.any((start < 0) | (start > cell) | (start + width <= cell) | (start + width > size)):
                raise ValueError(f"{name} stencil must contain its cell and lie inside its axis")
    if not isinstance(int_time, jax.core.Tracer):
        int_time = np.asarray(int_time)
        if not (np.isfinite(int_time) and int_time > 0):
            raise ValueError("int_time must be finite and positive")


class RFIAnalyticVisOpRef:
    """Pure JAX counterpart of :class:`RFIAnalyticVisOp`, with the same interface."""

    mask_dtypes = (np.dtype(np.float32), np.dtype(np.float64))

    def __init__(self, n_ant, a1, a2):
        a1, a2 = np.asarray(a1), np.asarray(a2)
        if (a1.ndim != 1 or a2.shape != a1.shape or
                a1.dtype.kind not in "iu" or a2.dtype.kind not in "iu" or
                n_ant < 1 or np.any(a1 < 0) or np.any(a2 < 0) or
                np.any(a1 >= n_ant) or np.any(a2 >= n_ant)):
            raise ValueError("Expected matching antenna-index vectors within [0, n_ant)")
        self.n_ant = n_ant
        self.a1 = jnp.asarray(a1, jnp.int32)
        self.a2 = jnp.asarray(a2, jnp.int32)

    def eval(self, amp, phase, delay_us, w_freq, start_freq, g_time,
             start_time, dnu_mhz, int_time, freq_mhz, *, segments=2, terms=6,
             cubic_terms=3, scratch_mb=None, time_mask=None, freq_mask=None):
        """Return complex (n_bl, n_freq, n_time) visibilities.

        The arguments and options are those of :meth:`RFIAnalyticVisOp.eval`;
        scratch_mb is accepted for compatibility and ignored. The kernels'
        limits on coefficient counts and series lengths do not apply here.
        The stencil starts and int_time have their values checked only when
        they are not traced.
        """
        given = start_freq, start_time, int_time  # converting under jit traces them
        # Like the compiled op, accept NumPy arrays: they cannot be indexed by
        # the traced cell index.
        amp, phase, delay_us, w_freq, start_freq, g_time, start_time, dnu_mhz, freq_mhz = map(
            jnp.asarray, (amp, phase, delay_us, w_freq, start_freq, g_time, start_time, dnu_mhz, freq_mhz)
        )
        for name, value, lo in (("segments", segments, 1), ("terms", terms, 1),
                                ("cubic_terms", cubic_terms, 0)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lo:
                raise ValueError(f"{name} must be a static integer >= {lo}")
        int_time = jnp.asarray(int_time, dtype=None if hasattr(int_time, "dtype") else phase.dtype)
        if amp.ndim != 4:
            raise ValueError(f"Expected a rank-4 signal (n_ant, n_rfi, n_freq, n_time); got {amp.shape}")
        if amp.shape[0] != self.n_ant:
            raise ValueError(f"Expected {self.n_ant} antennas; got a signal of shape {amp.shape}")
        _, n_rfi, n_freq, n_time = amp.shape
        time_mask = jnp.ones((n_rfi, n_time), bool) if time_mask is None else jnp.asarray(time_mask)
        freq_mask = jnp.ones((n_rfi, n_freq), bool) if freq_mask is None else jnp.asarray(freq_mask)
        if freq_mask.shape == (n_freq,):
            freq_mask = jnp.broadcast_to(freq_mask, (n_rfi, n_freq))
        _validate_analytic_inputs(amp, phase, delay_us, w_freq, start_freq, g_time, start_time,
                                  dnu_mhz, int_time, freq_mhz, time_mask, freq_mask)
        _check_values(given[0], w_freq.shape[1], n_freq, given[1], g_time.shape[1], n_time, given[2])
        stop = jax.lax.stop_gradient
        return _analytic_vis(
            amp, phase, delay_us, stop(w_freq), start_freq, stop(g_time), start_time,
            stop(dnu_mhz), stop(int_time), stop(freq_mhz), self.a1, self.a2,
            time_mask, freq_mask,
            segments=int(segments), terms=int(terms), cubic_terms=int(cubic_terms),
        )


@functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
def _take(x, index, axis):
    """``jnp.take(x, index, axis)``, with derivatives reproducible bit for bit.

    The transpose of a gather with repeated indices is a scatter-add, whose
    summation order XLA may vary from run to run. The tangent instead selects
    through a one-hot matrix, whose transpose sums in a fixed order. The value
    is still the plain gather, so entries it does not read cannot reach it.
    """
    return jnp.take(x, index, axis=axis)


@_take.defjvp
def _take_jvp(axis, primals, tangents):
    x, index = primals
    axis %= x.ndim
    onehot = (index[..., None] == jnp.arange(x.shape[axis])).astype(x.dtype)
    tangent = jnp.tensordot(onehot, jnp.moveaxis(tangents[0], axis, 0), axes=(-1, 0),
                            precision=lax.Precision.HIGHEST)
    tangent = jnp.moveaxis(tangent, tuple(range(index.ndim)), tuple(range(axis, axis + index.ndim)))
    return jnp.take(x, index, axis=axis), tangent


def _fine_signal(amp, w_freq, start_freq, g_time, start_time):
    """The signal of one time cell at every fine channel, as polynomials in x.

    ``g_time`` ``(n_st, n_coef)`` and ``start_time`` (a scalar) are the cell's
    own rows of the time tables; the frequency tables are whole, since every
    channel of the cell is interpolated at once.

    Returns ``(n_ant, n_rfi, n_freq, n_int_freq, n_coef)``.
    """
    n_sf, n_st = w_freq.shape[1], g_time.shape[0]
    # The stencil: the n_st cells around this one, then the n_sf channels
    # around each channel.
    idx_time = start_time + jnp.arange(n_st)  # (n_st,)
    idx_freq = start_freq[:, None] + jnp.arange(n_sf)  # (n_freq, n_sf)
    stencil = jnp.take(amp, idx_time, axis=3)  # (n_ant, n_rfi, n_freq, n_st)
    # Neighbouring channels share stencil entries.
    stencil = _take(stencil, idx_freq, 2)  # (n_ant, n_rfi, n_freq, n_sf, n_st)
    # Separable weights: one table per axis. Full precision, so that float32
    # contractions on GPU do not fall back to TF32.
    return jnp.einsum("arfkl,fku,lm->arfum", stencil, w_freq, g_time, precision=lax.Precision.HIGHEST)


def _linear_phase_moments(a, degree):
    """The moments ``mean_{[-1,1]} x**m exp(i*a*x)``, through ``degree``.

    Integration by parts divides by the winding, so upward recurrence is
    stable only while m <= |a|. Above that point the same identity runs
    downwards from a zero tail, 64 orders beyond the last requested moment,
    where the unwanted solution contracts by |a|/m at every step. This also
    supplies the zero-frequency limit without a division by zero.
    """
    a = jnp.asarray(a)
    positive, negative = jnp.exp(1j * a), jnp.exp(-1j * a)
    safe_a = jnp.where(jnp.abs(a) >= 1, a, 1)
    zero = jnp.sinc(a / jnp.pi).astype(positive.dtype)

    def upward_step(last, m):
        sign = jnp.where(m % 2 == 0, 1, -1).astype(a.dtype)
        value = ((positive - sign * negative) / 2 - m.astype(a.dtype) * last) / (1j * safe_a)
        value = jnp.where(m <= jnp.abs(a), value, 0)
        return value, value

    _, upward = lax.scan(upward_step, zero, jnp.arange(1, degree + 1, dtype=jnp.int32))
    upward = jnp.concatenate((zero[..., None], jnp.moveaxis(upward, 0, -1)), axis=-1)

    # Large a uses the upward result throughout. Giving the unused downward
    # branch a benign argument keeps masked overflows out of differentiation.
    down_a = jnp.where(jnp.abs(a) <= degree, a, 0)
    ep, em = jnp.exp(1j * down_a), jnp.exp(-1j * down_a)

    def downward_step(last, m):
        # A floating base raised to an integer scan index adopts the default
        # real dtype under x64. Parity and recurrence factors instead follow a.
        sign = jnp.where(m % 2 == 0, 1, -1).astype(a.dtype)
        previous = ((ep - sign * em) / 2 - 1j * down_a * last) / m.astype(a.dtype)
        return previous, previous

    # The scan runs m = degree+64 .. 1; reversed, output k holds order m = k+1
    # and the requested moments are the first degree+1 of them.
    _, downward = lax.scan(
        downward_step, jnp.zeros_like(positive), jnp.arange(degree + 64, 0, -1, dtype=jnp.int32)
    )
    downward = jnp.moveaxis(downward[::-1][:degree + 1], 0, -1)
    return jnp.where(jnp.arange(degree + 1) <= jnp.abs(a)[..., None], upward, downward)


def _quadratic_phase_moments(a, b, degree, terms):
    """Normalised moments on [-1, 1] of ``exp(i*(a*x+b*x*x))``, through ``degree``.

    Away from the stationary point, expand the curvature about linear-phase
    moments in ``terms`` terms. Near it, the Fresnel seed and its upward
    recurrence are stable, except at small b where division by b is itself
    ill-conditioned; there the same convergent series supplies the limit.
    """
    a, b = jnp.broadcast_arrays(a, b)
    stationary = (jnp.abs(a) <= 2.5 * jnp.abs(b)) & (jnp.abs(b) >= 1)
    series_a, series_b = jnp.where(stationary, 0., a), jnp.where(stationary, 0., b)
    linear = _linear_phase_moments(series_a, degree + 2 * (terms - 1))

    def series_step(carry, k):
        series, coefficient = carry
        window = lax.dynamic_slice_in_dim(linear, 2 * k, degree + 1, axis=-1)
        series = series + coefficient[..., None] * window
        coefficient = coefficient * (1j * series_b) / (k + 1).astype(series_a.dtype)
        return (series, coefficient), None

    init = (jnp.zeros_like(linear[..., :degree + 1]), jnp.ones_like(series_a, dtype=linear.dtype))
    (series, _), _ = lax.scan(series_step, init, jnp.arange(terms, dtype=jnp.int32))

    # Complete the square only near the stationary point: doing so at large
    # winding subtracts almost equal Fresnel values with huge phase arguments.
    fa, fb = jnp.where(stationary, a, 0.), jnp.where(stationary, b, 1.)
    scale = jnp.sqrt(2 * jnp.abs(fb) / jnp.pi)
    shift = fa / (2 * fb)
    sp, cp = fresnel(scale * (1 + shift))
    sm, cm = fresnel(scale * (-1 + shift))
    zero = jnp.exp(-1j * fa * shift / 2) * ((cp - cm) + 1j * jnp.sign(fb) * (sp - sm)) / (2 * scale)
    ep, em = jnp.exp(1j * (fa + fb)), jnp.exp(1j * (-fa + fb))

    def moment_step(carry, m):
        before_last, last = carry
        previous = (m - 1).astype(a.dtype) * before_last
        sign = jnp.where((m - 1) % 2 == 0, 1, -1).astype(a.dtype)
        value = ((ep - sign * em) / 2 - previous - 1j * fa * last) / (2j * fb)
        return (last, value), value

    _, moments = lax.scan(moment_step, (jnp.zeros_like(zero), zero), jnp.arange(1, degree + 1, dtype=jnp.int32))
    moments = jnp.concatenate((zero[..., None], jnp.moveaxis(moments, 0, -1)), axis=-1)
    return jnp.where(stationary[..., None], moments, series)


def _analytic_vis(amp, phase, delay, w_freq, start_freq, g_time, start_time,
                  dnu_mhz, int_time, freqs_mhz, a1, a2, time_mask, freq_mask, *,
                  segments, terms, cubic_terms):
    """The visibilities (n_bl, n_freq, n_time), one time cell at a time.

    ``g_time[t,l,m]`` is the Lagrange basis in powers of x = 2*tau/T. Time
    integration is analytic: multiply the antenna polynomials by convolution,
    then contract against phase moments. The quadratic phase is integrated
    analytically and the residual cubic phase is expanded on each piece;
    ``cubic_terms=0`` drops the cubic phase. Derivatives above order three are
    omitted. Equal pieces keep the curvature small without imposing a Nyquist
    sample count, and translation of both the amplitude and the phase is
    exact, so the working arrays carry polynomial degree, not fringe winding.
    """
    amp_degree = g_time.shape[-1] - 1
    degree = 2 * amp_degree
    n_cubic = max(1, cubic_terms)
    moment_degree = degree + 3 * (n_cubic - 1)
    # Enabling x64 permits double inputs; it must not widen a single-precision
    # integration. Type real constants before arithmetic, including the host
    # tables, so every scan's result keeps its carry's input precision.
    real_dtype = amp.real.dtype
    host_radius = np.asarray(1. / segments, dtype=real_dtype)
    radius = jnp.asarray(host_radius)
    int_time = jnp.asarray(int_time, dtype=real_dtype)
    nu = freqs_mhz[:, None] + dnu_mhz[None, :]  # (n_freq, n_int_freq)
    orders = jnp.arange(degree + 1, dtype=jnp.int32)
    binomial = np.asarray(
        [[math.comb(m, j) if j <= m else 0 for j in range(degree + 1)] for m in range(degree + 1)],
        dtype=real_dtype,
    )
    radius_powers = np.power(host_radius, np.arange(degree + 1), dtype=real_dtype)
    n_path = delay.shape[-1]

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def one_cell(t):
        # The masks select output cells, so they apply to the interpolated
        # signal: the stencils of visible cells read hidden neighbours. A
        # hidden cell's phase and delay are zeroed as well, which keeps
        # non-finite placeholders there out of the derivatives.
        active = time_mask[:, t, None] & freq_mask  # (n_rfi, n_freq)
        # (n_ant, n_rfi, n_freq, n_int_freq, n_coef)
        amplitude = _fine_signal(amp, w_freq, start_freq, g_time[t], start_time[t])
        amplitude = jnp.where(active[..., None, None], amplitude, 0)
        p, q = _take(amplitude, a1, 0), _take(amplitude, a2, 0).conj()
        if amp_degree == 0:
            product = p * q
        else:
            # Each row holds q[m-j], with zeros outside its polynomial. Contract
            # all output degrees together, retaining full float32 precision on GPU.
            indices = orders[:, None] - jnp.arange(amp_degree + 1)
            shifted_q = jnp.where(
                (indices >= 0) & (indices <= amp_degree),
                _take(q, jnp.clip(indices, 0, amp_degree), q.ndim - 1), 0,
            )
            # (n_bl, n_rfi, n_freq, n_int_freq, degree + 1)
            product = jnp.einsum("...j,...mj->...m", p, shifted_q, precision=lax.Precision.HIGHEST)

        # The baseline's phase: (n_bl, n_rfi, n_freq, n_int_freq).
        in_use = jnp.any(active, axis=1)[:, None]  # (n_rfi, 1)
        delay_cell = jnp.where(in_use, delay[:, :, t], 0)  # (n_ant, n_rfi, n_path)
        bl_delay = _take(delay_cell, a1, 0) - _take(delay_cell, a2, 0)
        phase_cell = jnp.where(active, phase[..., t], 0)  # (n_ant, n_rfi, n_freq)
        phi = _take(phase_cell, a1, 0) - _take(phase_cell, a2, 0)
        phi0 = phi[..., None] + 2 * jnp.pi * dnu_mhz * bl_delay[..., 0, None, None]
        zero = jnp.zeros_like(bl_delay[..., 0])
        d1 = bl_delay[..., 1] if n_path > 1 else zero
        d2 = bl_delay[..., 2] if n_path > 2 else zero
        d3 = bl_delay[..., 3] if n_path > 3 and cubic_terms else zero
        a = 2 * jnp.pi * nu * d1[..., None, None] * (int_time / 2)
        b = jnp.pi * nu * d2[..., None, None] * (int_time / 2)**2
        c = (jnp.pi / 3) * nu * d3[..., None, None] * (int_time / 2)**3

        def piece(total, i):
            centre = -1 + (2 * i.astype(real_dtype) + 1) * radius
            # x = centre + radius*y. Keeping coefficients dimensionless avoids
            # powers of a seconds-valued T in the moment recurrence. Form all
            # powers together, then sum each translated coefficient from left
            # to right in the source degree.
            centre_powers = (centre**orders).astype(real_dtype)
            combinations = jnp.asarray(binomial)
            radii = jnp.asarray(radius_powers)

            def translate(shifted, m):
                power = centre_powers[jnp.maximum(m - orders, 0)]
                value = combinations[m] * power * radii * product[..., m, None]
                return jnp.where(orders <= m, shifted + value, shifted), None

            shifted, _ = lax.scan(translate, jnp.zeros_like(product), orders)
            moments = _quadratic_phase_moments(
                (a + 2 * b * centre + 3 * c * centre**2) * radius,
                (b + 3 * c * centre) * radius**2, moment_degree, terms,
            )
            # Only the residual c*r^3*y^3 of the translated cubic needs
            # expansion; its lower parts are already in the phase and moments.
            # The residual coefficient falls with the cube of the piece width.
            coefficient = jnp.ones_like(a, dtype=product.dtype)
            integral = jnp.zeros_like(coefficient)

            def cubic_step(carry, k):
                integral, coefficient = carry
                window = lax.dynamic_slice_in_dim(moments, 3 * k, degree + 1, axis=-1)
                integral = integral + coefficient * jnp.sum(shifted * window, axis=-1)
                coefficient = coefficient * (1j * c * radius**3) / (k + 1).astype(real_dtype)
                return (integral, coefficient), None

            (integral, _), _ = lax.scan(
                cubic_step, (integral, coefficient), jnp.arange(n_cubic, dtype=jnp.int32)
            )
            angle = phi0 + a * centre + b * centre**2 + c * centre**3
            return total + jnp.exp(1j * angle) * integral / segments, None

        result, _ = lax.scan(
            piece, jnp.zeros(product.shape[:-1], dtype=product.dtype),
            jnp.arange(segments, dtype=jnp.int32),
        )
        # Average the fine channels, sum the sources: (n_bl, n_freq).
        return jnp.sum(jnp.mean(result, axis=3), axis=1)

    # (n_time, n_bl, n_freq) -> (n_bl, n_freq, n_time)
    return jnp.moveaxis(lax.map(one_cell, jnp.arange(amp.shape[3])), 0, 2)
