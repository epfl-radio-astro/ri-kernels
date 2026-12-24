"""Pure-Python helpers shared across compiled and reference JAX operators."""

import jax.numpy as jnp


def _dtype_suffix(amp_dtype, phase_dtype):
    """Pick the FFI symbol suffix for a (rfi_amp_fine, rfi_phase) dtype pair.

    The kernels accept matched precision: complex64+float32 or complex128+float64.
    Mixed precision is rejected at the Python boundary.
    """
    amp = jnp.dtype(amp_dtype)
    phase = jnp.dtype(phase_dtype)
    if amp == jnp.complex64 and phase == jnp.float32:
        return "f32"
    if amp == jnp.complex128 and phase == jnp.float64:
        return "f64"
    raise TypeError(
        f"RFI FFI kernels require matched precision: (complex64, float32) "
        f"or (complex128, float64). Got (amp={amp}, phase={phase})."
    )


def _baseline_indices(n_ant, a1, a2):
    """Check the shapes and dtypes of the antenna-index vectors; return them as int32."""
    a1, a2 = jnp.asarray(a1), jnp.asarray(a2)
    if (
        n_ant < 1
        or a1.ndim != 1
        or a2.shape != a1.shape
        or not jnp.issubdtype(a1.dtype, jnp.integer)
        or not jnp.issubdtype(a2.dtype, jnp.integer)
    ):
        raise ValueError(
            "Expected n_ant >= 1 and matching 1D integer antenna-index vectors"
        )
    return a1.astype(jnp.int32), a2.astype(jnp.int32)


def _validate_analytic_inputs(amp, phase, delay, w_freq, start_freq, g_time, start_time, dnu,
                              int_time, freqs, time_mask=None, freq_mask=None):
    """Check the shapes and dtypes of the analytic operators' arrays; return the dtype suffix."""
    suffix = _dtype_suffix(amp.dtype, phase.dtype)
    real = jnp.dtype(phase.dtype)
    for name, x in (("delay_us", delay), ("w_freq", w_freq), ("g_time", g_time),
                    ("dnu_mhz", dnu), ("int_time", int_time), ("freq_mhz", freqs)):
        if jnp.dtype(x.dtype) != real:
            raise TypeError(
                f"RFI analytic kernels require every real input to share the phase "
                f"dtype {real}; got {name}={x.dtype}."
            )
    for name, x in (("start_freq", start_freq), ("start_time", start_time)):
        if jnp.dtype(x.dtype) != jnp.int32:
            raise TypeError(f"RFI analytic kernels require int32 {name}; got {x.dtype}.")
    if len(amp.shape) != 4:
        raise ValueError(f"Expected a rank-4 signal (n_ant, n_rfi, n_freq, n_time); got {amp.shape}")
    if len(dnu.shape) != 1 or dnu.shape[0] < 1:
        raise ValueError("dnu_mhz must be a nonempty vector")
    n_ant, n_rfi, n_freq, n_time = amp.shape
    for name, mask, size in (("time_mask", time_mask, n_time), ("freq_mask", freq_mask, n_freq)):
        if mask is None:
            continue
        if mask.dtype != jnp.bool_:
            raise TypeError(f"{name} must be a boolean mask")
        if mask.shape != (n_rfi, size):
            raise ValueError(f"Expected {name} shape {(n_rfi, size)}; got {mask.shape}")
    expected = {
        "phase": amp.shape,
        "delay_us": (n_ant, n_rfi, n_time, delay.shape[-1] if len(delay.shape) == 4 else -1),
        "w_freq": (n_freq, w_freq.shape[1] if len(w_freq.shape) == 3 else -1, dnu.shape[0]),
        "start_freq": (n_freq,),
        "g_time": (n_time, g_time.shape[1] if len(g_time.shape) == 3 else -1, g_time.shape[2] if len(g_time.shape) == 3 else -1),
        "start_time": (n_time,),
        "freq_mhz": (n_freq,),
    }
    got = {"phase": phase.shape, "delay_us": delay.shape, "w_freq": w_freq.shape,
           "start_freq": start_freq.shape, "g_time": g_time.shape,
           "start_time": start_time.shape, "freq_mhz": freqs.shape}
    for name, shape in expected.items():
        if tuple(got[name]) != tuple(shape):
            raise ValueError(f"Expected {name} shape {tuple(shape)}; got {tuple(got[name])}")
    if not (1 <= w_freq.shape[1] <= n_freq and 1 <= g_time.shape[1] <= n_time):
        raise ValueError("A stencil cannot be wider than its axis")
    if delay.shape[-1] < 1:
        raise ValueError("delay_us needs at least the delay itself, (..., 1)")
    if int_time.shape != ():
        raise ValueError("int_time must be a scalar in seconds")
    if g_time.shape[2] < 1:
        raise ValueError("g_time needs at least one monomial coefficient")
    if min(amp.shape) < 1:
        raise ValueError("The signal axes must be nonempty")
    return suffix
