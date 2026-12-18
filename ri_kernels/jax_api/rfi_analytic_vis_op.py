"""Compiled analytic RFI visibility and its JVPs and transposes.

The signal, the phase and the delay are differentiated. The phase enters
every cell's weights as the one factor ``exp(i (phase[a1] - phase[a2]))``, so
its tangent turns the pair's product by ``i`` and its cotangent is
``-Im(g V)`` on ``a1`` and ``+Im(g V)`` on ``a2``, summed over the sources and
fine channels. The delay's orders move the angles of the closed form (the
centre phase, the winding, the curvature and the cubic), and the weights'
derivative in each is the weights of a higher order, so the delay's derivative
is the pair's product against those, turned by ``i`` the same way. Two JVP
kernels carry the tangents: the signal alone, and the signal with the phase
and the delay; the JVP rule binds the first whenever the phase and delay
tangents are symbolic zeros. One transpose kernel serves both and always
returns the phase cotangent with the signal's; the signal-only JVP drops it.
The delay's derivative needs three further weight orders, so the full JVP and
the transpose form it only under their static ``delay_grad``, which the JVP
rule sets when the delay tangent is not a symbolic zero. The transpose rule
clears it when that tangent is a constant of the transposed map, and the
transpose's dead-code elimination rule clears it when the delay cotangent is
unused. The integration
interval and the tables are constants: :meth:`RFIAnalyticVisOp.eval` stops
their gradients.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend import core
from jax.interpreters import ad, mlir, partial_eval as pe, xla

from ._common import _dtype_suffix
from ._lib import (
    _TAB_LIB,
    _TAB_LIB_CUDA,
    _TAB_LIB_ROCM,
    _check_tab_lib,
    _check_tab_lib_gpu,
    _ffi_target,
    _register_targets,
)
from .rfi_vis_op import prepare_indices


#: Antennas per tile in the staged GPU kernels; the tile-pair list is built for
#: it. The kernels hold the same value as ``kAnalyticTile`` in
#: src/rfi_analytic_base.hpp and validate every tile-pair list against it, so
#: the two have to be changed together.
TILE = 32

#: The default bound, in MiB, on the GPU coefficient scratch; see ``scratch_mb``
#: in :meth:`RFIAnalyticVisOp.eval`.
SCRATCH_MB = 256

# The largest scratch_mb whose byte count fits in int64.
_MAX_SCRATCH_MB = np.iinfo(np.int64).max // (1024 * 1024)


def tile_pair_list(n_ant, a1, a2):
    """The antenna pairs the baseline list covers, per unordered tile pair.

    The staged GPU kernels give a block one pair of antenna tiles and its
    threads the pairs within it. Row ``tp`` of the result, for the unordered
    tile pair ``(I, J)`` with ``I <= J`` in the order ``(0,0), (0,1), ...,
    (0,n-1), (1,1), ...``, lists the pairs the baseline list holds in that
    tile pair as ``i_local * TILE + j_local`` (the pair's (I, J) ordering;
    within a tile paired with itself ``i_local <= j_local``), each once
    whatever orderings the list holds, along the tile's diagonals
    ``(j_local - i_local) % TILE``, padded with -1. Shape
    ``(n_tile_pairs, TILE * TILE)`` int32.
    """
    n_tiles = (n_ant + TILE - 1) // TILE
    n_tile_pairs = n_tiles * (n_tiles + 1) // 2
    rows = [set() for _ in range(n_tile_pairs)]
    for b in range(len(a1)):
        p, q = int(a1[b]), int(a2[b])
        i, j = (p, q) if p // TILE <= q // TILE else (q, p)
        I, J = i // TILE, j // TILE
        il, jl = i % TILE, j % TILE
        if I == J and il > jl:
            il, jl = jl, il
        tp = I * n_tiles - I * (I - 1) // 2 + (J - I)
        rows[tp].add(((jl - il) % TILE, il, jl))
    out = np.full((n_tile_pairs, TILE * TILE), -1, dtype=np.int32)
    for tp, row in enumerate(rows):
        row = sorted(row)
        out[tp, : len(row)] = [il * TILE + jl for _, il, jl in row]
    return out


class RFIAnalyticVisOp:
    """RFI visibility from amplitude coefficients and analytic phase moments.

    amp, phase and the delay are differentiated; the integration interval
    and tables are constants. The recurrence has no time sample axis or
    Nyquist floor.
    """

    # The real dtypes whose eval accepts time_mask and freq_mask. Callers can
    # read it to tell this from releases that accepted the masks in FP32 only.
    mask_dtypes = (np.dtype(np.float32), np.dtype(np.float64))

    def __init__(self, n_ant, a1, a2):
        a1, a2 = np.asarray(a1), np.asarray(a2)
        if (a1.ndim != 1 or a2.shape != a1.shape or
                a1.dtype.kind not in "iu" or a2.dtype.kind not in "iu" or
                n_ant < 1 or np.any(a1 < 0) or np.any(a2 < 0) or
                np.any(a1 >= n_ant) or np.any(a2 >= n_ant)):
            raise ValueError("Expected matching antenna-index vectors within [0, n_ant)")
        # The staged GPU kernels form every pair of two antenna tiles once and
        # write it to whichever orderings the list holds, so a pair must not
        # appear twice: the second copy would never be written.
        if len(np.unique(np.stack([a1, a2], axis=1), axis=0)) != len(a1):
            raise ValueError("RFIAnalyticVisOp needs each (a1, a2) baseline at most once")
        self.a1 = jnp.asarray(a1, jnp.int32)
        self.a2 = jnp.asarray(a2, jnp.int32)
        (
            self.a1_sorter,
            self.a1_start,
            self.a2_sorter,
            self.a2_start,
        ) = prepare_indices(n_ant, self.a1, self.a2)
        # The baseline index of each antenna pair, -1 where the list has none.
        self.pair_index = (
            jnp.full((n_ant, n_ant), -1, dtype=jnp.int32)
            .at[self.a1, self.a2]
            .set(jnp.arange(len(a1), dtype=jnp.int32))
        )
        self.tile_pairs = jnp.asarray(tile_pair_list(n_ant, a1, a2))

    @property
    def indices(self):
        """The index arrays every primitive takes before the data arrays."""
        return (
            self.a1, self.a1_sorter, self.a1_start,
            self.a2, self.a2_sorter, self.a2_start, self.pair_index, self.tile_pairs,
        )

    def eval(self, amp, phase, delay_us, w_freq, start_freq, g_time,
             start_time, dnu_mhz, int_time, freq_mhz, *, segments=2, terms=6,
             cubic_terms=3, scratch_mb=SCRATCH_MB, time_mask=None, freq_mask=None):
        """Return complex (n_bl, n_freq, n_time) visibilities.

        amp and phase have shape (n_ant, n_rfi, n_freq, n_time); delay_us
        is (n_ant, n_rfi, n_time, n_path), with delay derivatives in us/s^k.
        phase holds the reduced centre phase, computed in float64 before
        casting. All three are differentiated, the delay in the orders the
        closed form carries (below); everything after delay_us is a constant.
        freq_mhz and dnu_mhz are in MHz, not config.freqs' Hz.

        time_mask is an optional boolean array (n_rfi, n_time).
        It selects output cells per source after interpolation. Visible cells
        still read the full amplitude stencil across rise and set.
        freq_mask selects output channels, with shape (n_rfi, n_freq) or
        (n_freq,) for a shared band. A cell contributes when both supplied
        masks are true. Input amplitude stencils can cross either mask edge.

        g_time[t,l,m] holds monomial coefficients in x = 2*tau/int_time,
        including shifted edge stencils. w_freq[f,k,u] holds the interpolation
        weights across each channel at the fine offsets dnu_mhz[u]. int_time
        is a positive scalar in seconds, with the same real dtype as phase and
        all other tables.
        Each stencil must lie in its axis and contain its own cell.

        segments splits [-1,1] equally; terms controls the curvature series,
        cubic_terms the residual cubic series (zero drops cubic phase).
        Derivatives above order three are omitted, as in analytic_rfi_vis,
        and get a zero gradient; with cubic_terms=0 so does the third. The
        delay's gradient is that of the value as computed, series truncations
        included.
        The defaults are the measured two-piece configuration; 4,16,3 gives
        the reference's more conservative configuration. Coefficient counts
        up to 9, terms up to 32 and cubic_terms up to 8 are supported.

        scratch_mb bounds the GPU coefficient scratch in MiB; the CPU ignores
        it. The GPU kernels chunk over time, and over frequency when one time
        cell does not fit, so a smaller budget costs more launches and, in the
        transposes, more passes over the cotangent. A budget below one cell and
        channel fails at run time.
        """
        _validate_options(segments=segments, terms=terms, cubic_terms=cubic_terms,
                          scratch_mb=scratch_mb)
        stop = jax.lax.stop_gradient
        int_time = jnp.asarray(int_time, dtype=None if hasattr(int_time, "dtype") else phase.dtype)
        mask_operand = () if time_mask is None else (jnp.asarray(time_mask),)
        if freq_mask is not None:
            # The two optional FFI operands are positional, time then frequency.
            if time_mask is None:
                mask_operand = (jnp.ones((amp.shape[1], amp.shape[3]), dtype=bool),)
            freq_mask = jnp.asarray(freq_mask)
            if freq_mask.shape == (amp.shape[2],):
                freq_mask = jnp.broadcast_to(freq_mask, amp.shape[1:3])
            mask_operand += (freq_mask,)
        return rfi_analytic_vis_op.bind(
            *self.indices, amp, phase, delay_us, stop(w_freq),
            start_freq, stop(g_time), start_time, stop(dnu_mhz), stop(int_time),
            stop(freq_mhz), *mask_operand,
            segments=segments, terms=terms, cubic_terms=cubic_terms,
            scratch_mb=scratch_mb,
        )


_ANALYTIC_PASSES = ("fwd", "jvp", "full_jvp", "full_transpose")


def _has_analytic(lib, platform):
    # Keyed on the newest handler so an older library reads as having no analytic
    # kernels rather than failing part way through the registration below.
    return lib is not None and hasattr(
        lib, _ffi_target("rfi_analytic_vis", "full_transpose", platform, "f32")
    )


_TAB_LIB_ANALYTIC = _TAB_LIB if _has_analytic(_TAB_LIB, "cpu") else None
_TAB_LIB_ANALYTIC_CUDA = _TAB_LIB_CUDA if _has_analytic(_TAB_LIB_CUDA, "gpu") else None
_TAB_LIB_ANALYTIC_ROCM = _TAB_LIB_ROCM if _has_analytic(_TAB_LIB_ROCM, "gpu") else None
# Backwards-compatible alias: CUDA takes precedence when both are installed.
_TAB_LIB_ANALYTIC_GPU = (
    _TAB_LIB_ANALYTIC_CUDA if _TAB_LIB_ANALYTIC_CUDA is not None else _TAB_LIB_ANALYTIC_ROCM
)

if _TAB_LIB_ANALYTIC:
    _register_targets(_TAB_LIB_ANALYTIC, "rfi_analytic_vis", _ANALYTIC_PASSES, "cpu", "cpu")

if _TAB_LIB_ANALYTIC_CUDA:
    _register_targets(_TAB_LIB_ANALYTIC_CUDA, "rfi_analytic_vis", _ANALYTIC_PASSES, "gpu", "CUDA")

if _TAB_LIB_ANALYTIC_ROCM:
    _register_targets(_TAB_LIB_ANALYTIC_ROCM, "rfi_analytic_vis", _ANALYTIC_PASSES, "gpu", "ROCM")


def _check_analytic_lib(platform):
    if platform == "cpu":
        if _TAB_LIB_ANALYTIC is None:
            _check_tab_lib()
            raise RuntimeError("Installed libri_kernels.so has no RFI analytic kernels")
    elif platform == "cuda":
        if _TAB_LIB_ANALYTIC_CUDA is None:
            _check_tab_lib_gpu("cuda")
            raise RuntimeError("Installed CUDA library has no RFI analytic kernels")
    elif platform == "rocm":
        if _TAB_LIB_ANALYTIC_ROCM is None:
            _check_tab_lib_gpu("rocm")
            raise RuntimeError("Installed ROCm library has no RFI analytic kernels")
    elif _TAB_LIB_ANALYTIC_GPU is None:
        _check_tab_lib_gpu()
        raise RuntimeError("Installed GPU library has no RFI analytic kernels")


#: Index arrays every primitive takes first: a1, a1_sorter, a1_start, a2,
#: a2_sorter, a2_start, pair_index, tile_pairs.
N_IDX = 8

# The positional layout of the primal arguments after the index arrays.
_ARRAY_NAMES = (
    "amp", "phase", "delay_us", "w_freq", "start_freq", "g_time", "start_time",
    "dnu_mhz", "int_time", "freq_mhz",
)


def _validate(amp, phase, delay, w_freq, start_freq, g_time, start_time, dnu, int_time, freqs, time_mask=None, freq_mask=None):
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
    if not 1 <= g_time.shape[2] <= 9:
        raise ValueError("g_time supports 1 through 9 monomial coefficients")
    if min(amp.shape) < 1:
        raise ValueError("The signal axes must be nonempty")
    return suffix


def _validate_like(name, primal, other):
    """Require a tangent or cotangent to match the buffer it is paired with.

    The kernels build views over these buffers from the primal extents, so a
    mismatch reads or writes past the end instead of failing.
    """
    if other.shape != primal.shape or jnp.dtype(other.dtype) != jnp.dtype(primal.dtype):
        raise ValueError(
            f"Expected {name} shape {primal.shape} and dtype {primal.dtype}; "
            f"got {other.shape} and {other.dtype}"
        )


def _output_aval(a1, amp):
    return ShapedArray((a1.shape[0], amp.shape[2], amp.shape[3]), amp.dtype)


def _validate_indices(args):
    amp = args[N_IDX]
    n_ant = amp.shape[0]
    if len(args[0].shape) != 1:
        raise ValueError("Expected a rank-1 baseline index array")
    n_bl = args[0].shape[0]
    n_tiles = (n_ant + TILE - 1) // TILE
    shapes = [(n_bl,), (n_bl,), (n_ant,), (n_bl,), (n_bl,), (n_ant,),
              (n_ant, n_ant), (n_tiles * (n_tiles + 1) // 2, TILE * TILE)]
    for x, shape in zip(args[:N_IDX], shapes):
        if x.shape != shape or jnp.dtype(x.dtype) != jnp.int32:
            raise ValueError(f"Expected int32 index array of shape {shape}; got {x.shape} {x.dtype}")


def _validate_options(*, segments, terms, cubic_terms, scratch_mb, delay_grad=False):
    if not isinstance(delay_grad, (bool, np.bool_)):
        raise ValueError("delay_grad must be a static bool")
    for name, value, lo, hi in (("segments", segments, 1, 1024),
                               ("terms", terms, 1, 32), ("cubic_terms", cubic_terms, 0, 8),
                               ("scratch_mb", scratch_mb, 1, _MAX_SCRATCH_MB)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
            raise ValueError(f"{name} must be a static integer in [{lo}, {hi}]")


def _lowering(pass_, platform):
    ffi_platform = "cpu" if platform == "cpu" else "gpu"

    def lowering(ctx, *args, **options):
        _check_analytic_lib(platform)
        suffix = _dtype_suffix(ctx.avals_in[N_IDX].dtype, ctx.avals_in[N_IDX + 1].dtype)
        target = _ffi_target("rfi_analytic_vis", pass_, ffi_platform, suffix)
        return jax.ffi.ffi_lowering(target)(ctx, *args, **{k: np.int64(v) for k, v in options.items()})

    return lowering


# --- transpose: the cotangents of the signal, the phase and the delay from that
# of the visibilities. Every VJP takes the first two; the signal-only JVP drops
# the phase. The delay's is zero unless delay_grad.

rfi_analytic_full_transpose_op = core.Primitive("rfi_analytic_full_transpose_op")
rfi_analytic_full_transpose_op.multiple_results = True
rfi_analytic_full_transpose_op.def_impl(partial(xla.apply_primitive, rfi_analytic_full_transpose_op))


def _full_transpose_abstract(*args, **options):
    _validate_options(**options)
    a1, arrays, g = args[0], args[N_IDX:N_IDX + 10], args[N_IDX + 10]
    _validate(*arrays, *args[N_IDX + 11:])
    _validate_indices(args)
    _validate_like("visibility cotangent", _output_aval(a1, arrays[0]), g)
    amp, phase, delay = arrays[:3]
    return (ShapedArray(amp.shape, amp.dtype), ShapedArray(phase.shape, phase.dtype),
            ShapedArray(delay.shape, delay.dtype))


rfi_analytic_full_transpose_op.def_abstract_eval(_full_transpose_abstract)


def _full_transpose_dce(used_outputs, *args):
    # Dead-code elimination (jit runs it before lowering): drop the delay's
    # cotangent when nothing reads it, as when only the signal's and the
    # phase's gradients are kept. JAX 0.12 added a `live_ins` argument before
    # `eqn`; taking the last argument supports both signatures.
    eqn = args[-1]
    if not any(used_outputs):
        return [False] * len(eqn.invars), None
    if eqn.params["delay_grad"] and not used_outputs[2]:
        eqn = eqn.replace(params={**eqn.params, "delay_grad": False})
    return [True] * len(eqn.invars), eqn


pe.dce_rules[rfi_analytic_full_transpose_op] = _full_transpose_dce
for _platform in ("cpu", "cuda", "rocm"):
    mlir.register_lowering(rfi_analytic_full_transpose_op, _lowering("full_transpose", _platform), platform=_platform)

# --- JVP: linear in the signal tangent -----------------------------------------

rfi_analytic_jvp_op = core.Primitive("rfi_analytic_jvp_op")
rfi_analytic_jvp_op.def_impl(partial(xla.apply_primitive, rfi_analytic_jvp_op))


def _jvp_abstract(*args, **options):
    _validate_options(**options)
    a1, amp, amp_dot, rest = args[0], args[N_IDX], args[N_IDX + 1], args[N_IDX + 2:]
    _validate(amp, *rest)
    _validate_indices(args)
    _validate_like("signal tangent", amp, amp_dot)
    return _output_aval(a1, amp)


rfi_analytic_jvp_op.def_abstract_eval(_jvp_abstract)


def _jvp_lowering(pass_, platform):
    # The signal tangent follows the signal, so the phase is one slot later.
    ffi_platform = "cpu" if platform == "cpu" else "gpu"

    def lowering(ctx, *args, **options):
        _check_analytic_lib(platform)
        suffix = _dtype_suffix(ctx.avals_in[N_IDX].dtype, ctx.avals_in[N_IDX + 2].dtype)
        target = _ffi_target("rfi_analytic_vis", pass_, ffi_platform, suffix)
        return jax.ffi.ffi_lowering(target)(ctx, *args, **{k: np.int64(v) for k, v in options.items()})

    return lowering


for _platform in ("cpu", "cuda", "rocm"):
    mlir.register_lowering(rfi_analytic_jvp_op, _jvp_lowering("jvp", _platform), platform=_platform)


def _bind_transpose(indices, primals, g, **options):
    # The optional masks follow all required operands, including the cotangent.
    required = len(_ARRAY_NAMES)
    return rfi_analytic_full_transpose_op.bind(
        *indices, *primals[:required], g, *primals[required:], **options
    )


def _jvp_transpose(g, *args, **options):
    indices, amp, rest = args[:N_IDX], args[N_IDX], args[N_IDX + 2:]
    amp_bar, _, _ = _bind_transpose(
        indices, (amp, *rest), g, delay_grad=False, **options
    )
    # One cotangent, for the linear input amp_dot; every other input, the
    # phase among them, is a constant of the linear map.
    return (None,) * N_IDX + (None, amp_bar) + (None,) * len(rest)


ad.primitive_transposes[rfi_analytic_jvp_op] = _jvp_transpose


# --- full JVP: linear in the signal, phase and delay tangents -------------------
# Arguments: *indices, amp, amp_dot, phase, phase_dot, delay, delay_dot, tables.
# Without delay_grad the delay tangent is ignored.

rfi_analytic_full_jvp_op = core.Primitive("rfi_analytic_full_jvp_op")
rfi_analytic_full_jvp_op.def_impl(partial(xla.apply_primitive, rfi_analytic_full_jvp_op))


def _full_jvp_abstract(*args, **options):
    _validate_options(**options)
    a1 = args[0]
    amp, amp_dot, phase, phase_dot, delay, delay_dot = args[N_IDX:N_IDX + 6]
    tables = args[N_IDX + 6:]
    _validate(amp, phase, delay, *tables)
    _validate_indices(args)
    _validate_like("signal tangent", amp, amp_dot)
    _validate_like("phase tangent", phase, phase_dot)
    _validate_like("delay tangent", delay, delay_dot)
    return _output_aval(a1, amp)


rfi_analytic_full_jvp_op.def_abstract_eval(_full_jvp_abstract)
for _platform in ("cpu", "cuda", "rocm"):
    mlir.register_lowering(rfi_analytic_full_jvp_op, _jvp_lowering("full_jvp", _platform), platform=_platform)


def _full_jvp_transpose(g, *args, **options):
    indices = args[:N_IDX]
    amp, _, phase, _, delay, delay_dot = args[N_IDX:N_IDX + 6]
    tables = args[N_IDX + 6:]
    # The delay's cotangent is wanted only when its tangent is a linear input
    # of the map being transposed; a known tangent is a constant of it.
    delay_grad = options.pop("delay_grad") and ad.is_undefined_primal(delay_dot)
    amp_bar, phase_bar, delay_bar = _bind_transpose(
        indices, (amp, phase, delay, *tables), g, delay_grad=delay_grad, **options
    )
    # Cotangents for the linear inputs, at their tangent slots.
    delay_bar = delay_bar if delay_grad else None
    return ((None,) * N_IDX + (None, amp_bar, None, phase_bar, None, delay_bar)
            + (None,) * len(tables))


ad.primitive_transposes[rfi_analytic_full_jvp_op] = _full_jvp_transpose


# --- primal ---------------------------------------------------------------------

rfi_analytic_vis_op = core.Primitive("rfi_analytic_vis_op")
rfi_analytic_vis_op.def_impl(partial(xla.apply_primitive, rfi_analytic_vis_op))


def _vis_abstract(*args, **options):
    _validate_options(**options)
    arrays = args[N_IDX:]
    _validate(*arrays)
    _validate_indices(args)
    return _output_aval(args[0], arrays[0])


rfi_analytic_vis_op.def_abstract_eval(_vis_abstract)
for _platform in ("cpu", "cuda", "rocm"):
    mlir.register_lowering(rfi_analytic_vis_op, _lowering("fwd", _platform), platform=_platform)


def _vis_jvp(args, tangents, **options):
    indices, arrays = args[:N_IDX], args[N_IDX:]
    amp, phase, delay, tables = arrays[0], arrays[1], arrays[2], arrays[3:]
    amp_dot, phase_dot, delay_dot = tangents[N_IDX:N_IDX + 3]
    # eval() stops the gradient on the interval and the tables, so a tangent
    # on them can only reach here through a direct bind. The kernels have no
    # derivative with respect to them: refuse rather than drop.
    for name, dot in zip(_ARRAY_NAMES[3:], tangents[N_IDX + 3:]):
        if not isinstance(dot, ad.Zero):
            raise TypeError(
                f"rfi_analytic_vis_op differentiates amp, phase and delay_us only; "
                f"got a tangent for {name}"
            )
    primal = rfi_analytic_vis_op.bind(*args, **options)
    zero = lambda dot: isinstance(dot, ad.Zero)
    if zero(phase_dot) and zero(delay_dot):
        # Nothing learnable feeds the phase or the delay: the signal-only JVP.
        if zero(amp_dot):
            return primal, ad.Zero.from_primal_value(primal)
        return primal, rfi_analytic_jvp_op.bind(*indices, amp, amp_dot, phase, delay, *tables, **options)
    # The full JVP forms the delay's derivative only when it has a tangent.
    delay_grad = not zero(delay_dot)
    amp_dot, phase_dot, delay_dot = (
        jnp.zeros_like(x) if zero(dot) else dot
        for x, dot in ((amp, amp_dot), (phase, phase_dot), (delay, delay_dot))
    )
    return primal, rfi_analytic_full_jvp_op.bind(
        *indices, amp, amp_dot, phase, phase_dot, delay, delay_dot, *tables,
        delay_grad=delay_grad, **options
    )


ad.primitive_jvps[rfi_analytic_vis_op] = _vis_jvp
