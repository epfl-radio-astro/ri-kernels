"""Time compiled forward, JVP and VJP, signal-only, with the phase and with the delay, with synchronised GPU execution.

Run from a built checkout with, for example:
  python tests/benchmark_rfi_analytic_vis_op.py --antennas 256 512 --iterations 100
  python tests/benchmark_rfi_analytic_vis_op.py --time-mask --sources 8 --antennas 64
Compilation and warmup are excluded; production orbit data are still needed
for the scientific accuracy and end-to-end optimisation comparison.
"""
import argparse
from functools import partial
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from helpers import per_satellite_masked_sum
from test_rfi_analytic_vis_op import make_inputs, make_baselines
from ri_kernels.jax_api import RFIAnalyticVisOp, RFIAnalyticVisOpRef


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--antennas", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--sources", type=int, default=2)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--precision", choices=["float32", "float64"], default="float32")
    # The pure-JAX analytic form the kernel is validated against. Worth timing
    # beside it: the kernel exists because expressing the moment recurrence in
    # JAX costs sequential array launches that a kernel does in registers.
    parser.add_argument("--with-reference", action="store_true")
    parser.add_argument("--time-mask", action="store_true",
                        help="Compare per-satellite scan and uniform branch for 20s passes "
                             "over 300 one-second cells (overrides --cells).")
    parser.add_argument("--active-channels", type=int,
                        help="With --time-mask, give each source a band of this many channels")
    parser.add_argument("--pass-starts", type=int, nargs="+", metavar="CELL",
                        help="With --time-mask, specify one 20-cell pass start per source")
    options = parser.parse_args()
    if options.pass_starts is not None and (
            not options.time_mask or len(options.pass_starts) != options.sources):
        parser.error("--pass-starts requires --time-mask and one start per source")
    if options.active_channels is not None and (
            not options.time_mask or not 1 <= options.active_channels <= options.channels):
        parser.error("--active-channels requires --time-mask and a width between 1 and --channels")
    if options.time_mask:
        if options.precision != "float32" or options.with_reference:
            parser.error("--time-mask compares the two compiled FP32 implementations")
        options.cells = 300
    device = next((d for d in jax.devices() if d.platform != "cpu"), None)
    if device is None:
        parser.error("This benchmark requires a GPU")
    real = getattr(jnp, options.precision)
    complex_ = jnp.complex64 if real == jnp.float32 else jnp.complex128
    with jax.default_device(device):
        for na in options.antennas:
            shape = dict(n_ant=na, n_rfi=options.sources, n_freq=options.channels,
                         n_time=options.cells, n_int_f=2)
            a1, a2 = make_baselines(na, autocorr=False)
            operators = [("analytic", RFIAnalyticVisOp(na, a1, a2), make_inputs(real, complex_, **shape))]
            if options.with_reference:
                operators.append(("jax-analytic", RFIAnalyticVisOpRef(na, a1, a2),
                                  make_inputs(real, complex_, **shape)))
            if options.time_mask:
                _, op, args = operators[0]
                args[8] = jnp.asarray(1., real)
                starts = (np.asarray(options.pass_starts) if options.pass_starts is not None
                          else np.linspace(0, 280, options.sources, dtype=int))
                times = np.arange(300)
                mask = jnp.asarray((starts[:, None] <= times) & (times < starts[:, None] + 20))
                scan_mask = mask
                mask_options = dict(time_mask=mask)
                if options.active_channels is not None:
                    starts_f = np.arange(options.sources) % (options.channels - options.active_channels + 1)
                    offsets = np.arange(options.channels) - starts_f[:, None]
                    bands = jnp.asarray((offsets >= 0) & (offsets < options.active_channels))
                    scan_mask = bands[:, :, None] & mask[:, None, :]
                    mask_options["freq_mask"] = bands
                operators = [
                    ("per-satellite-scan", partial(per_satellite_masked_sum, op, time_mask=scan_mask), args),
                    ("uniform-branch", partial(op.eval, **mask_options), args),
                ]
                if options.active_channels is not None:
                    operators.append(("time-only-control", partial(op.eval, time_mask=mask), args))
            else:
                operators = [(name, op.eval, args) for name, op, args in operators]
            for name, evaluate, args in operators:
                fn = lambda a: evaluate(a, *args[1:])
                fn2 = lambda a, p: evaluate(a, p, *args[2:])
                fn3 = lambda a, p, d: evaluate(a, p, d, *args[3:])
                tangent = jnp.full_like(args[0], .3 + .7j)
                phase_tangent = jnp.full_like(args[1], .1)
                delay_tangent = jnp.full_like(args[2], 1e-3)
                cotangent = jnp.full((len(a1), options.channels, options.cells), .7 - .2j, complex_)
                amp, phase, delay = args[0], args[1], args[2]
                # The full pair carries the phase derivative as well, the
                # delay pair the delay's besides.
                calls = {
                    "forward": jax.jit(fn),
                    "jvp": jax.jit(lambda a: jax.jvp(fn, (a,), (tangent,))[1]),
                    "vjp": jax.jit(lambda a: jax.vjp(fn, a)[1](cotangent)[0]),
                    "full-jvp": jax.jit(lambda a, p: jax.jvp(fn2, (a, p), (tangent, phase_tangent))[1]),
                    "full-vjp": jax.jit(lambda a, p: jax.vjp(fn2, a, p)[1](cotangent)),
                    "delay-jvp": jax.jit(lambda a, p, d: jax.jvp(
                        fn3, (a, p, d), (tangent, phase_tangent, delay_tangent))[1]),
                    "delay-vjp": jax.jit(lambda a, p, d: jax.vjp(fn3, a, p, d)[1](cotangent)),
                }
                for kind, call in calls.items():
                    inputs = {"full": (amp, phase), "delay": (amp, phase, delay)}.get(kind.split("-")[0], (amp,))
                    # A case that cannot run -- one that needs more shared
                    # memory or scratch than the card offers -- is a result,
                    # not a reason to lose the sweep.
                    try:
                        for _ in range(3):
                            jax.block_until_ready(call(*inputs))
                        timings = []
                        for _ in range(options.iterations):
                            start = time.perf_counter()
                            jax.block_until_ready(call(*inputs))
                            timings.append(time.perf_counter() - start)
                    except Exception as exc:
                        print(json.dumps(dict(operator=name, derivative=kind, antennas=na,
                            failed=str(exc).split("[")[0].strip()[:160])), flush=True)
                        continue
                    print(json.dumps(dict(operator=name, derivative=kind, antennas=na,
                        device=device.device_kind, jax=jax.__version__, precision=options.precision,
                        sources=options.sources, channels=options.channels, cells=options.cells,
                        active_channels=options.active_channels,
                        iterations=options.iterations, seconds_median=float(np.median(timings)),
                        seconds_min=min(timings))), flush=True)


if __name__ == "__main__":
    main()
