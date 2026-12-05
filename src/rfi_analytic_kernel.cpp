// Each CPU task stages one cell's antenna coefficients and then contracts its
// baselines. The transpose owns a source, so its stencil scatters cannot race
// with another task and no atomics or per-thread data-grid copies are needed.
#include <algorithm>
#include <vector>
#include "parallel_for.hpp"
#include "rfi_analytic_common.hpp"
#include "visibility.h"

namespace ri_kernels {

// Phase carries the phase tangent through the JVP: the pair's product turned
// by i and scaled by the antennas' tangent difference (see analytic_contract).
// Delay carries the delay tangent likewise, against the weights' derivatives
// in each angle, scaled by what the delay order adds to that angle.
template <bool Default, bool JVP, bool Phase, bool Delay, typename T>
void analytic_cpu_cells(std::int64_t begin, std::int64_t end,
    AnalyticViews<T> v, Tensor3D<Cplx<T> *> out) {
  static_assert(!Phase || JVP, "The phase tangent rides on the JVP");
  static_assert(!Delay || Phase, "The delay tangent rides on the full JVP");
  constexpr int orders = Delay ? kAnalyticDelayOrders : 1;
  const auto np = std::min<std::int64_t>(v.delay.shape[3], kAnalyticDelayOrders);
  const auto na = v.amp.shape[0], nr = v.amp.shape[1], nt = v.amp.shape[3];
  const auto nm = v.gt.shape[2], nu = v.wf.shape[2], nb = v.a1.shape[0];
  std::vector<Cplx<T>> coefficients(na * nm), dots(JVP ? na * nm : 0);
  for (auto cell = begin; cell < end; ++cell) {
    const auto f = cell / nt, t = cell % nt;
    for (std::int64_t bl = 0; bl < nb; ++bl) out(bl, f, t) = {0, 0};
    for (std::int64_t r = 0; r < nr; ++r) {
      if (!v.active(r, f, t)) continue;
      for (std::int64_t u = 0; u < nu; ++u) {
        for (std::int64_t m = 0; m < nm; ++m) {
          for (std::int64_t ant = 0; ant < na; ++ant) {
            coefficients[m * na + ant] = analytic_coefficient(v, v.amp, ant, r, f, t, u, m);
            if constexpr (JVP)
              dots[m * na + ant] = analytic_coefficient(v, v.amp_dot, ant, r, f, t, u, m);
          }
        }
        for (std::int64_t bl = 0; bl < nb; ++bl) {
          const auto p = v.a1(bl), q = v.a2(bl);
          Cplx<double> h[orders * AnalyticStorage<Default>::product];
          analytic_pair_weights<Default, double, Delay>(v, analytic_pair_of(v, p, q, r, f, t), f, u, h);
          Cplx<T> primal[orders] = {};
          auto z = analytic_contract<Default, double, orders>(coefficients.data() + p,
              coefficients.data() + q, JVP ? dots.data() + p : nullptr,
              JVP ? dots.data() + q : nullptr, h, int(nm), na, JVP, Phase ? primal : nullptr);
          if constexpr (Phase)
            z = cadd(z, cscale(T(v.phase_dot(p, r, f, t)) - T(v.phase_dot(q, r, f, t)), ctimes_i(primal[0])));
          if constexpr (Delay) {
            double scale[kAnalyticDelayOrders];
            analytic_delay_scales(v, f, u, scale);
            for (std::int64_t k = 0; k < np; ++k) {
              const T turn = T(scale[k] * (double(v.delay_dot(p, r, t, k)) - double(v.delay_dot(q, r, t, k))));
              z = cadd(z, cscale(turn, ctimes_i(primal[k])));
            }
          }
          out(bl, f, t) = cadd(out(bl, f, t), cscale(T(1) / T(nu), z));
        }
      }
    }
  }
}

// The signal's cotangent and the phase's: for V = exp(i (phase_p - phase_q)) K
// the pair's product z gives phase_bar_p -= Im(g z) and phase_bar_q += Im(g z),
// JAX's real cotangent Re(g dV/dphase). With Delay, the delay's the same way
// from the product against each row of weight derivatives, scaled by what
// the order adds to that row's angle and summed over the channels too; without
// it the delay cotangent is zero. The task owns a source, so the per-antenna
// sums need no atomics either.
template <bool Default, bool Delay, typename T>
void analytic_cpu_transpose(std::int64_t begin, std::int64_t end,
    AnalyticViews<T> v, Tensor3D<const Cplx<T> *> cot, Tensor4D<Cplx<T> *> out,
    Tensor4D<T *> phase_bar, Tensor4D<T *> delay_bar) {
  constexpr int orders = Delay ? kAnalyticDelayOrders : 1;
  const auto na = v.amp.shape[0], nf = v.amp.shape[2], nt = v.amp.shape[3];
  const auto nm = v.gt.shape[2], nu = v.wf.shape[2], npath = v.delay.shape[3];
  const auto np = std::min<std::int64_t>(npath, kAnalyticDelayOrders);
  std::vector<Cplx<T>> coefficients(na * nm), bars(na * nm);
  for (auto r = begin; r < end; ++r) {
    for (std::int64_t ant = 0; ant < na; ++ant) {
      for (std::int64_t f = 0; f < nf; ++f)
        for (std::int64_t t = 0; t < nt; ++t) {
          out(ant, r, f, t) = {0, 0};
          phase_bar(ant, r, f, t) = 0;
        }
      for (std::int64_t t = 0; t < nt; ++t)
        for (std::int64_t k = 0; k < npath; ++k) delay_bar(ant, r, t, k) = 0;
    }
    for (std::int64_t f = 0; f < nf; ++f) {
      for (std::int64_t t = 0; t < nt; ++t) {
        if (!v.active(r, f, t)) continue;
        for (std::int64_t u = 0; u < nu; ++u) {
          for (std::int64_t m = 0; m < nm; ++m)
            for (std::int64_t ant = 0; ant < na; ++ant) {
              coefficients[m * na + ant] = analytic_coefficient(v, v.amp, ant, r, f, t, u, m);
              bars[m * na + ant] = {0, 0};
            }
          for (std::int64_t bl = 0; bl < v.a1.shape[0]; ++bl) {
            const auto p = v.a1(bl), q = v.a2(bl);
            Cplx<double> h[orders * AnalyticStorage<Default>::product];
            analytic_pair_weights<Default, double, Delay>(v, analytic_pair_of(v, p, q, r, f, t), f, u, h);
            const auto g = cscale(T(1) / T(nu), cot(bl, f, t));
            Cplx<T> rows[orders];
            const auto z = analytic_contract<Default, double, orders>(coefficients.data() + p,
                coefficients.data() + q, coefficients.data() + p, coefficients.data() + q, h,
                int(nm), na, false, Delay ? rows : nullptr);
            const auto s = cmul(g, z);
            phase_bar(p, r, f, t) -= s.im;
            phase_bar(q, r, f, t) += s.im;
            if constexpr (Delay) {
              double scale[kAnalyticDelayOrders];
              analytic_delay_scales(v, f, u, scale);
              for (std::int64_t k = 0; k < np; ++k) {
                const T w = T(scale[k]) * cmul(g, rows[k]).im;
                delay_bar(p, r, t, k) -= w;
                delay_bar(q, r, t, k) += w;
              }
            }
            for (std::int64_t j = 0; j < nm; ++j)
              for (std::int64_t k = 0; k < nm; ++k) {
                const auto w = cmul(g, analytic_cast<T, double>(h[j + k]));
                bars[j * na + p] = cadd(bars[j * na + p], cmul(w, cconj(coefficients[k * na + q])));
                bars[k * na + q] = cadd(bars[k * na + q], cconj(cmul(w, coefficients[j * na + p])));
              }
          }
          for (std::int64_t k = 0; k < v.wf.shape[1]; ++k)
            for (std::int64_t l = 0; l < v.gt.shape[1]; ++l)
              for (std::int64_t ant = 0; ant < na; ++ant) {
                Cplx<T> z{0, 0};
                for (std::int64_t m = 0; m < nm; ++m)
                  z = cadd(z, cscale(v.wf(f, k, u) * v.gt(t, l, m), bars[m * na + ant]));
                auto &dest = out(ant, r, v.sf(f) + k, v.st(t) + l);
                dest = cadd(dest, z);
              }
        }
      }
    }
  }
}

// All buffers become value-type views before work is scheduled; the XLA call
// frame no longer exists when an asynchronous pool task runs.
template <int Mode, typename T, ffi::DataType A, ffi::DataType R>
ffi::Future analytic_cpu_dispatch(ffi::ThreadPool pool,
    analytic_index_t a1, analytic_index_t a2, ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles, ffi::Buffer<A, 4> amp, ffi::Buffer<A, 4> dot,
    ffi::Buffer<R, 4> phase, ffi::Buffer<R, 4> phase_dot, ffi::Buffer<R, 4> delay,
    ffi::Buffer<R, 4> delay_dot, ffi::Buffer<R, 3> wf, analytic_index_t sf,
    ffi::Buffer<R, 3> gt, analytic_index_t st, ffi::Buffer<R, 1> dnu,
    ffi::Buffer<R, 0> duration, ffi::Buffer<R, 1> freq,
    ffi::Buffer<A, 3> cot, ffi::Result<ffi::Buffer<A, Mode == 3 ? 4 : 3>> out,
    ffi::Result<ffi::Buffer<R, 4>> *phase_bar, ffi::Result<ffi::Buffer<R, 4>> *delay_bar,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms, std::int64_t,
    bool delay_grad, std::optional<ffi::BufferR2<ffi::PRED>> time_mask = std::nullopt,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask = std::nullopt) {
  constexpr bool Transpose = Mode == 3, Phase = Mode >= 2;
  const AnalyticOptions options{segments, terms, cubic_terms};
  auto status = analytic_validate(a1, a2, pair, tiles, amp, dot, phase, phase_dot, delay,
                                 delay_dot, wf, sf, gt, st, dnu, duration, freq, options, true);
  if (!status.success()) return completed_future(std::move(status));
  const auto a = amp.dimensions();
  const bool defaults = analytic_is_default(gt.dimensions()[2], options);
  auto v = analytic_views<T>(a1, a2, pair, tiles, amp, dot, phase, phase_dot, delay,
                                  delay_dot, wf, sf, gt, st, dnu, duration, freq, options);
  if (time_mask) {
    if (time_mask->dimensions()[0] != a[1] || time_mask->dimensions()[1] != a[3])
      return completed_future(ffi::Error::InvalidArgument("time_mask must have shape (n_rfi, n_time)"));
    v.time_mask = time_mask->typed_data();
  }
  if (freq_mask) {
    if (freq_mask->dimensions()[0] != a[1] || freq_mask->dimensions()[1] != a[2])
      return completed_future(ffi::Error::InvalidArgument("freq_mask must have shape (n_rfi, n_freq)"));
    v.freq_mask = freq_mask->typed_data();
  }
  if constexpr (Transpose) {
    if (!analytic_same_shape(amp, *out) || cot.dimensions()[0] != a1.element_count() ||
        cot.dimensions()[1] != a[2] || cot.dimensions()[2] != a[3])
      return completed_future(ffi::Error::InvalidArgument("Invalid analytic transpose output or cotangent shape"));
    if (!analytic_same_shape(phase, **phase_bar))
      return completed_future(ffi::Error::InvalidArgument("Expected the phase cotangent to match the phase"));
    if (!analytic_same_shape(delay, **delay_bar))
      return completed_future(ffi::Error::InvalidArgument("Expected the delay cotangent to match the delay"));
    const auto d = delay.dimensions();
    Tensor4D<Cplx<T> *> output(reinterpret_cast<Cplx<T> *>(out->typed_data()), a[0], a[1], a[2], a[3]);
    Tensor4D<T *> pb((*phase_bar)->typed_data(), a[0], a[1], a[2], a[3]);
    Tensor4D<T *> db((*delay_bar)->typed_data(), d[0], d[1], d[2], d[3]);
    Tensor3D<const Cplx<T> *> g(reinterpret_cast<const Cplx<T> *>(cot.typed_data()), a1.element_count(), a[2], a[3]);
    return parallel_for(pool, a[1], [v, output, pb, db, g, defaults, delay_grad](auto b, auto e) {
      if (defaults && delay_grad) analytic_cpu_transpose<true, true>(b, e, v, g, output, pb, db);
      else if (defaults) analytic_cpu_transpose<true, false>(b, e, v, g, output, pb, db);
      else if (delay_grad) analytic_cpu_transpose<false, true>(b, e, v, g, output, pb, db);
      else analytic_cpu_transpose<false, false>(b, e, v, g, output, pb, db);
    });
  } else {
    if (out->dimensions()[0] != a1.element_count() || out->dimensions()[1] != a[2] || out->dimensions()[2] != a[3])
      return completed_future(ffi::Error::InvalidArgument("Invalid analytic visibility output shape"));
    Tensor3D<Cplx<T> *> output(reinterpret_cast<Cplx<T> *>(out->typed_data()), a1.element_count(), a[2], a[3]);
    constexpr bool JVP = Mode == 1 || Mode == 2;
    // Only the full JVP carries the delay tangent.
    const bool with_delay = Phase && delay_grad;
    return parallel_for(pool, a[2] * a[3], [v, output, defaults, with_delay](auto b, auto e) {
      if (defaults && with_delay) analytic_cpu_cells<true, JVP, Phase, Phase>(b, e, v, output);
      else if (defaults) analytic_cpu_cells<true, JVP, Phase, false>(b, e, v, output);
      else if (with_delay) analytic_cpu_cells<false, JVP, Phase, Phase>(b, e, v, output);
      else analytic_cpu_cells<false, JVP, Phase, false>(b, e, v, output);
    });
  }
}

#define RI_ANALYTIC_CONTEXT ffi::ThreadPool pool
#define RI_ANALYTIC_CONTEXT_BIND .Ctx<ffi::ThreadPool>()
#define RI_ANALYTIC_CONTEXT_PASS pool
#define RI_ANALYTIC_RETURN ffi::Future
#define RI_ANALYTIC_DISPATCH analytic_cpu_dispatch
#define RI_ANALYTIC_PLATFORM cpu
#include "rfi_analytic_ffi.hpp"

} // namespace ri_kernels
