#pragma once

#include "rfi_analytic_math.hpp"

namespace ri_kernels {

template <typename T> struct AnalyticViews {
  Tensor1D<const int *> a1, a2;
  Tensor2D<const int *> pair, tile_pairs;
  Tensor4D<const Cplx<T> *> amp, amp_dot;
  Tensor4D<const T *> phase, phase_dot, delay, delay_dot;
  Tensor3D<const T *> wf, gt;
  Tensor1D<const int *> sf, st;
  Tensor1D<const T *> dnu, freqs;
  const T *int_time;
  AnalyticOptions options;
  const bool *time_mask = nullptr;
  const bool *freq_mask = nullptr;

  TAB_H_D bool active(std::int64_t r, std::int64_t f, std::int64_t t) const {
    if constexpr (!std::is_same_v<T, float>) return true;
    return (!time_mask || time_mask[r * amp.shape[3] + t]) &&
           (!freq_mask || freq_mask[r * amp.shape[2] + f]);
  }
};

// Coefficients are laid out antenna-fast.
// There is one frequency-quadrature axis, but no time-quadrature axis.
TAB_H_D inline std::int64_t analytic_index(std::int64_t cell, std::int64_t r,
    std::int64_t u, std::int64_t m, std::int64_t ant, std::int64_t nr,
    std::int64_t nu, std::int64_t nm, std::int64_t na) {
  return ((((cell * nr + r) * nu + u) * nm + m) * na + ant);
}

// What a baseline contributes to its weights beyond the tables: the two
// antennas' delay difference in the four orders the closed form carries, and
// the difference of their centre phases. Named scalars, not an array indexed
// by a run-time path count -- that array lands in local memory, and this is
// the innermost thing the kernels do.
struct AnalyticPair {
  double tau, rate, curvature, jerk, phase;
};

template <typename T>
RI_ANALYTIC_INLINE double analytic_order(Tensor4D<const T *> delay, std::int64_t ant,
    std::int64_t r, std::int64_t t, int k) {
  return k < delay.shape[3] ? double(delay(ant, r, t, k)) : 0.;
}

// Straight from the data grid. A GPU block covers two antenna tiles and one
// cell, so it stages these instead (see the kernel); the CPU kernels and the
// bounds tests read them here.
template <typename T>
RI_ANALYTIC_INLINE AnalyticPair analytic_pair_of(AnalyticViews<T> v, std::int64_t p,
    std::int64_t q, std::int64_t r, std::int64_t f, std::int64_t t) {
  return {analytic_order(v.delay, p, r, t, 0) - analytic_order(v.delay, q, r, t, 0),
          analytic_order(v.delay, p, r, t, 1) - analytic_order(v.delay, q, r, t, 1),
          analytic_order(v.delay, p, r, t, 2) - analytic_order(v.delay, q, r, t, 2),
          analytic_order(v.delay, p, r, t, 3) - analytic_order(v.delay, q, r, t, 3),
          double(v.phase(p, r, f, t)) - double(v.phase(q, r, f, t))};
}

// What one unit of each delay order adds to the angles of the closed form at
// fine channel u: phi, a, b and c in turn. The cubic is dropped with its terms.
template <typename T>
RI_ANALYTIC_INLINE void analytic_delay_scales(AnalyticViews<T> v, std::int64_t f,
    std::int64_t u, double *s) {
  const double half = double(*v.int_time) / 2;
  const double nu = double(v.freqs(f)) + double(v.dnu(u));
  s[0] = two_pi_c<double>() * double(v.dnu(u));
  s[1] = two_pi_c<double>() * nu * half;
  s[2] = (two_pi_c<double>() / 2) * nu * half * half;
  s[3] = v.options.cubic_terms ? (two_pi_c<double>() / 6) * nu * half * half * half : 0;
}

// The pair's weights, or with Delay its kAnalyticDelayOrders rows of weight
// derivatives (see analytic_weights), the first of which is the weights.
template <bool Default, typename W, bool Delay = false, typename T>
RI_ANALYTIC_INLINE void analytic_pair_weights(AnalyticViews<T> v, AnalyticPair d,
    std::int64_t f, std::int64_t u, Cplx<W> *h) {
  double s[kAnalyticDelayOrders];
  analytic_delay_scales(v, f, u, s);
  analytic_weights<Default, W, Delay ? kAnalyticDelayOrders - 1 : 0>(
      int(v.gt.shape[2]), int(v.options.segments), int(v.options.terms),
      int(v.options.cubic_terms), s[1] * d.rate, s[2] * d.curvature, s[3] * d.jerk,
      d.phase + s[0] * d.tau, h);
}

template <typename T, typename W>
TAB_H_D inline Cplx<T> analytic_cast(Cplx<W> z) { return {T(z.re), T(z.im)}; }

template <typename T>
TAB_H_D inline Cplx<T> analytic_coefficient(AnalyticViews<T> v,
    Tensor4D<const Cplx<T> *> amp, std::int64_t ant, std::int64_t r,
    std::int64_t f, std::int64_t t, std::int64_t u, std::int64_t m) {
  // The stencil contraction: the frequency weights at fine channel u times
  // coefficient m of the time table, over the cell's stencil of data cells.
  const auto n_sf = v.wf.shape[1], n_st = v.gt.shape[1];
  const auto n_u = v.wf.shape[2], n_m = v.gt.shape[2];
  const T *wf = v.wf.ptr + f * n_sf * n_u, *gt = v.gt.ptr + t * n_st * n_m;
  const std::int64_t sf = v.sf(f), st = v.st(t);
  Cplx<T> a{0, 0};
  for (std::int64_t k = 0; k < n_sf; ++k) {
    const T wk = wf[k * n_u + u];
    for (std::int64_t l = 0; l < n_st; ++l) {
      const T w = wk * gt[l * n_m + m];
      const Cplx<T> c = amp(ant, r, sf + k, st + l);
      a.re += w * c.re;
      a.im += w * c.im;
    }
  }
  return a;
}

// JAX's complex transpose pairs without conjugating the cotangent. For
// V = H p conj(q), p_bar = g H conj(q), q_bar = conj(g H p).
//
// The phase enters every weight as the one factor exp(i (phase_p - phase_q)),
// so its derivative is the pair's own product turned by i. A JVP that carries
// the phase asks for that product through `primal` and gets it from the same
// pass over the weights as the tangent's. The delay's derivatives are the
// product against the further rows of weight derivatives (analytic_weights):
// with Orders rows in h, primal receives the product against each.
template <bool Default, typename W, int Orders = 1, typename T>
RI_ANALYTIC_INLINE Cplx<T> analytic_contract(const Cplx<T> *p, const Cplx<T> *q,
    const Cplx<T> *dp, const Cplx<T> *dq, const Cplx<W> *h,
    int count, std::int64_t stride, bool jvp, Cplx<T> *primal = nullptr) {
  constexpr int rows = AnalyticStorage<Default>::product;
  const int n = Default ? AnalyticStorage<Default>::coefficients : count;
  assert(n == count && n >= 1 && n <= AnalyticStorage<Default>::coefficients);
  Cplx<T> total{0, 0}, base[Orders] = {};
  RI_ANALYTIC_UNROLL
  for (int m = 0; m < 2 * n - 1; ++m) {
    Cplx<T> product{0, 0}, tangent{0, 0};
    RI_ANALYTIC_UNROLL
    for (int j = 0; j < n; ++j) {
      const int k = m - j;
      if (k < 0 || k >= n) continue;
      if (!jvp || primal)
        product = cadd(product, cmul(p[j * stride], cconj(q[k * stride])));
      if (jvp)
        tangent = cadd(tangent, cadd(cmul(dp[j * stride], cconj(q[k * stride])),
                                     cmul(p[j * stride], cconj(dq[k * stride]))));
    }
    const auto hm = analytic_cast<T, W>(h[m]);
    total = cadd(total, cmul(jvp ? tangent : product, hm));
    if (primal) {
      base[0] = cadd(base[0], cmul(product, hm));
      RI_ANALYTIC_UNROLL
      for (int o = 1; o < Orders; ++o)
        base[o] = cadd(base[o], cmul(product, analytic_cast<T, W>(h[o * rows + m])));
    }
  }
  if (primal) {
    RI_ANALYTIC_UNROLL
    for (int o = 0; o < Orders; ++o) primal[o] = base[o];
  }
  return total;
}

template <ffi::DataType A, ffi::DataType R>
ffi::Error analytic_validate(analytic_index_t a1, analytic_index_t a2,
    ffi::BufferR2<ffi::S32> pair, ffi::BufferR2<ffi::S32> tiles,
    ffi::Buffer<A, 4> amp, ffi::Buffer<A, 4> dot,
    ffi::Buffer<R, 4> phase, ffi::Buffer<R, 4> phase_dot, ffi::Buffer<R, 4> delay,
    ffi::Buffer<R, 4> delay_dot, ffi::Buffer<R, 3> wf, analytic_index_t sf,
    ffi::Buffer<R, 3> gt, analytic_index_t st, ffi::Buffer<R, 1> dnu,
    ffi::Buffer<R, 0> duration, ffi::Buffer<R, 1> freq, AnalyticOptions opt, bool cpu) {
  const auto a = amp.dimensions(), p = phase.dimensions(), d = delay.dimensions();
  const auto w = wf.dimensions(), g = gt.dimensions();
  const auto na = a[0], nr = a[1], nf = a[2], nt = a[3], nb = a1.dimensions()[0];
  const auto ntiles = analytic_tile_count(na);
  if (na < 1 || nr < 1 || nf < 1 || nt < 1 || a2.dimensions()[0] != nb ||
      !analytic_same_shape(amp, dot) || !analytic_same_shape(amp, phase) ||
      !analytic_same_shape(phase, phase_dot) || !analytic_same_shape(delay, delay_dot) ||
      d[0] != na || d[1] != nr || d[2] != nt || d[3] < 1 ||
      w[0] != nf || w[1] < 1 || w[1] > nf || w[2] < 1 ||
      g[0] != nt || g[1] < 1 || g[1] > nt || g[2] < 1 ||
      sf.dimensions()[0] != nf || st.dimensions()[0] != nt ||
      dnu.dimensions()[0] != w[2] || freq.dimensions()[0] != nf ||
      pair.dimensions()[0] != na || pair.dimensions()[1] != na ||
      tiles.dimensions()[0] != ntiles * (ntiles + 1) / 2 ||
      tiles.dimensions()[1] != kAnalyticTilePairs)
    return ffi::Error::InvalidArgument("Incompatible analytic signal, tangent, table, or baseline shapes");
  if (!analytic_configuration_fits(g[2], opt))
    return ffi::Error::InvalidArgument(
        "Analytic configuration exceeds compiled coefficient or moment capacity, or has invalid integration options");
  if (cpu) {
    if (!std::isfinite(*duration.typed_data()) || *duration.typed_data() <= 0)
      return ffi::Error::InvalidArgument("int_time must be finite and positive");
    for (std::int64_t b = 0; b < nb; ++b)
      if (a1.typed_data()[b] < 0 || a1.typed_data()[b] >= na ||
          a2.typed_data()[b] < 0 || a2.typed_data()[b] >= na)
        return ffi::Error::InvalidArgument("Baseline antenna out of range");
    for (std::int64_t f = 0; f < nf; ++f) {
      const auto s = sf.typed_data()[f];
      if (s < 0 || s > f || s + w[1] <= f || s + w[1] > nf)
        return ffi::Error::InvalidArgument("Frequency stencil must contain its cell and lie inside its axis");
    }
    for (std::int64_t t = 0; t < nt; ++t) {
      const auto s = st.typed_data()[t];
      if (s < 0 || s > t || s + g[1] <= t || s + g[1] > nt)
        return ffi::Error::InvalidArgument("Time stencil must contain its cell and lie inside its axis");
    }
  }
  return ffi::Error::Success();
}

template <typename T, ffi::DataType A, ffi::DataType R>
AnalyticViews<T> analytic_views(analytic_index_t a1, analytic_index_t a2,
    ffi::BufferR2<ffi::S32> pair, ffi::BufferR2<ffi::S32> tiles,
    ffi::Buffer<A, 4> amp, ffi::Buffer<A, 4> dot,
    ffi::Buffer<R, 4> phase, ffi::Buffer<R, 4> phase_dot, ffi::Buffer<R, 4> delay,
    ffi::Buffer<R, 4> delay_dot, ffi::Buffer<R, 3> wf, analytic_index_t sf,
    ffi::Buffer<R, 3> gt, analytic_index_t st, ffi::Buffer<R, 1> dnu,
    ffi::Buffer<R, 0> duration, ffi::Buffer<R, 1> freq, AnalyticOptions opt) {
  const auto a = amp.dimensions(), d = delay.dimensions();
  return {
    {a1.typed_data(), a1.dimensions()[0]}, {a2.typed_data(), a2.dimensions()[0]},
    {pair.typed_data(), a[0], a[0]}, {tiles.typed_data(), tiles.dimensions()[0], kAnalyticTilePairs},
    {reinterpret_cast<const Cplx<T> *>(amp.typed_data()), a[0], a[1], a[2], a[3]},
    {reinterpret_cast<const Cplx<T> *>(dot.typed_data()), a[0], a[1], a[2], a[3]},
    {phase.typed_data(), a[0], a[1], a[2], a[3]},
    {phase_dot.typed_data(), a[0], a[1], a[2], a[3]},
    {delay.typed_data(), d[0], d[1], d[2], d[3]},
    {delay_dot.typed_data(), d[0], d[1], d[2], d[3]},
    {wf.typed_data(), wf.dimensions()[0], wf.dimensions()[1], wf.dimensions()[2]},
    {gt.typed_data(), gt.dimensions()[0], gt.dimensions()[1], gt.dimensions()[2]},
    {sf.typed_data(), sf.dimensions()[0]}, {st.typed_data(), st.dimensions()[0]},
    {dnu.typed_data(), dnu.dimensions()[0]}, {freq.typed_data(), freq.dimensions()[0]},
    duration.typed_data(), opt};
}

} // namespace ri_kernels
