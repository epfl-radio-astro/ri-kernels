// The four analytic handlers per precision share one operand order, with a
// scalar duration in the time-offset slot: the forward, the signal JVP, the
// full JVP that carries the phase and delay tangents as well, and the
// transpose that returns the signal, phase and delay cotangents. Options are
// static FFI attributes; scratch_mb bounds the GPU coefficient scratch and the
// CPU handlers ignore it. delay_grad, on the last two, says whether the delay
// is differentiated: without it the full JVP ignores the delay tangent and
// the transpose writes a zero delay cotangent, and neither forms the further
// weight orders the delay's derivative needs.
// Included once by each platform with its execution context and dispatcher.
#define RI_ANALYTIC_NAME_I(kind, platform, precision) ri_rfi_analytic_vis##kind##_##platform##_##precision
#define RI_ANALYTIC_NAME_(kind, platform, precision) RI_ANALYTIC_NAME_I(kind, platform, precision)
#define RI_ANALYTIC_NAME(kind, precision) RI_ANALYTIC_NAME_(kind, RI_ANALYTIC_PLATFORM, precision)
#define RI_ANALYTIC_IMPL_I(kind, platform, precision) rfi_analytic_vis##kind##_##platform##_##precision##_impl
#define RI_ANALYTIC_IMPL_(kind, platform, precision) RI_ANALYTIC_IMPL_I(kind, platform, precision)
#define RI_ANALYTIC_IMPL(kind, precision) RI_ANALYTIC_IMPL_(kind, RI_ANALYTIC_PLATFORM, precision)

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_fwd, f32)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f32_t amp,
    analytic_real4_f32_t phase,
    analytic_real4_f32_t delay,
    analytic_real3_f32_t wf,
    analytic_index_t sf,
    analytic_real3_f32_t gt,
    analytic_index_t st,
    analytic_real1_f32_t dnu,
    ffi::BufferR0<ffi::F32> duration,
    analytic_real1_f32_t freq,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR3<ffi::C64>> out,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb) {
  return RI_ANALYTIC_DISPATCH<0, float, ffi::C64, ffi::F32>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, amp, phase, phase, delay, delay,
      wf, sf, gt, st, dnu, duration, freq, *out, out, nullptr, nullptr, segments, terms, cubic_terms,
      scratch_mb, false, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_fwd, f32)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_fwd, f32),
    RI_ANALYTIC_IMPL(_fwd, f32), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f32_t>()
        .Arg<ffi::BufferR0<ffi::F32>>()
        .Arg<analytic_real1_f32_t>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C64>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_jvp, f32)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f32_t amp,
    analytic_amp_f32_t dot,
    analytic_real4_f32_t phase,
    analytic_real4_f32_t delay,
    analytic_real3_f32_t wf,
    analytic_index_t sf,
    analytic_real3_f32_t gt,
    analytic_index_t st,
    analytic_real1_f32_t dnu,
    ffi::BufferR0<ffi::F32> duration,
    analytic_real1_f32_t freq,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR3<ffi::C64>> out,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb) {
  return RI_ANALYTIC_DISPATCH<1, float, ffi::C64, ffi::F32>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, dot, phase, phase, delay, delay,
      wf, sf, gt, st, dnu, duration, freq, *out, out, nullptr, nullptr, segments, terms, cubic_terms,
      scratch_mb, false, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_jvp, f32)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_jvp, f32),
    RI_ANALYTIC_IMPL(_jvp, f32), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f32_t>()
        .Arg<analytic_amp_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f32_t>()
        .Arg<ffi::BufferR0<ffi::F32>>()
        .Arg<analytic_real1_f32_t>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C64>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_full_jvp, f32)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f32_t amp,
    analytic_amp_f32_t dot,
    analytic_real4_f32_t phase,
    analytic_real4_f32_t phase_dot,
    analytic_real4_f32_t delay,
    analytic_real4_f32_t delay_dot,
    analytic_real3_f32_t wf,
    analytic_index_t sf,
    analytic_real3_f32_t gt,
    analytic_index_t st,
    analytic_real1_f32_t dnu,
    ffi::BufferR0<ffi::F32> duration,
    analytic_real1_f32_t freq,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR3<ffi::C64>> out,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb, std::int64_t delay_grad) {
  return RI_ANALYTIC_DISPATCH<2, float, ffi::C64, ffi::F32>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, dot, phase, phase_dot, delay, delay_dot,
      wf, sf, gt, st, dnu, duration, freq, *out, out, nullptr, nullptr, segments, terms, cubic_terms,
      scratch_mb, delay_grad != 0, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_full_jvp, f32)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_full_jvp, f32),
    RI_ANALYTIC_IMPL(_full_jvp, f32), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f32_t>()
        .Arg<analytic_amp_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f32_t>()
        .Arg<ffi::BufferR0<ffi::F32>>()
        .Arg<analytic_real1_f32_t>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C64>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb")
        .Attr<std::int64_t>("delay_grad"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_full_transpose, f32)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f32_t amp,
    analytic_real4_f32_t phase,
    analytic_real4_f32_t delay,
    analytic_real3_f32_t wf,
    analytic_index_t sf,
    analytic_real3_f32_t gt,
    analytic_index_t st,
    analytic_real1_f32_t dnu,
    ffi::BufferR0<ffi::F32> duration,
    analytic_real1_f32_t freq,
    ffi::BufferR3<ffi::C64> cot,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR4<ffi::C64>> out,
    ffi::Result<ffi::BufferR4<ffi::F32>> phase_bar,
    ffi::Result<ffi::BufferR4<ffi::F32>> delay_bar,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb, std::int64_t delay_grad) {
  return RI_ANALYTIC_DISPATCH<3, float, ffi::C64, ffi::F32>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, amp, phase, phase, delay, delay,
      wf, sf, gt, st, dnu, duration, freq, cot, out, &phase_bar, &delay_bar, segments, terms,
      cubic_terms, scratch_mb, delay_grad != 0, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_full_transpose, f32)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_full_transpose, f32),
    RI_ANALYTIC_IMPL(_full_transpose, f32), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real4_f32_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f32_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f32_t>()
        .Arg<ffi::BufferR0<ffi::F32>>()
        .Arg<analytic_real1_f32_t>()
        .Arg<ffi::BufferR3<ffi::C64>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR4<ffi::C64>>()
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb")
        .Attr<std::int64_t>("delay_grad"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_fwd, f64)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f64_t amp,
    analytic_real4_f64_t phase,
    analytic_real4_f64_t delay,
    analytic_real3_f64_t wf,
    analytic_index_t sf,
    analytic_real3_f64_t gt,
    analytic_index_t st,
    analytic_real1_f64_t dnu,
    ffi::BufferR0<ffi::F64> duration,
    analytic_real1_f64_t freq,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR3<ffi::C128>> out,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb) {
  return RI_ANALYTIC_DISPATCH<0, double, ffi::C128, ffi::F64>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, amp, phase, phase, delay, delay,
      wf, sf, gt, st, dnu, duration, freq, *out, out, nullptr, nullptr, segments, terms, cubic_terms,
      scratch_mb, false, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_fwd, f64)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_fwd, f64),
    RI_ANALYTIC_IMPL(_fwd, f64), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f64_t>()
        .Arg<ffi::BufferR0<ffi::F64>>()
        .Arg<analytic_real1_f64_t>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C128>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_jvp, f64)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f64_t amp,
    analytic_amp_f64_t dot,
    analytic_real4_f64_t phase,
    analytic_real4_f64_t delay,
    analytic_real3_f64_t wf,
    analytic_index_t sf,
    analytic_real3_f64_t gt,
    analytic_index_t st,
    analytic_real1_f64_t dnu,
    ffi::BufferR0<ffi::F64> duration,
    analytic_real1_f64_t freq,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR3<ffi::C128>> out,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb) {
  return RI_ANALYTIC_DISPATCH<1, double, ffi::C128, ffi::F64>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, dot, phase, phase, delay, delay,
      wf, sf, gt, st, dnu, duration, freq, *out, out, nullptr, nullptr, segments, terms, cubic_terms,
      scratch_mb, false, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_jvp, f64)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_jvp, f64),
    RI_ANALYTIC_IMPL(_jvp, f64), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f64_t>()
        .Arg<analytic_amp_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f64_t>()
        .Arg<ffi::BufferR0<ffi::F64>>()
        .Arg<analytic_real1_f64_t>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C128>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_full_jvp, f64)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f64_t amp,
    analytic_amp_f64_t dot,
    analytic_real4_f64_t phase,
    analytic_real4_f64_t phase_dot,
    analytic_real4_f64_t delay,
    analytic_real4_f64_t delay_dot,
    analytic_real3_f64_t wf,
    analytic_index_t sf,
    analytic_real3_f64_t gt,
    analytic_index_t st,
    analytic_real1_f64_t dnu,
    ffi::BufferR0<ffi::F64> duration,
    analytic_real1_f64_t freq,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR3<ffi::C128>> out,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb, std::int64_t delay_grad) {
  return RI_ANALYTIC_DISPATCH<2, double, ffi::C128, ffi::F64>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, dot, phase, phase_dot, delay, delay_dot,
      wf, sf, gt, st, dnu, duration, freq, *out, out, nullptr, nullptr, segments, terms, cubic_terms,
      scratch_mb, delay_grad != 0, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_full_jvp, f64)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_full_jvp, f64),
    RI_ANALYTIC_IMPL(_full_jvp, f64), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f64_t>()
        .Arg<analytic_amp_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f64_t>()
        .Arg<ffi::BufferR0<ffi::F64>>()
        .Arg<analytic_real1_f64_t>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C128>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb")
        .Attr<std::int64_t>("delay_grad"));

RI_ANALYTIC_RETURN RI_ANALYTIC_IMPL(_full_transpose, f64)(
    RI_ANALYTIC_CONTEXT,
    analytic_index_t a1,
    analytic_index_t a1_sorter,
    analytic_index_t a1_start,
    analytic_index_t a2,
    analytic_index_t a2_sorter,
    analytic_index_t a2_start,
    ffi::BufferR2<ffi::S32> pair,
    ffi::BufferR2<ffi::S32> tiles,
    analytic_amp_f64_t amp,
    analytic_real4_f64_t phase,
    analytic_real4_f64_t delay,
    analytic_real3_f64_t wf,
    analytic_index_t sf,
    analytic_real3_f64_t gt,
    analytic_index_t st,
    analytic_real1_f64_t dnu,
    ffi::BufferR0<ffi::F64> duration,
    analytic_real1_f64_t freq,
    ffi::BufferR3<ffi::C128> cot,
    std::optional<ffi::BufferR2<ffi::PRED>> time_mask,
    std::optional<ffi::BufferR2<ffi::PRED>> freq_mask,
    ffi::Result<ffi::BufferR4<ffi::C128>> out,
    ffi::Result<ffi::BufferR4<ffi::F64>> phase_bar,
    ffi::Result<ffi::BufferR4<ffi::F64>> delay_bar,
    std::int64_t segments, std::int64_t terms, std::int64_t cubic_terms,
    std::int64_t scratch_mb, std::int64_t delay_grad) {
  return RI_ANALYTIC_DISPATCH<3, double, ffi::C128, ffi::F64>(
      RI_ANALYTIC_CONTEXT_PASS, a1, a2, pair, tiles, amp, amp, phase, phase, delay, delay,
      wf, sf, gt, st, dnu, duration, freq, cot, out, &phase_bar, &delay_bar, segments, terms,
      cubic_terms, scratch_mb, delay_grad != 0, time_mask, freq_mask);
}
extern "C" RI_KERNELS_API XLA_FFI_Error *RI_ANALYTIC_NAME(_full_transpose, f64)(XLA_FFI_CallFrame *);
XLA_FFI_DEFINE_HANDLER_SYMBOL(RI_ANALYTIC_NAME(_full_transpose, f64),
    RI_ANALYTIC_IMPL(_full_transpose, f64), ffi::Ffi::Bind() RI_ANALYTIC_CONTEXT_BIND
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_index_t>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<analytic_amp_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real4_f64_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real3_f64_t>()
        .Arg<analytic_index_t>()
        .Arg<analytic_real1_f64_t>()
        .Arg<ffi::BufferR0<ffi::F64>>()
        .Arg<analytic_real1_f64_t>()
        .Arg<ffi::BufferR3<ffi::C128>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .OptionalArg<ffi::BufferR2<ffi::PRED>>()
        .Ret<ffi::BufferR4<ffi::C128>>()
        .Ret<ffi::BufferR4<ffi::F64>>()
        .Ret<ffi::BufferR4<ffi::F64>>()
        .Attr<std::int64_t>("segments")
        .Attr<std::int64_t>("terms")
        .Attr<std::int64_t>("cubic_terms")
        .Attr<std::int64_t>("scratch_mb")
        .Attr<std::int64_t>("delay_grad"));
