/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"

/*
 * Guard expensive exclusive slices whose outputs are annihilated when a
 * subgroup-uniform or zero-clamped float scale factor `s` is zero:
 *
 *   r_j = p_j * y_j                  (p_j in multiplicative closure Z(s))
 *   r_j = ffma(p_j, y_j, c_j)
 *   r_j = ffma(p_j, y_j - d_j, d_j)  (fast-math linear blend)
 *   r_j = p_j * max(y_j, u_j)        (1-hop max/bcsel(flt/fge) for proven
 *                                     finite non-negative y_j)
 *
 * When `fneu(s, 0.0)` is false, `s` is +0.0 or -0.0 (never NaN, since
 * `fneu(NaN, 0.0)` is true), so every `p_j` in Z(s) evaluates to
 * {+0.0, -0.0, NaN}.
 *
 * Replacing `y_j` with `+0.0` via:
 *
 *   if (fneu(s, 0.0)) { Slice(y); }
 *   y_phi_j = phi(y_j, +0.0);
 *
 * is semantics-preserving:
 *   - under fast-math (!exact && !preserve_sz_inf_nan): always;
 *   - under exact / preserve_inf / preserve_nan (without preserve_sz): when
 *     `y_j` is proven finite (never NaN or +-Inf);
 *   - under preserve_signed_zero (even exact + preserve:sz,inf,nan): when
 *     `y_j` is proven finite, non-negative, and sign-bit-0 (`[+0.0, hi]`,
 *     cannot be -0.0), so `sign(p_j * y_j) == sign(p_j * +0.0)` and
 *     `NaN * y_j == NaN == NaN * +0.0`.
 *
 * For 1-hop `max(y_j, u_j)` / `bcsel(flt(y_j, u_j), u_j, y_j)` /
 * `bcsel(fge(y_j, u_j), y_j, u_j)` whose uses are all Form 1/3 products with
 * Z(s), replacing finite non-negative sign-bit-0 `y_j` with `+0.0` is
 * bit-for-bit identical for every IEEE-754 class of `u_j` (including NaN,
 * +-Inf, negative, and -0.0).
 *
 * When a fragment block contains inline-blended tile operations
 * (`load_local_pixel_agx` .. `store_local_pixel_agx`), placing the guard
 * ahead of the first tile operation (hoisting any pure ALU needed for `s`)
 * keeps all tile operations in the final reconverged block so the hardware
 * pixel-interlock blend protocol stays intact.
 */

#define AGX_GZS_MAX_CANDIDATES  48
#define AGX_GZS_MAX_ZSET        32
#define AGX_GZS_MAX_CONSUMERS   24
#define AGX_GZS_MAX_Y_SRCS      4
#define AGX_GZS_MAX_UNIQUE_Y    8
#define AGX_GZS_MAX_SLICE       256
#define AGX_GZS_INTERVAL_CACHE  64

/* Per-instruction pass_flags within a single block */
#define FLAG_CONSUMER        (1u << 0)
#define FLAG_CAND            (1u << 1)
#define FLAG_IN_SLICE        (1u << 2)
#define FLAG_HOIST_BEFORE_IF (1u << 3)
#define FLAG_DEP_AFTER_INS   (1u << 4)
#define FLAG_IN_ZSET         (1u << 5)

struct float_interval {
   bool finite;
   double lo;
   double hi;
   bool may_be_neg_zero;
};

struct interval_cache_entry {
   nir_scalar key;
   struct float_interval val;
};

struct interval_ctx {
   struct interval_cache_entry entries[AGX_GZS_INTERVAL_CACHE];
   unsigned count;
};

struct gzs_consumer {
   nir_instr *root;
   nir_instr *first_instr;
   nir_scalar y;
   nir_alu_src *y_srcs[AGX_GZS_MAX_Y_SRCS];
   unsigned num_y_srcs;
};

struct gzs_cost {
   unsigned total_instrs;
   unsigned tex;
   unsigned loads;
   unsigned sfu;
   unsigned alu;
};

static inline bool
is_scalar_float_def(const nir_def *def)
{
   return def->num_components == 1 &&
          (def->bit_size == 16 || def->bit_size == 32);
}

static inline bool
alu_is_fast_math(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

static inline double
float_max_safe_mag(unsigned bit_size)
{
   return bit_size == 16 ? 65000.0 : 3.0e38;
}

static inline bool
scalar_is_float_const(nir_scalar s, double val)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;
   return nir_scalar_as_float(s) == val;
}

static inline bool
def_has_single_instr_use(const nir_def *def, const nir_instr *user)
{
   if (!list_is_singular(&def->uses))
      return false;
   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   return !nir_src_is_if(use) && nir_src_use_instr(use) == user;
}

static bool
is_tile_or_zs_intrinsic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_load_sample_groups_agx:
   case nir_intrinsic_store_zs_agx:
   case nir_intrinsic_zs_transaction_agx:
      return true;
   default:
      return false;
   }
}

static bool
is_non_aliasing_shader_store(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_store_zs_agx:
   case nir_intrinsic_zs_transaction_agx:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_export_agx:
      return true;
   default:
      return false;
   }
}

/* Any instruction across which we must not hoist slice ops or scale cones
 * (discards, terminates, barriers, fences, interlocks, memory writes/atomics,
 * calls, or other side-effecting ops outside tile/output exports). */
static bool
is_hoist_barrier_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   if (is_non_aliasing_shader_store(op))
      return false;

   switch (op) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_sample_mask_agx:
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
      return true;
   default:
      return !(nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE);
   }
}

/* Any instruction past which we must not sink memory/texture reads from before
 * `insert_before` (memory writes, atomics, fences, barriers, interlocks, calls).
 */
static bool
is_mem_sink_barrier_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   if (is_non_aliasing_shader_store(op))
      return false;

   switch (op) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_sample_mask_agx:
      return false;
   default:
      return !(nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE);
   }
}

static bool
is_readonly_reorderable_load(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_ubo: {
      enum gl_access_qualifier access = nir_intrinsic_has_access(intr)
                                           ? nir_intrinsic_access(intr)
                                           : 0;
      return !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }
   case nir_intrinsic_load_agx: {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      return (access & ACCESS_CAN_REORDER) && (access & ACCESS_NON_WRITEABLE) &&
             !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }
   default:
      return false;
   }
}

static bool
instr_reads_memory_or_tex(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return true;
   if (instr->type == nir_instr_type_intrinsic)
      return is_readonly_reorderable_load(nir_instr_as_intrinsic(instr));
   return false;
}

static bool
is_explicit_deriv_free_tex(const nir_tex_instr *tex)
{
   if (nir_tex_instr_has_implicit_derivative(tex))
      return false;

   switch (tex->op) {
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
      return true;
   default:
      return false;
   }
}

static bool
instr_is_pure_hoistable(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   default:
      return false;
   }
}

static bool
instr_can_move_into_guard(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_tex:
      return is_explicit_deriv_free_tex(nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         return is_readonly_reorderable_load(intr);
      }
   }
   default:
      return false;
   }
}

/* Bounded interval + signed-zero prover for IEEE-754 finiteness and
 * non-negative sign-bit-0 guarantees, using outward rounding to target `bs`
 * so cancellation chains in fp16/fp32 cannot produce false positivity proofs.
 */
static struct float_interval
interval_unknown(void)
{
   return (struct float_interval){ .finite = false };
}

static double
round_down_fp(double x, unsigned bs)
{
   if (x == 0.0)
      return 0.0;
   if (!isfinite(x))
      return x;

   if (bs == 32) {
      float f = (float)x;
      if ((double)f > x)
         f = nextafterf(f, -INFINITY);
      return (double)f;
   }

   if (fabs(x) > 65504.0)
      return x < 0.0 ? -INFINITY : 65504.0;

   uint16_t h = _mesa_float_to_half((float)x);
   double d = (double)_mesa_half_to_float(h);
   if (d > x) {
      if (h == 0x0000 || h == 0x8000)
         h = 0x8001;
      else if (h & 0x8000)
         h++;
      else
         h--;
      d = (double)_mesa_half_to_float(h);
   }
   return d;
}

static double
round_up_fp(double x, unsigned bs)
{
   if (x == 0.0)
      return 0.0;
   if (!isfinite(x))
      return x;

   if (bs == 32) {
      float f = (float)x;
      if ((double)f < x)
         f = nextafterf(f, INFINITY);
      return (double)f;
   }

   if (fabs(x) > 65504.0)
      return x > 0.0 ? INFINITY : -65504.0;

   uint16_t h = _mesa_float_to_half((float)x);
   double d = (double)_mesa_half_to_float(h);
   if (d < x) {
      if (h == 0x0000 || h == 0x8000)
         h = 0x0001;
      else if (h & 0x8000)
         h--;
      else
         h++;
      d = (double)_mesa_half_to_float(h);
   }
   return d;
}

static struct float_interval
interval_add(struct float_interval a, struct float_interval b, unsigned bs)
{
   if (!a.finite || !b.finite)
      return interval_unknown();

   double raw_lo = a.lo + b.lo;
   double raw_hi = a.hi + b.hi;
   if (a.lo != 0.0 && b.lo != 0.0)
      raw_lo = nextafter(raw_lo, -INFINITY);
   if (a.hi != 0.0 && b.hi != 0.0)
      raw_hi = nextafter(raw_hi, INFINITY);

   double lo = round_down_fp(raw_lo, bs);
   double hi = round_up_fp(raw_hi, bs);
   if (a.lo >= 0.0 && b.lo >= 0.0 && lo < 0.0)
      lo = 0.0;

   double lim = float_max_safe_mag(bs);
   if (!isfinite(lo) || !isfinite(hi) || fabs(lo) > lim || fabs(hi) > lim)
      return interval_unknown();

   bool neg_zero;
   if (a.lo >= 0.0 && b.lo >= 0.0) {
      neg_zero = a.may_be_neg_zero && b.may_be_neg_zero;
   } else {
      /* Conservatively allow -0.0 whenever cancellation or signed-zero
       * addition could occur under any rounding mode. */
      neg_zero = (lo <= 0.0 && hi >= 0.0);
   }

   return (struct float_interval){
      .finite = true,
      .lo = lo,
      .hi = hi,
      .may_be_neg_zero = neg_zero,
   };
}

static struct float_interval
interval_mul(struct float_interval a, struct float_interval b, unsigned bs)
{
   if (!a.finite || !b.finite)
      return interval_unknown();

   double p0 = a.lo * b.lo;
   double p1 = a.lo * b.hi;
   double p2 = a.hi * b.lo;
   double p3 = a.hi * b.hi;
   double lo = round_down_fp(fmin(fmin(p0, p1), fmin(p2, p3)), bs);
   double hi = round_up_fp(fmax(fmax(p0, p1), fmax(p2, p3)), bs);
   if (a.lo >= 0.0 && b.lo >= 0.0 && lo < 0.0)
      lo = 0.0;

   double lim = float_max_safe_mag(bs);
   if (!isfinite(lo) || !isfinite(hi) || fabs(lo) > lim || fabs(hi) > lim)
      return interval_unknown();

   bool pos_sign_only = a.lo >= 0.0 && !a.may_be_neg_zero &&
                        b.lo >= 0.0 && !b.may_be_neg_zero;
   bool strictly_pos = (a.lo > 0.0 && b.lo > 0.0) || (a.hi < 0.0 && b.hi < 0.0);
   bool neg_zero = !(pos_sign_only || strictly_pos);

   return (struct float_interval){
      .finite = true,
      .lo = lo,
      .hi = hi,
      .may_be_neg_zero = neg_zero,
   };
}

static struct float_interval
eval_float_interval(struct interval_ctx *ictx, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return interval_unknown();

   for (unsigned i = 0; i < ictx->count; ++i) {
      if (nir_scalar_equal(ictx->entries[i].key, s))
         return ictx->entries[i].val;
   }

   struct float_interval res = interval_unknown();
   unsigned bs = s.def->bit_size;

   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      if (isfinite(v)) {
         res = (struct float_interval){
            .finite = true,
            .lo = v,
            .hi = v,
            .may_be_neg_zero = (v == 0.0 && signbit(v)),
         };
      }
   } else if (depth > 0) {
      nir_instr *instr = nir_def_instr(s.def);
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         bool is_sample = tex->op == nir_texop_tex || tex->op == nir_texop_txl ||
                          tex->op == nir_texop_txb || tex->op == nir_texop_txd ||
                          tex->op == nir_texop_tg4;
         if (is_sample && tex->is_shadow && !tex->is_sparse &&
             nir_alu_type_get_base_type(tex->dest_type) == nir_type_float) {
            res = (struct float_interval){
               .finite = true,
               .lo = 0.0,
               .hi = 1.0,
               .may_be_neg_zero = false,
            };
         }
      } else if (instr->type == nir_instr_type_alu) {
         nir_op op = nir_scalar_alu_op(s);
         switch (op) {
         case nir_op_fsat: {
            /* On AGX hardware, 32-bit .sat clamps -0.0, <0, and NaN to +0.0,
             * whereas 16-bit fsat does not guarantee +0.0 for -0.0 inputs. */
            bool nz = false;
            if (bs != 32) {
               struct float_interval a =
                  eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                      depth - 1);
               nz = !a.finite || a.lo < 0.0 || a.may_be_neg_zero;
            }
            res = (struct float_interval){
               .finite = true,
               .lo = 0.0,
               .hi = 1.0,
               .may_be_neg_zero = nz,
            };
            break;
         }
         case nir_op_fadd: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            struct float_interval b =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 1),
                                   depth - 1);
            res = interval_add(a, b, bs);
            break;
         }
         case nir_op_fmul: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            struct float_interval b =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 1),
                                   depth - 1);
            res = interval_mul(a, b, bs);
            break;
         }
         case nir_op_ffma: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            struct float_interval b =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 1),
                                   depth - 1);
            struct float_interval c =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 2),
                                   depth - 1);
            res = interval_add(interval_mul(a, b, bs), c, bs);
            break;
         }
         case nir_op_fabs: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            if (a.finite) {
               double lo = (a.lo <= 0.0 && a.hi >= 0.0)
                              ? 0.0
                              : fmin(fabs(a.lo), fabs(a.hi));
               double hi = fmax(fabs(a.lo), fabs(a.hi));
               res = (struct float_interval){
                  .finite = true,
                  .lo = lo,
                  .hi = hi,
                  .may_be_neg_zero = false,
               };
            }
            break;
         }
         case nir_op_fneg: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            if (a.finite) {
               res = (struct float_interval){
                  .finite = true,
                  .lo = -a.hi,
                  .hi = -a.lo,
                  .may_be_neg_zero = (a.lo <= 0.0 && a.hi >= 0.0),
               };
            }
            break;
         }
         case nir_op_fmin:
         case nir_op_fmin_agx: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            struct float_interval b =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 1),
                                   depth - 1);
            if (a.finite && b.finite) {
               double lo = fmin(a.lo, b.lo);
               double hi = fmin(a.hi, b.hi);
               res = (struct float_interval){
                  .finite = true,
                  .lo = lo,
                  .hi = hi,
                  .may_be_neg_zero = a.may_be_neg_zero || b.may_be_neg_zero,
               };
            }
            break;
         }
         case nir_op_fmax:
         case nir_op_fmax_agx: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            struct float_interval b =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 1),
                                   depth - 1);
            if (a.finite && b.finite) {
               double lo = fmax(a.lo, b.lo);
               double hi = fmax(a.hi, b.hi);
               bool nz = (lo <= 0.0) &&
                         (a.may_be_neg_zero || b.may_be_neg_zero);
               res = (struct float_interval){
                  .finite = true,
                  .lo = lo,
                  .hi = hi,
                  .may_be_neg_zero = nz,
               };
            }
            break;
         }
         case nir_op_bcsel: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 1),
                                   depth - 1);
            struct float_interval b =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 2),
                                   depth - 1);
            if (a.finite && b.finite) {
               res = (struct float_interval){
                  .finite = true,
                  .lo = fmin(a.lo, b.lo),
                  .hi = fmax(a.hi, b.hi),
                  .may_be_neg_zero = a.may_be_neg_zero || b.may_be_neg_zero,
               };
            }
            break;
         }
         case nir_op_f2f16:
         case nir_op_f2f16_rtne:
         case nir_op_f2f16_rtz: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            if (a.finite && fabs(a.lo) <= 65000.0 && fabs(a.hi) <= 65000.0) {
               double lo = round_down_fp(a.lo, 16);
               double hi = round_up_fp(a.hi, 16);
               if (isfinite(lo) && isfinite(hi) && fabs(lo) <= 65000.0 &&
                   fabs(hi) <= 65000.0) {
                  res = (struct float_interval){
                     .finite = true,
                     .lo = lo,
                     .hi = hi,
                     .may_be_neg_zero = a.may_be_neg_zero || a.lo < 0.0,
                  };
               }
            }
            break;
         }
         case nir_op_f2f32:
            res = eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                      depth - 1);
            break;
         case nir_op_fexp2: {
            struct float_interval a =
               eval_float_interval(ictx, nir_scalar_chase_alu_src(s, 0),
                                   depth - 1);
            double hi_lim = bs == 16 ? 15.0 : 120.0;
            if (a.finite && a.hi <= hi_lim) {
               double hi = round_up_fp(exp2(a.hi) * 1.01, bs);
               if (isfinite(hi) && hi <= float_max_safe_mag(bs)) {
                  res = (struct float_interval){
                     .finite = true,
                     .lo = 0.0,
                     .hi = hi,
                     .may_be_neg_zero = false,
                  };
               }
            }
            break;
         }
         case nir_op_u2f32: {
            unsigned src_bs = nir_scalar_chase_alu_src(s, 0).def->bit_size;
            if (src_bs <= 32) {
               res = (struct float_interval){
                  .finite = true,
                  .lo = 0.0,
                  .hi = ldexp(1.0, (int)src_bs),
                  .may_be_neg_zero = false,
               };
            }
            break;
         }
         case nir_op_u2f16: {
            unsigned src_bs = nir_scalar_chase_alu_src(s, 0).def->bit_size;
            if (src_bs <= 8) {
               res = (struct float_interval){
                  .finite = true,
                  .lo = 0.0,
                  .hi = 255.0,
                  .may_be_neg_zero = false,
               };
            }
            break;
         }
         default:
            break;
         }
      }
   }

   if (ictx->count < AGX_GZS_INTERVAL_CACHE) {
      ictx->entries[ictx->count++] = (struct interval_cache_entry){
         .key = s,
         .val = res,
      };
   }

   return res;
}

/* Match `1.0 - t` (i.e. `fadd(1.0, fneg(t))` in either operand order). */
static bool
match_one_minus(nir_scalar s, nir_scalar *t_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fadd)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
      if (!scalar_is_float_const(c, 1.0))
         continue;
      if (nir_scalar_is_alu(other) &&
          nir_scalar_alu_op(other) == nir_op_fneg) {
         *t_out = nir_scalar_chase_alu_src(other, 0);
         return !nir_scalar_is_const(*t_out);
      }
   }
   return false;
}

static bool scalar_is_clamped_at_one(nir_scalar s, unsigned depth);

/* Heuristic: returns true when `s` is clamped to exact 0.0 over a region of
 * inputs (fsat, fmax(..., 0), bcsel(..., 0), product/narrowing of zeroable,
 * or 1 - clamped_at_1). */
static bool
scalar_is_clamped_at_zero(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s) || !nir_scalar_is_alu(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_fsat:
      return true;
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
   case nir_op_fneg:
   case nir_op_fabs:
      return scalar_is_clamped_at_zero(nir_scalar_chase_alu_src(s, 0),
                                       depth - 1);
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_float_const(s0, 0.0) || scalar_is_float_const(s1, 0.0))
         return true;
      return scalar_is_clamped_at_zero(s0, depth - 1) &&
             scalar_is_clamped_at_zero(s1, depth - 1);
   }
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_clamped_at_zero(s0, depth - 1) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_float(s1) > 0.0) ||
           scalar_is_clamped_at_zero(s1, depth - 1)))
         return true;
      if (scalar_is_clamped_at_zero(s1, depth - 1) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_float(s0) > 0.0) ||
           scalar_is_clamped_at_zero(s0, depth - 1)))
         return true;
      return false;
   }
   case nir_op_bcsel: {
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_float_const(s1, 0.0) ||
             scalar_is_float_const(s2, 0.0) ||
             scalar_is_clamped_at_zero(s1, depth - 1) ||
             scalar_is_clamped_at_zero(s2, depth - 1);
   }
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_clamped_at_zero(s0, depth - 1) ||
             scalar_is_clamped_at_zero(s1, depth - 1);
   }
   case nir_op_fadd: {
      nir_scalar inner;
      return match_one_minus(s, &inner) &&
             scalar_is_clamped_at_one(inner, depth - 1);
   }
   default:
      return false;
   }
}

static bool
scalar_is_clamped_at_one(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s) || !nir_scalar_is_alu(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_fsat:
      return true;
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
      return scalar_is_clamped_at_one(nir_scalar_chase_alu_src(s, 0),
                                      depth - 1);
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_float_const(s0, 1.0) || scalar_is_float_const(s1, 1.0))
         return true;
      return scalar_is_clamped_at_one(s0, depth - 1) &&
             scalar_is_clamped_at_one(s1, depth - 1);
   }
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_clamped_at_one(s0, depth - 1) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_float(s1) < 1.0) ||
           scalar_is_clamped_at_one(s1, depth - 1)))
         return true;
      if (scalar_is_clamped_at_one(s1, depth - 1) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_float(s0) < 1.0) ||
           scalar_is_clamped_at_one(s0, depth - 1)))
         return true;
      return false;
   }
   case nir_op_bcsel: {
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_float_const(s1, 1.0) ||
             scalar_is_float_const(s2, 1.0) ||
             scalar_is_clamped_at_one(s1, depth - 1) ||
             scalar_is_clamped_at_one(s2, depth - 1);
   }
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_clamped_at_one(s0, depth - 1) &&
             scalar_is_clamped_at_one(s1, depth - 1);
   }
   case nir_op_fadd: {
      nir_scalar inner;
      return match_one_minus(s, &inner) &&
             scalar_is_clamped_at_zero(inner, depth - 1);
   }
   default:
      return false;
   }
}

static bool
scalar_is_candidate_scale(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;
   if (!s.def->divergent)
      return true;
   return scalar_is_clamped_at_zero(s, 6);
}

/* Returns true if `cand` is a multiplicative descendant of `base`
 * (so `cand == 0` is a superset of `base == 0`, preferring the tighter
 * product when both guard the exact same slice cost). */
static bool
scalar_is_mul_descendant(nir_scalar cand, nir_scalar base, unsigned depth)
{
   if (depth == 0)
      return false;

   cand = nir_scalar_chase_movs(cand);
   base = nir_scalar_chase_movs(base);
   if (nir_scalar_equal(cand, base))
      return true;
   if (!nir_scalar_is_alu(cand))
      return false;

   nir_op op = nir_scalar_alu_op(cand);
   if (op == nir_op_fmul) {
      return scalar_is_mul_descendant(nir_scalar_chase_alu_src(cand, 0), base,
                                      depth - 1) ||
             scalar_is_mul_descendant(nir_scalar_chase_alu_src(cand, 1), base,
                                      depth - 1);
   }
   if (op == nir_op_fneg || op == nir_op_fabs || op == nir_op_fsat ||
       op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
       op == nir_op_f2f16_rtz || op == nir_op_f2f32) {
      return scalar_is_mul_descendant(nir_scalar_chase_alu_src(cand, 0), base,
                                      depth - 1);
   }
   return false;
}

/* Check whether an enclosing nir_if already proves s != 0.0 so fixpoint
 * iterations never nest redundant guards. */
static bool
enclosing_if_proves_nonzero(nir_block *block, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   nir_scalar s_unwidened = s;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_f2f32)
      s_unwidened = nir_scalar_chase_alu_src(s, 0);

   nir_cf_node *child = &block->cf_node;
   for (nir_cf_node *parent = child->parent; parent;
        child = parent, parent = parent->parent) {
      if (parent->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(parent);
      bool in_then = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child) {
            in_then = true;
            break;
         }
      }

      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      while (nir_scalar_is_alu(cond) &&
             nir_scalar_alu_op(cond) == nir_op_inot) {
         in_then = !in_then;
         cond = nir_scalar_chase_alu_src(cond, 0);
      }

      if (!nir_scalar_is_alu(cond))
         continue;

      nir_op op = nir_scalar_alu_op(cond);
      if (op == nir_op_ine || op == nir_op_ieq) {
         /* Recognize bit-exact non-zero guard `ine(iand(s, 0x7fffffff/0x7fff), 0)`
          * emitted under denorm-preserve modes. */
         bool nonzero_branch = (op == nir_op_ine) ? in_then : !in_then;
         if (!nonzero_branch)
            continue;
         nir_scalar i0 = nir_scalar_chase_alu_src(cond, 0);
         nir_scalar i1 = nir_scalar_chase_alu_src(cond, 1);
         nir_scalar masked;
         if (nir_scalar_is_const(i0) && nir_scalar_as_uint(i0) == 0)
            masked = i1;
         else if (nir_scalar_is_const(i1) && nir_scalar_as_uint(i1) == 0)
            masked = i0;
         else
            continue;
         if (nir_scalar_is_alu(masked) &&
             nir_scalar_alu_op(masked) == nir_op_iand) {
            nir_scalar m0 = nir_scalar_chase_alu_src(masked, 0);
            nir_scalar m1 = nir_scalar_chase_alu_src(masked, 1);
            uint64_t expected_mask =
               masked.def->bit_size == 16 ? 0x7fffu : 0x7fffffffu;
            bool match0 =
               (nir_scalar_equal(m0, s) || nir_scalar_equal(m0, s_unwidened)) &&
               nir_scalar_is_const(m1) &&
               nir_scalar_as_uint(m1) == expected_mask;
            bool match1 =
               (nir_scalar_equal(m1, s) || nir_scalar_equal(m1, s_unwidened)) &&
               nir_scalar_is_const(m0) &&
               nir_scalar_as_uint(m0) == expected_mask;
            if (match0 || match1)
               return true;
         }
         continue;
      }

      if (op != nir_op_feq && op != nir_op_fneu && op != nir_op_flt &&
          op != nir_op_fge)
         continue;

      nir_scalar s0 = nir_scalar_chase_alu_src(cond, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cond, 1);

      bool on_left;
      nir_scalar c;
      if ((nir_scalar_equal(s0, s) || nir_scalar_equal(s0, s_unwidened)) &&
          nir_scalar_is_const(s1)) {
         on_left = true;
         c = s1;
      } else if ((nir_scalar_equal(s1, s) ||
                  nir_scalar_equal(s1, s_unwidened)) &&
                 nir_scalar_is_const(s0)) {
         on_left = false;
         c = s0;
      } else {
         continue;
      }

      if (c.def->bit_size != 16 && c.def->bit_size != 32)
         continue;
      double val = nir_scalar_as_float(c);
      if (isnan(val))
         continue;

      switch (op) {
      case nir_op_feq:
         if (in_then ? (val != 0.0) : (val == 0.0))
            return true;
         break;
      case nir_op_fneu:
         if (in_then ? (val == 0.0) : (val != 0.0))
            return true;
         break;
      case nir_op_flt:
         if (in_then) {
            if (on_left ? (val <= 0.0) : (val >= 0.0))
               return true;
         } else {
            if (on_left ? (val > 0.0) : (val < 0.0))
               return true;
         }
         break;
      case nir_op_fge:
         if (in_then) {
            if (on_left ? (val > 0.0) : (val < 0.0))
               return true;
         } else {
            if (on_left ? (val <= 0.0) : (val >= 0.0))
               return true;
         }
         break;
      default:
         break;
      }
   }
   return false;
}

static bool
zset_contains(const nir_scalar *zset, unsigned num_z, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   for (unsigned i = 0; i < num_z; ++i) {
      if (nir_scalar_equal(zset[i], s))
         return true;
   }
   return false;
}

/* Compute the same-block multiplicative closure Z(s): every scalar float
 * value guaranteed to be in {+0.0, -0.0, NaN} whenever s is in {+0.0, -0.0}. */
static unsigned
build_zero_closure(nir_block *block, nir_scalar s, nir_scalar *zset)
{
   s = nir_scalar_chase_movs(s);
   zset[0] = s;
   unsigned num_z = 1;

   nir_instr *s_instr = nir_def_instr(s.def);
   if (s_instr->block == block)
      s_instr->pass_flags |= FLAG_IN_ZSET;

   nir_instr *start =
      (s_instr->block == block) ? nir_instr_next(s_instr) : nir_block_first_instr(block);

   for (nir_instr *instr = start; instr && num_z < AGX_GZS_MAX_ZSET;
        instr = nir_instr_next(instr)) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!is_scalar_float_def(&alu->def))
         continue;

      bool in_z = false;
      switch (alu->op) {
      case nir_op_fmul: {
         nir_scalar a =
            nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar b =
            nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         in_z = zset_contains(zset, num_z, a) || zset_contains(zset, num_z, b);
         break;
      }
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_fsat:
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_f2f32: {
         nir_scalar a =
            nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         in_z = zset_contains(zset, num_z, a);
         break;
      }
      default:
         break;
      }

      if (in_z) {
         zset[num_z++] = nir_get_scalar(&alu->def, 0);
         instr->pass_flags |= FLAG_IN_ZSET;
      }
   }

   return num_z;
}

static bool
direct_product_safe(struct interval_ctx *ictx, const nir_alu_instr *alu,
                    nir_scalar y)
{
   unsigned ctrl = alu->fp_math_ctrl;
   bool need_sz = (ctrl & nir_fp_preserve_signed_zero) != 0;
   bool need_finite =
      (ctrl & (nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan)) != 0;

   if (!need_sz && !need_finite)
      return true;

   struct float_interval iv = eval_float_interval(ictx, y, 10);
   if (!iv.finite)
      return false;
   if (need_sz && (iv.lo < 0.0 || iv.may_be_neg_zero))
      return false;
   return true;
}

/* Check whether `m_alu` is a 1-hop max(y, u) whose uses are ALL direct
 * Form 1/3 products with Z(s). If so, populate `out` and mark `m_alu` (and
 * its comparison, if bcsel) as part of the consumer. */
static bool
try_match_max_consumer(struct interval_ctx *ictx, nir_block *block,
                       nir_alu_instr *m_alu, const nir_scalar *zset,
                       unsigned num_z, struct gzs_consumer *out)
{
   if (!is_scalar_float_def(&m_alu->def) || list_is_empty(&m_alu->def.uses))
      return false;

   /* Verify every use of `m_alu` is a direct `fmul(p, m)` or `ffma(p, m, c)`
    * with `p in Z(s)` in `block`, and record whether any user preserves -0.0. */
   bool any_preserve_sz = false;
   nir_foreach_use_including_if(use, &m_alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->block != block || ui->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ualu = nir_instr_as_alu(ui);
      if (!is_scalar_float_def(&ualu->def))
         return false;
      if (ualu->op != nir_op_fmul && ualu->op != nir_op_ffma)
         return false;

      unsigned m_idx = 2;
      if (use == &ualu->src[0].src)
         m_idx = 0;
      else if (use == &ualu->src[1].src)
         m_idx = 1;
      else
         return false;

      nir_scalar other = nir_scalar_resolved(ualu->src[1 - m_idx].src.ssa,
                                             ualu->src[1 - m_idx].swizzle[0]);
      if (!zset_contains(zset, num_z, other))
         return false;

      if (ualu->fp_math_ctrl & nir_fp_preserve_signed_zero)
         any_preserve_sz = true;
   }

   /* Match fmax / fmax_agx(y, u). Both lower to hardware GTN (which does not
    * preserve +0.0 vs -0.0 ties) once agx_nir_lower_fminmax_signed_zero has
    * run, so disallow both when any product user preserves signed zero. */
   if (m_alu->op == nir_op_fmax || m_alu->op == nir_op_fmax_agx) {
      if (any_preserve_sz)
         return false;

      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar y =
            nir_get_scalar(m_alu->src[i].src.ssa, m_alu->src[i].swizzle[0]);
         if (nir_scalar_is_const(nir_scalar_chase_movs(y)) ||
             zset_contains(zset, num_z, y))
            continue;
         if (nir_def_instr(y.def)->block != block)
            continue;
         struct float_interval iv = eval_float_interval(ictx, y, 10);
         if (!iv.finite || iv.lo < 0.0 || iv.may_be_neg_zero)
            continue;

         memset(out, 0, sizeof(*out));
         out->root = &m_alu->instr;
         out->first_instr = &m_alu->instr;
         out->y = y;
         out->y_srcs[0] = &m_alu->src[i];
         out->num_y_srcs = 1;
         return true;
      }
      return false;
   }

   /* Match bcsel(cmp, a, b) encoding max(y, u):
    *   - bcsel(flt(y, u), u, y)  [exact even with preserve_sz]
    *   - bcsel(fge(y, u), y, u)  [exact even with preserve_sz]
    *   - bcsel(flt(u, y), y, u)  [only when !any_preserve_sz]
    *   - bcsel(fge(u, y), u, y)  [only when !any_preserve_sz]
    */
   if (m_alu->op != nir_op_bcsel)
      return false;

   nir_def *cdef = m_alu->src[0].src.ssa;
   nir_instr *cinstr = nir_def_instr(cdef);
   if (cinstr->block != block || cinstr->type != nir_instr_type_alu ||
       !def_has_single_instr_use(cdef, &m_alu->instr))
      return false;

   nir_alu_instr *calu = nir_instr_as_alu(cinstr);
   if (calu->def.num_components != 1 ||
       (calu->op != nir_op_flt && calu->op != nir_op_fge))
      return false;

   nir_scalar c0 =
      nir_scalar_resolved(calu->src[0].src.ssa, calu->src[0].swizzle[0]);
   nir_scalar c1 =
      nir_scalar_resolved(calu->src[1].src.ssa, calu->src[1].swizzle[0]);
   nir_scalar t_val =
      nir_scalar_resolved(m_alu->src[1].src.ssa, m_alu->src[1].swizzle[0]);
   nir_scalar e_val =
      nir_scalar_resolved(m_alu->src[2].src.ssa, m_alu->src[2].swizzle[0]);

   unsigned cmp_y_idx = 2, sel_y_idx = 0;
   bool is_flt_max =
      calu->op == nir_op_flt && nir_scalar_equal(c0, e_val) &&
      nir_scalar_equal(c1, t_val);
   bool is_fge_max =
      calu->op == nir_op_fge && nir_scalar_equal(c0, t_val) &&
      nir_scalar_equal(c1, e_val);
   if (!is_flt_max && !is_fge_max)
      return false;

   /* Try guarding c0 first (exact even with preserve_sz), then c1 (exact
    * when !any_preserve_sz). Require direct SSA match between cmp and bcsel. */
   for (unsigned cand = 0; cand < (any_preserve_sz ? 1u : 2u); ++cand) {
      unsigned ci = cand;
      unsigned si = is_flt_max ? (cand == 0 ? 2u : 1u) : (cand == 0 ? 1u : 2u);
      if (calu->src[ci].src.ssa != m_alu->src[si].src.ssa ||
          calu->src[ci].swizzle[0] != m_alu->src[si].swizzle[0])
         continue;

      nir_scalar y =
         nir_get_scalar(calu->src[ci].src.ssa, calu->src[ci].swizzle[0]);
      if (nir_scalar_is_const(nir_scalar_chase_movs(y)) ||
          zset_contains(zset, num_z, y))
         continue;
      if (nir_def_instr(y.def)->block != block)
         continue;

      struct float_interval iv = eval_float_interval(ictx, y, 10);
      if (!iv.finite || iv.lo < 0.0 || iv.may_be_neg_zero)
         continue;

      cmp_y_idx = ci;
      sel_y_idx = si;
      memset(out, 0, sizeof(*out));
      out->root = &m_alu->instr;
      out->first_instr = &calu->instr;
      out->y = y;
      out->y_srcs[0] = &calu->src[cmp_y_idx];
      out->y_srcs[1] = &m_alu->src[sel_y_idx];
      out->num_y_srcs = 2;
      return true;
   }

   return false;
}

static bool
scalar_is_fneg_of(nir_scalar s, nir_scalar target)
{
   s = nir_scalar_chase_movs(s);
   target = nir_scalar_chase_movs(target);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fneg)
      return false;
   return nir_scalar_equal(nir_scalar_chase_alu_src(s, 0), target);
}

static bool
collect_consumers_for_scale(struct interval_ctx *ictx, nir_block *block,
                            const nir_scalar *zset, unsigned num_z,
                            struct gzs_consumer *consumers,
                            unsigned *num_consumers_out)
{
   unsigned n = 0;

   nir_foreach_instr(instr, block) {
      if (n >= AGX_GZS_MAX_CONSUMERS)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!is_scalar_float_def(&alu->def))
         continue;

      /* Form 2: 1-hop max(y, u) / bcsel(flt/fge) whose uses are all Z(s)
       * products. Check this before Form 1/3 so its users do not treat `m`
       * as `y` instead of seeing through to `y`. */
      if (alu->op == nir_op_fmax || alu->op == nir_op_fmax_agx ||
          alu->op == nir_op_bcsel) {
         struct gzs_consumer mc;
         if (try_match_max_consumer(ictx, block, alu, zset, num_z, &mc)) {
            consumers[n++] = mc;
            alu->instr.pass_flags |= FLAG_CONSUMER;
            if (mc.first_instr != &alu->instr)
               mc.first_instr->pass_flags |= FLAG_CONSUMER;
         }
         continue;
      }

      if (alu->op != nir_op_fmul && alu->op != nir_op_ffma)
         continue;

      nir_scalar s0 =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      bool z0 = zset_contains(zset, num_z, s0);
      bool z1 = zset_contains(zset, num_z, s1);
      if (z0 == z1)
         continue;

      unsigned y_idx = z0 ? 1 : 0;
      nir_scalar y =
         nir_get_scalar(alu->src[y_idx].src.ssa, alu->src[y_idx].swizzle[0]);
      if (nir_scalar_is_const(nir_scalar_chase_movs(y)))
         continue;

      /* If `y` itself was matched as a Form-2 max consumer, skip matching the
       * outer product as a separate consumer so `y` stays outside the guard
       * and its inner `y_inner` is guarded directly. */
      nir_instr *y_instr = nir_def_instr(y.def);
      if (y_instr->block == block && (y_instr->pass_flags & FLAG_CONSUMER))
         continue;

      /* Form 4: fast-math linear blend `ffma(p, fadd(y_inner, fneg(d)), d)`
       * where `d` is outside the guard (e.g. a tile load). */
      if (alu->op == nir_op_ffma && alu_is_fast_math(alu) &&
          y_instr->block == block && y_instr->type == nir_instr_type_alu &&
          def_has_single_instr_use(y.def, instr)) {
         nir_alu_instr *dalu = nir_instr_as_alu(y_instr);
         if (dalu->op == nir_op_fadd && alu_is_fast_math(dalu) &&
             is_scalar_float_def(&dalu->def)) {
            nir_scalar d_sc = nir_scalar_resolved(alu->src[2].src.ssa,
                                                  alu->src[2].swizzle[0]);
            for (unsigned i = 0; i < 2; ++i) {
               nir_scalar a = nir_scalar_resolved(dalu->src[i].src.ssa,
                                                  dalu->src[i].swizzle[0]);
               nir_scalar b = nir_get_scalar(dalu->src[1 - i].src.ssa,
                                             dalu->src[1 - i].swizzle[0]);
               if (scalar_is_fneg_of(a, d_sc) &&
                   !nir_scalar_is_const(nir_scalar_chase_movs(b)) &&
                   !zset_contains(zset, num_z, b) &&
                   nir_def_instr(b.def)->block == block) {
                  struct gzs_consumer c = {
                     .root = instr,
                     .first_instr = y_instr,
                     .y = b,
                     .num_y_srcs = 1,
                  };
                  c.y_srcs[0] = &dalu->src[1 - i];
                  consumers[n++] = c;
                  instr->pass_flags |= FLAG_CONSUMER;
                  y_instr->pass_flags |= FLAG_CONSUMER;
                  goto next_instr;
               }
            }
         }
      }

      /* Form 1 & Form 3: direct `fmul(p, y)` or `ffma(p, y, c)`. */
      if (y_instr->block != block)
         continue;
      if (!direct_product_safe(ictx, alu, y))
         continue;

      struct gzs_consumer c = {
         .root = instr,
         .first_instr = instr,
         .y = y,
         .num_y_srcs = 1,
      };
      c.y_srcs[0] = &alu->src[y_idx];
      consumers[n++] = c;
      instr->pass_flags |= FLAG_CONSUMER;

   next_instr:;
   }

   *num_consumers_out = n;
   return n > 0;
}

static void
account_instr_cost(const nir_instr *instr, struct gzs_cost *cost)
{
   cost->total_instrs++;

   switch (instr->type) {
   case nir_instr_type_tex:
      cost->tex++;
      break;
   case nir_instr_type_intrinsic:
      if (is_readonly_reorderable_load(nir_instr_as_intrinsic(instr)))
         cost->loads++;
      break;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_vec5:
      case nir_op_vec8:
      case nir_op_vec16:
      case nir_op_fneg:
      case nir_op_fabs:
         break;
      case nir_op_fsqrt:
      case nir_op_frsq:
      case nir_op_frcp:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_fsin:
      case nir_op_fcos:
      case nir_op_fpow:
         cost->sfu++;
         cost->alu++;
         break;
      default:
         cost->alu++;
         break;
      }
      break;
   }
   default:
      break;
   }
}

static bool
slice_worth_guarding(const struct gzs_cost *c, bool uniform_scale)
{
   if (c->total_instrs == 0 || c->total_instrs > AGX_GZS_MAX_SLICE)
      return false;

   if (uniform_scale)
      return c->tex >= 1 || c->loads >= 2 || c->sfu >= 2 || c->alu >= 16;

   return c->tex >= 2 || (c->tex >= 1 && (c->sfu >= 1 || c->alu >= 8)) ||
          c->loads >= 4 || (c->sfu >= 4 && c->alu >= 12) ||
          (c->loads >= 1 && c->sfu >= 1 && c->alu >= 16);
}

static uint32_t
slice_score(const struct gzs_cost *c)
{
   return c->tex * 50u + c->sfu * 16u + c->loads * 10u + c->alu;
}

static bool
src_in_consumer_y_srcs(const nir_src *src, const struct gzs_consumer *consumers,
                       unsigned num_consumers)
{
   for (unsigned j = 0; j < num_consumers; ++j) {
      for (unsigned k = 0; k < consumers[j].num_y_srcs; ++k) {
         if (&consumers[j].y_srcs[k]->src == src)
            return true;
      }
   }
   return false;
}

struct dep_after_ctx {
   nir_block *block;
   unsigned insert_idx;
   bool dep;
};

static bool
check_src_dep_after(nir_src *src, void *data)
{
   struct dep_after_ctx *ctx = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->block && di->index >= ctx->insert_idx &&
       (di->pass_flags & FLAG_DEP_AFTER_INS)) {
      ctx->dep = true;
      return false;
   }
   return true;
}

struct hoist_cone_ctx {
   nir_block *block;
   unsigned insert_idx;
   bool ok;
};

static bool
mark_hoist_cone_recursive(nir_instr *instr, struct hoist_cone_ctx *ctx);

static bool
visit_hoist_src(nir_src *src, void *data)
{
   struct hoist_cone_ctx *ctx = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->block && di->index >= ctx->insert_idx) {
      if (!mark_hoist_cone_recursive(di, ctx)) {
         ctx->ok = false;
         return false;
      }
   }
   return true;
}

static bool
mark_hoist_cone_recursive(nir_instr *instr, struct hoist_cone_ctx *ctx)
{
   if (instr->pass_flags & FLAG_HOIST_BEFORE_IF)
      return true;
   if (instr->pass_flags & (FLAG_DEP_AFTER_INS | FLAG_IN_SLICE | FLAG_CONSUMER))
      return false;
   if (!instr_is_pure_hoistable(instr))
      return false;

   instr->pass_flags |= FLAG_HOIST_BEFORE_IF;
   nir_foreach_src(instr, visit_hoist_src, ctx);
   return ctx->ok;
}

struct seed_ctx {
   nir_block *block;
};

static bool
mark_src_candidate(nir_src *src, void *data)
{
   struct seed_ctx *ctx = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->block)
      di->pass_flags |= FLAG_CAND;
   return true;
}

struct slice_ext_hoist_ctx {
   nir_block *block;
   unsigned insert_idx;
   bool ok;
};

static bool
check_and_hoist_slice_ext_src(nir_src *src, void *data)
{
   struct slice_ext_hoist_ctx *ctx = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->block && di->index >= ctx->insert_idx &&
       !(di->pass_flags & (FLAG_IN_SLICE | FLAG_HOIST_BEFORE_IF))) {
      struct hoist_cone_ctx hctx = {
         .block = ctx->block,
         .insert_idx = ctx->insert_idx,
         .ok = true,
      };
      if (!mark_hoist_cone_recursive(di, &hctx)) {
         ctx->ok = false;
         return false;
      }
   }
   return true;
}

struct candidate_eval {
   bool valid;
   nir_scalar scale;
   bool uniform_scale;
   nir_instr *insert_before;
   nir_instr *last_consumer;
   nir_instr *scan_end;
   struct gzs_consumer consumers[AGX_GZS_MAX_CONSUMERS];
   unsigned num_consumers;
   struct gzs_cost cost;
   unsigned num_unique_y;
   uint32_t score;
};

/* Analyze one candidate scale `s` in `block` without mutating the NIR.
 * Leaves `FLAG_IN_SLICE` and `FLAG_HOIST_BEFORE_IF` populated on `block`
 * when returning true. */
static bool
evaluate_candidate(struct interval_ctx *ictx, nir_block *block,
                   nir_instr *first_tile_op, nir_scalar s,
                   struct candidate_eval *ev)
{
   memset(ev, 0, sizeof(*ev));
   ev->scale = nir_scalar_chase_movs(s);
   ev->uniform_scale = !ev->scale.def->divergent;

   nir_foreach_instr(ci, block)
      ci->pass_flags = 0;

   nir_scalar zset[AGX_GZS_MAX_ZSET];
   unsigned num_z = build_zero_closure(block, ev->scale, zset);

   if (!collect_consumers_for_scale(ictx, block, zset, num_z, ev->consumers,
                                    &ev->num_consumers))
      return false;

   nir_instr *first_consumer = ev->consumers[0].first_instr;
   nir_instr *last_consumer = ev->consumers[0].root;
   for (unsigned j = 1; j < ev->num_consumers; ++j) {
      if (ev->consumers[j].first_instr->index < first_consumer->index)
         first_consumer = ev->consumers[j].first_instr;
      if (ev->consumers[j].root->index > last_consumer->index)
         last_consumer = ev->consumers[j].root;
   }

   /* Determine where `if (fneu(s, 0.0))` must be placed. If `block` has any
    * tile/ZS operations ahead of `insert_before`, keep all tile/ZS operations
    * together in the reconverged final block by placing the guard ahead of
    * `first_tile_op`. */
   nir_instr *insert_before = first_consumer;
   if (first_tile_op && first_tile_op->index < insert_before->index)
      insert_before = first_tile_op;

   /* If a Form-2 max/bcsel consumer precedes `s`, `s_instr` may lie after
    * `last_consumer`. Extend `scan_end` through `s_instr` so hoist barriers,
    * unmovable-op dependencies, and hoist-list collection cover `s_instr`. */
   nir_instr *s_instr = nir_def_instr(ev->scale.def);
   nir_instr *scan_end = last_consumer;
   if (s_instr->block == block && s_instr->index > scan_end->index)
      scan_end = s_instr;

   /* Never hoist slice instructions or scale cones across a discard,
    * terminate, sample-mask update, memory write/atomic, interlock, or
    * barrier. */
   for (nir_instr *ci = insert_before; ci && ci != scan_end;
        ci = nir_instr_next(ci)) {
      if (is_hoist_barrier_instr(ci))
         return false;
   }

   /* Track the latest memory-writing / fence / barrier / interlock op strictly
    * before `insert_before` so we never sink a texture fetch or memory load
    * past it. */
   unsigned last_mem_barrier_idx = 0;
   bool has_mem_barrier_before_ins = false;
   for (nir_instr *ci = nir_block_first_instr(block); ci && ci != insert_before;
        ci = nir_instr_next(ci)) {
      if (is_mem_sink_barrier_instr(ci)) {
         last_mem_barrier_idx = ci->index;
         has_mem_barrier_before_ins = true;
      }
   }

   /* Mark instructions at/after `insert_before` that depend on unmovable ops
    * at/after `insert_before` (e.g., `load_local_pixel_agx`). */
   for (nir_instr *ci = insert_before; ci; ci = nir_instr_next(ci)) {
      if (!instr_can_move_into_guard(ci)) {
         ci->pass_flags |= FLAG_DEP_AFTER_INS;
      } else {
         struct dep_after_ctx dctx = {
            .block = block,
            .insert_idx = insert_before->index,
            .dep = false,
         };
         nir_foreach_src(ci, check_src_dep_after, &dctx);
         if (dctx.dep)
            ci->pass_flags |= FLAG_DEP_AFTER_INS;
      }
      if (ci == scan_end)
         break;
   }

   /* If `s` itself sits at/after `insert_before` (e.g., `fsat(src.a)` emitted
    * after `load_local_pixel_agx` or after a Form-2 max consumer), hoist its
    * pure backward cone ahead of `insert_before`. If it depends on an
    * unmovable op, skip this candidate. */
   if (s_instr->block == block && s_instr->index >= insert_before->index) {
      struct hoist_cone_ctx hctx = {
         .block = block,
         .insert_idx = insert_before->index,
         .ok = true,
      };
      if (!mark_hoist_cone_recursive(s_instr, &hctx))
         return false;
   }

   /* Seed backward slice from every consumer's `y` input. */
   for (unsigned j = 0; j < ev->num_consumers; ++j) {
      for (unsigned k = 0; k < ev->consumers[j].num_y_srcs; ++k) {
         nir_instr *di = nir_def_instr(ev->consumers[j].y_srcs[k]->src.ssa);
         if (di->block == block)
            di->pass_flags |= FLAG_CAND;
      }
   }

   /* Collect maximal closed exclusive backward slice in one reverse pass. */
   struct gzs_cost cost = {0};
   struct seed_ctx sctx = { .block = block };

   for (nir_instr *ci = nir_instr_prev(last_consumer); ci;
        ci = nir_instr_prev(ci)) {
      if (!(ci->pass_flags & FLAG_CAND))
         continue;
      if (ci->pass_flags &
          (FLAG_CONSUMER | FLAG_IN_ZSET | FLAG_HOIST_BEFORE_IF))
         continue;
      if (ci->index >= insert_before->index &&
          (ci->pass_flags & FLAG_DEP_AFTER_INS))
         continue;
      if (has_mem_barrier_before_ins && ci->index < last_mem_barrier_idx &&
          instr_reads_memory_or_tex(ci))
         continue;
      if (!instr_can_move_into_guard(ci))
         continue;

      nir_def *def = nir_instr_def(ci);
      if (!def || list_is_empty(&def->uses))
         continue;

      bool exclusive = true;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            exclusive = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == block && (ui->pass_flags & FLAG_IN_SLICE))
            continue;
         if (src_in_consumer_y_srcs(use, ev->consumers, ev->num_consumers))
            continue;
         exclusive = false;
         break;
      }

      if (!exclusive)
         continue;

      ci->pass_flags |= FLAG_IN_SLICE;
      account_instr_cost(ci, &cost);
      if (cost.total_instrs > AGX_GZS_MAX_SLICE)
         return false;

      nir_foreach_src(ci, mark_src_candidate, &sctx);
   }

   if (!slice_worth_guarding(&cost, ev->uniform_scale))
      return false;

   /* Verify that any operand of a slice instruction defined at/after
    * `insert_before` (outside the slice) can be purely hoisted ahead of
    * `insert_before` so SSA dominance is strictly preserved. */
   for (nir_instr *ci = insert_before; ci; ci = nir_instr_next(ci)) {
      if (ci->pass_flags & FLAG_IN_SLICE) {
         struct slice_ext_hoist_ctx ectx = {
            .block = block,
            .insert_idx = insert_before->index,
            .ok = true,
         };
         nir_foreach_src(ci, check_and_hoist_slice_ext_src, &ectx);
         if (!ectx.ok)
            return false;
      }
      if (ci == last_consumer)
         break;
   }

   /* Count unique live phi outputs crossing the guard. */
   nir_scalar unique_y[AGX_GZS_MAX_UNIQUE_Y];
   unsigned num_unique_y = 0;
   for (unsigned j = 0; j < ev->num_consumers; ++j) {
      nir_instr *yi = nir_def_instr(ev->consumers[j].y.def);
      if (yi->block != block || !(yi->pass_flags & FLAG_IN_SLICE))
         continue;
      bool seen = false;
      for (unsigned u = 0; u < num_unique_y; ++u) {
         if (nir_scalar_equal(unique_y[u], ev->consumers[j].y)) {
            seen = true;
            break;
         }
      }
      if (!seen) {
         if (num_unique_y >= AGX_GZS_MAX_UNIQUE_Y)
            return false;
         unique_y[num_unique_y++] = ev->consumers[j].y;
      }
   }

   if (num_unique_y == 0)
      return false;

   ev->valid = true;
   ev->insert_before = insert_before;
   ev->last_consumer = last_consumer;
   ev->scan_end = scan_end;
   ev->cost = cost;
   ev->num_unique_y = num_unique_y;
   ev->score = slice_score(&cost);
   return true;
}

static bool
block_has_gzs_candidate(nir_block *block)
{
   bool has_expensive = false;
   unsigned alu_count = 0;
   unsigned sfu_count = 0;
   unsigned load_count = 0;

   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_tex &&
          is_explicit_deriv_free_tex(nir_instr_as_tex(instr))) {
         has_expensive = true;
      } else if (instr->type == nir_instr_type_intrinsic &&
                 is_readonly_reorderable_load(nir_instr_as_intrinsic(instr))) {
         if (++load_count >= 1)
            has_expensive = true;
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         alu_count++;
         switch (alu->op) {
         case nir_op_fsqrt:
         case nir_op_frsq:
         case nir_op_frcp:
         case nir_op_flog2:
         case nir_op_fexp2:
         case nir_op_fsin:
         case nir_op_fcos:
         case nir_op_fpow:
            if (++sfu_count >= 2)
               has_expensive = true;
            break;
         default:
            break;
         }
         if (alu_count >= 16)
            has_expensive = true;
         if (has_expensive &&
             (alu->op == nir_op_fmul || alu->op == nir_op_ffma) &&
             is_scalar_float_def(&alu->def))
            return true;
      }
   }

   return false;
}

static bool
impl_has_gzs_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      if (block_has_gzs_candidate(block))
         return true;
   }
   return false;
}

static void
add_scale_candidate(nir_block *block, nir_scalar s, nir_scalar *cands,
                    unsigned *num_cands)
{
   if (*num_cands >= AGX_GZS_MAX_CANDIDATES)
      return;

   s = nir_scalar_chase_movs(s);
   if (!scalar_is_candidate_scale(s))
      return;

   for (unsigned i = 0; i < *num_cands; ++i) {
      if (nir_scalar_equal(cands[i], s))
         return;
   }

   if (enclosing_if_proves_nonzero(block, s))
      return;

   cands[(*num_cands)++] = s;
}

static bool
try_guard_zero_scale_in_block(nir_builder *b, nir_block *block)
{
   if (!block_has_gzs_candidate(block))
      return false;

   nir_instr *first_tile_op = NULL;
   nir_scalar cands[AGX_GZS_MAX_CANDIDATES];
   unsigned num_cands = 0;

   nir_foreach_instr(instr, block) {
      if (is_tile_or_zs_intrinsic(instr)) {
         if (!first_tile_op)
            first_tile_op = instr;
         continue;
      }

      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!is_scalar_float_def(&alu->def))
         continue;
      if (alu->op != nir_op_fmul && alu->op != nir_op_ffma)
         continue;

      add_scale_candidate(
         block, nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]),
         cands, &num_cands);
      add_scale_candidate(
         block, nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]),
         cands, &num_cands);
   }

   if (num_cands == 0)
      return false;

   struct interval_ctx ictx = {0};
   struct candidate_eval best = {0};
   bool have_best = false;

   for (unsigned i = 0; i < num_cands; ++i) {
      struct candidate_eval cand;
      if (!evaluate_candidate(&ictx, block, first_tile_op, cands[i], &cand))
         continue;

      bool better = false;
      if (!have_best) {
         better = true;
      } else if (cand.score != best.score) {
         better = cand.score > best.score;
      } else if (cand.uniform_scale != best.uniform_scale) {
         better = cand.uniform_scale;
      } else if (scalar_is_mul_descendant(cand.scale, best.scale, 4)) {
         better = true;
      }

      if (better) {
         best = cand;
         have_best = true;
      }
   }

   if (!have_best)
      return false;

   /* Re-populate block pass_flags for the winning candidate. */
   if (!evaluate_candidate(&ictx, block, first_tile_op, best.scale, &best))
      return false;

   /* Collect ordered instruction lists before mutating the CFG. */
   struct util_dynarray hoist_list = UTIL_DYNARRAY_INIT;
   struct util_dynarray slice_list = UTIL_DYNARRAY_INIT;

   nir_foreach_instr(ci, block) {
      if (ci->pass_flags & FLAG_HOIST_BEFORE_IF)
         util_dynarray_append(&hoist_list, ci);
      else if (ci->pass_flags & FLAG_IN_SLICE)
         util_dynarray_append(&slice_list, ci);
      if (ci == best.scan_end)
         break;
   }

   /* Deduplicate live slice outputs `y_j` needing phis. */
   nir_scalar unique_y[AGX_GZS_MAX_UNIQUE_Y];
   int consumer_y_idx[AGX_GZS_MAX_CONSUMERS];
   unsigned num_unique_y = 0;

   for (unsigned j = 0; j < best.num_consumers; ++j) {
      consumer_y_idx[j] = -1;
      nir_instr *yi = nir_def_instr(best.consumers[j].y.def);
      if (yi->block != block || !(yi->pass_flags & FLAG_IN_SLICE))
         continue;

      int found = -1;
      for (unsigned u = 0; u < num_unique_y; ++u) {
         if (nir_scalar_equal(unique_y[u], best.consumers[j].y)) {
            found = (int)u;
            break;
         }
      }
      if (found < 0) {
         found = (int)num_unique_y;
         unique_y[num_unique_y++] = best.consumers[j].y;
      }
      consumer_y_idx[j] = found;
   }

   assert(num_unique_y > 0);

   /* Hoist any pure-ALU scale cone / shared operands ahead of insert_before. */
   util_dynarray_foreach(&hoist_list, nir_instr *, ip)
      nir_instr_move(nir_before_instr(best.insert_before), *ip);

   /* Emit `if (fneu(s, 0.0))` strictly preserving NaN != 0.0, and materialize
    * the +0.0 fallback constants in the pre-if block so they dominate the
    * empty else edge of every nir_if_phi. */
   b->cursor = nir_before_instr(best.insert_before);
   nir_def *pos_zero[AGX_GZS_MAX_UNIQUE_Y];
   for (unsigned u = 0; u < num_unique_y; ++u)
      pos_zero[u] = nir_imm_floatN_t(b, 0.0, unique_y[u].def->bit_size);

   unsigned saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_no_fast_math;
   nir_def *s_val = nir_channel(b, best.scale.def, best.scale.comp);
   unsigned fm = b->shader->info.float_controls_execution_mode;
   bool denorm_preserve =
      (s_val->bit_size == 32 && (fm & FLOAT_CONTROLS_DENORM_PRESERVE_FP32)) ||
      (s_val->bit_size == 16 && (fm & FLOAT_CONTROLS_DENORM_PRESERVE_FP16));
   nir_def *cond;
   if (denorm_preserve) {
      uint64_t mag_mask = s_val->bit_size == 16 ? 0x7fffu : 0x7fffffffu;
      cond = nir_ine_imm(b, nir_iand_imm(b, s_val, mag_mask), 0);
   } else {
      cond = nir_fneu(b, s_val, nir_imm_floatN_t(b, 0.0, s_val->bit_size));
   }
   b->fp_math_ctrl = saved_fp;

   nir_if *nif = nir_push_if(b, cond);
   nir_block *then_block = nir_if_first_then_block(nif);

   util_dynarray_foreach(&slice_list, nir_instr *, ip)
      nir_instr_move(nir_after_block(then_block), *ip);

   nir_def *y_then[AGX_GZS_MAX_UNIQUE_Y];
   b->cursor = nir_after_block(then_block);
   for (unsigned u = 0; u < num_unique_y; ++u)
      y_then[u] = nir_channel(b, unique_y[u].def, unique_y[u].comp);

   nir_pop_if(b, nif);

   nir_def *y_phi[AGX_GZS_MAX_UNIQUE_Y];
   for (unsigned u = 0; u < num_unique_y; ++u)
      y_phi[u] = nir_if_phi(b, y_then[u], pos_zero[u]);

   for (unsigned j = 0; j < best.num_consumers; ++j) {
      if (consumer_y_idx[j] < 0)
         continue;
      nir_def *repl = y_phi[consumer_y_idx[j]];
      for (unsigned k = 0; k < best.consumers[j].num_y_srcs; ++k) {
         nir_alu_src *asrc = best.consumers[j].y_srcs[k];
         nir_src_rewrite(&asrc->src, repl);
         asrc->swizzle[0] = 0;
      }
   }

   util_dynarray_fini(&hoist_list);
   util_dynarray_fini(&slice_list);
   return true;
}

bool
agx_nir_opt_guard_zero_scale(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !impl_has_gzs_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_divergence);
      nir_index_instrs(impl);

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         if (try_guard_zero_scale_in_block(&b, block)) {
            impl_progress = true;
            break;
         }
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
