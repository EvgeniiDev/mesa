/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_sampler_minmax.h"

#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_native_descriptor.h"
#include "hk_nir_sampler_bias.h"
#include "hk_sampler.h"
#include "hk_sampler_index.h"

#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/genxml/agx_pack.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

bool
hk_nir_tex_is_minmax_op(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
      break;
   default:
      return false;
   }

   if (tex->is_shadow)
      return false;

   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      break;
   default:
      return false;
   }

   if (tex->backend_flags & (AGX_TEXTURE_FLAG_CLAMP_TO_0 |
                             HK_TEXTURE_FLAG_CLAMP_TO_1_ALT |
                             HK_TEXTURE_FLAG_NO_MINMAX))
      return false;

   return true;
}

bool
hk_nir_has_minmax_candidates(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                hk_nir_tex_is_minmax_op(nir_instr_as_tex(instr)))
               return true;
         }
      }
   }

   return false;
}

static uint16_t
tex_minmax_sampler_set_mask(const nir_tex_instr *tex)
{
   int src_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (src_idx < 0)
      src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (src_idx < 0)
      return (uint16_t)BITFIELD_MASK(HK_MAX_SETS);

   const nir_deref_instr *deref = nir_src_as_deref(tex->src[src_idx].src);
   while (deref && (deref->deref_type == nir_deref_type_array ||
                    deref->deref_type == nir_deref_type_struct))
      deref = nir_deref_instr_parent(deref);

   if (!deref || deref->deref_type != nir_deref_type_var || !deref->var)
      return (uint16_t)BITFIELD_MASK(HK_MAX_SETS);

   const uint32_t set = deref->var->data.descriptor_set;
   if (set >= HK_MAX_SETS)
      return (uint16_t)BITFIELD_MASK(HK_MAX_SETS);

   return (uint16_t)BITFIELD_BIT(set);
}

uint16_t
hk_nir_minmax_candidate_set_mask(const nir_shader *nir)
{
   uint16_t mask = 0;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (!hk_nir_tex_is_minmax_op(tex))
               continue;
            mask |= tex_minmax_sampler_set_mask(tex);
            if (mask == (uint16_t)BITFIELD_MASK(HK_MAX_SETS))
               return mask;
         }
      }
   }

   return mask;
}

static bool
sampler_deref_known_no_minmax(const nir_deref_instr *deref,
                              struct vk_descriptor_set_layout *const *vk_layouts,
                              uint32_t set_layout_count)
{
   if (!deref || !vk_layouts)
      return false;

   bool known_index = true;
   uint64_t index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (nir_src_is_const(deref->arr.index))
         index = nir_src_as_uint(deref->arr.index);
      else
         known_index = false;
      deref = nir_deref_instr_parent(deref);
   }
   while (deref && deref->deref_type == nir_deref_type_array) {
      known_index = false;
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref || deref->deref_type != nir_deref_type_var)
      return false;

   const nir_variable *var = deref->var;
   const uint32_t set = var->data.descriptor_set;
   if (set >= set_layout_count || !vk_layouts[set])
      return false;

   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(vk_layouts[set]);
   if (set_layout == NULL || var->data.binding >= set_layout->binding_count)
      return false;

   const struct hk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[var->data.binding];
   if (bind_layout->immutable_samplers == NULL || bind_layout->array_size == 0)
      return false;

   if (known_index) {
      if (index >= bind_layout->array_size ||
          bind_layout->immutable_samplers[index] == NULL)
         return false;
      return bind_layout->immutable_samplers[index]->minmax_flags == 0;
   }

   for (uint32_t i = 0; i < bind_layout->array_size; ++i) {
      if (bind_layout->immutable_samplers[i] == NULL ||
          bind_layout->immutable_samplers[i]->minmax_flags != 0)
         return false;
   }
   return true;
}

static bool
mark_weighted_average_tex(UNUSED nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (!hk_nir_tex_is_minmax_op(tex))
      return false;

   const struct {
      uint32_t set_layout_count;
      struct vk_descriptor_set_layout *const *set_layouts;
   } *ctx = data;

   int idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (idx < 0)
      idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (idx < 0)
      return false;

   const nir_deref_instr *deref = nir_src_as_deref(tex->src[idx].src);
   if (!sampler_deref_known_no_minmax(deref, ctx->set_layouts,
                                      ctx->set_layout_count))
      return false;

   tex->backend_flags |= HK_TEXTURE_FLAG_NO_MINMAX;
   return true;
}

bool
hk_nir_mark_weighted_average_samplers(
   nir_shader *nir, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts)
{
   if (!set_layouts || !set_layout_count)
      return false;

   struct {
      uint32_t set_layout_count;
      struct vk_descriptor_set_layout *const *set_layouts;
   } ctx = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };

   return nir_shader_tex_pass(nir, mark_weighted_average_tex, nir_metadata_all,
                              &ctx);
}

static bool
clear_minmax_flag_tex(UNUSED nir_builder *b, nir_tex_instr *tex,
                      UNUSED void *data)
{
   if (!(tex->backend_flags & HK_TEXTURE_FLAG_NO_MINMAX))
      return false;

   tex->backend_flags &= ~HK_TEXTURE_FLAG_NO_MINMAX;
   return true;
}

bool
hk_nir_clear_minmax_flags(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, clear_minmax_flag_tex, nir_metadata_all,
                              NULL);
}

static nir_intrinsic_instr *
find_bindless_sampler(nir_def *def)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_bindless_sampler_agx)
      return NULL;
   return intr;
}

static nir_def *
build_query_levels(nir_builder *b, const nir_tex_instr *orig,
                   nir_def *tex_handle)
{
   nir_tex_instr *ql = nir_tex_instr_create(b->shader, 1);
   ql->op = nir_texop_query_levels;
   ql->sampler_dim = orig->sampler_dim;
   ql->is_array = orig->is_array;
   ql->dest_type = nir_type_int32;
   ql->texture_non_uniform = orig->texture_non_uniform;
   ql->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   nir_def_init(&ql->instr, &ql->def, 1, 32);
   nir_builder_instr_insert(b, &ql->instr);
   return &ql->def;
}

static nir_def *
build_txs(nir_builder *b, const nir_tex_instr *orig, nir_def *tex_handle,
          nir_def *level_i)
{
   nir_tex_instr *txs = nir_tex_instr_create(b->shader, 2);
   txs->op = nir_texop_txs;
   txs->sampler_dim = orig->sampler_dim;
   txs->is_array = orig->is_array;
   txs->dest_type = nir_type_int32;
   txs->texture_non_uniform = orig->texture_non_uniform;
   txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, level_i);
   nir_def_init(&txs->instr, &txs->def, nir_tex_instr_dest_size(txs), 32);
   nir_builder_instr_insert(b, &txs->instr);
   return &txs->def;
}

static unsigned
spatial_coord_components(const nir_tex_instr *tex)
{
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      return 1;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      return 2;
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return 3;
   default:
      UNREACHABLE("unexpected sampler dim");
   }
}

static nir_def *
reduce_pair(nir_builder *b, nir_def *a, nir_def *c, nir_def *is_max,
            nir_alu_type dest_type, bool is_sparse)
{
   const nir_alu_type base = nir_alu_type_get_base_type(dest_type);
   nir_def *da = is_sparse ? nir_trim_vector(b, a, a->num_components - 1) : a;
   nir_def *dc = is_sparse ? nir_trim_vector(b, c, c->num_components - 1) : c;
   nir_def *lo, *hi;
   switch (base) {
   case nir_type_float:
      lo = nir_fmin(b, da, dc);
      hi = nir_fmax(b, da, dc);
      break;
   case nir_type_int:
      lo = nir_imin(b, da, dc);
      hi = nir_imax(b, da, dc);
      break;
   case nir_type_uint:
      lo = nir_umin(b, da, dc);
      hi = nir_umax(b, da, dc);
      break;
   default:
      UNREACHABLE("unexpected tex dest type");
   }

   nir_def *res = nir_bcsel(b, is_max, hi, lo);
   if (is_sparse) {
      /* AGX_RESIDENT is 0 (bit 0 clear); non-resident sets bit 0. OR across
       * taps so any non-resident tap marks the reduced result non-resident. */
      const unsigned ridx = a->num_components - 1;
      nir_def *r = nir_ior(b, nir_channel(b, a, ridx), nir_channel(b, c, ridx));
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < ridx; ++i)
         comps[i] = nir_channel(b, res, i);
      comps[ridx] = r;
      res = nir_vec(b, comps, a->num_components);
   }
   return res;
}

struct minmax_tap_ctx {
   const nir_tex_instr *orig;
   enum agx_chip chip;
   unsigned desc_gen;
   bool border_active;
   nir_def *tex_handle;
   nir_def *point_sampler_handle;
   nir_def *point_clamp_0_handle;
   nir_def *has_custom_border;
   nir_def *custom_border;
   nir_def *is_max;
   nir_def *pixel_coords;
   nir_def *seamful_cube;
   nir_def *array_layer; /* NULL if !is_array */
};

static nir_def *
emit_raw_txl(nir_builder *b, const struct minmax_tap_ctx *ctx,
             nir_def *coord, nir_def *level_f, nir_def *sampler_handle,
             nir_def *offset)
{
   const nir_tex_instr *orig = ctx->orig;
   const unsigned num_srcs = offset ? 5 : 4;
   nir_tex_instr *tap = nir_tex_instr_create(b->shader, num_srcs);
   tap->op = nir_texop_txl;
   tap->sampler_dim = orig->sampler_dim;
   tap->is_array = orig->is_array;
   tap->is_sparse = orig->is_sparse;
   tap->coord_components = orig->coord_components;
   tap->dest_type = orig->dest_type;
   tap->texture_non_uniform = orig->texture_non_uniform;
   tap->sampler_non_uniform = orig->sampler_non_uniform;

   unsigned s = 0;
   tap->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tap->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, level_f);
   tap->src[s++] =
      nir_tex_src_for_ssa(nir_tex_src_texture_handle, ctx->tex_handle);
   tap->src[s++] =
      nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler_handle);
   if (offset)
      tap->src[s++] = nir_tex_src_for_ssa(nir_tex_src_offset, offset);

   nir_def_init(&tap->instr, &tap->def, orig->def.num_components,
                orig->def.bit_size);
   nir_builder_instr_insert(b, &tap->instr);
   return &tap->def;
}

static nir_def *
emit_point_tap(nir_builder *b, const struct minmax_tap_ctx *ctx,
               nir_def *spatial_coord, nir_def *level_f, nir_def *offset)
{
   nir_def *coord = spatial_coord;
   if (ctx->array_layer) {
      const unsigned n = spatial_coord->num_components;
      nir_def *comps[4];
      for (unsigned i = 0; i < n; ++i)
         comps[i] = nir_channel(b, spatial_coord, i);
      comps[n] = ctx->array_layer;
      coord = nir_vec(b, comps, n + 1);
   }

   nir_def *t1 =
      emit_raw_txl(b, ctx, coord, level_f, ctx->point_sampler_handle, offset);
   if (!ctx->border_active)
      return t1;

   nir_if *bif = nir_push_if(b, ctx->has_custom_border);
   nir_def *t0 =
      emit_raw_txl(b, ctx, coord, level_f, ctx->point_clamp_0_handle, offset);

   const unsigned data_comps =
      ctx->orig->is_sparse ? t1->num_components - 1 : t1->num_components;
   nir_def *border = nir_trim_vector(b, ctx->custom_border, data_comps);
   if (t1->bit_size != 32) {
      if (nir_alu_type_get_base_type(ctx->orig->dest_type) == nir_type_float)
         border = nir_f2fN(b, border, t1->bit_size);
      else
         border = nir_u2uN(b, border, t1->bit_size);
   }

   /* For a single point tap, interior texels return identical bits from clamp_0
    * (border=0) and clamp_1 (border=1), while border texels differ. */
   nir_def *d0 = ctx->orig->is_sparse ? nir_trim_vector(b, t0, data_comps) : t0;
   nir_def *d1 = ctx->orig->is_sparse ? nir_trim_vector(b, t1, data_comps) : t1;
   nir_def *replaced = nir_bcsel(b, nir_ieq(b, d0, d1), d0, border);
   if (ctx->orig->is_sparse) {
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < data_comps; ++i)
         comps[i] = nir_channel(b, replaced, i);
      comps[data_comps] = nir_channel(b, t1, data_comps);
      replaced = nir_vec(b, comps, t1->num_components);
   }
   nir_pop_if(b, bif);
   return nir_if_phi(b, replaced, t1);
}

static void
linear_axis_centers(nir_builder *b, nir_def *coord, nir_def *size_f,
                    nir_def *pixel_coords, nir_def **c0_out, nir_def **c1_out)
{
   nir_def *u, *i0, *alpha, *c0_raw, *c1_raw;
   const bool const_pixel = nir_src_is_const(nir_src_for_ssa(pixel_coords));
   if (const_pixel && nir_src_as_bool(nir_src_for_ssa(pixel_coords))) {
      u = coord;
      nir_def *u_shifted = nir_fadd_imm(b, u, -0.5f);
      i0 = nir_ffloor(b, u_shifted);
      alpha = nir_fsub(b, u_shifted, i0);
      c0_raw = nir_fadd_imm(b, i0, 0.5f);
      c1_raw = nir_fadd_imm(b, i0, 1.5f);
   } else {
      nir_def *scale =
         const_pixel ? size_f
                     : nir_bcsel(b, pixel_coords, nir_imm_float(b, 1.0f),
                                 size_f);
      nir_def *inv_scale =
         const_pixel ? nir_frcp(b, size_f)
                     : nir_bcsel(b, pixel_coords, nir_imm_float(b, 1.0f),
                                 nir_frcp(b, size_f));

      u = nir_fmul(b, coord, scale);
      nir_def *u_shifted = nir_fadd_imm(b, u, -0.5f);
      i0 = nir_ffloor(b, u_shifted);
      alpha = nir_fsub(b, u_shifted, i0);

      c0_raw = nir_fmul(b, nir_fadd_imm(b, i0, 0.5f), inv_scale);
      c1_raw = nir_fmul(b, nir_fadd_imm(b, i0, 1.5f), inv_scale);
   }

   /* Vulkan VK_EXT_sampler_filter_minmax excludes zero-weight texels from
    * min/max. When alpha == 0, w1 == 0 so collapse c1 to c0; when alpha == 1
    * (possible due to floating-point rounding near an integer), w0 == 0 so
    * collapse c0 to c1. */
   *c0_out = nir_bcsel(b, nir_feq_imm(b, alpha, 1.0f), c1_raw, c0_raw);
   *c1_out = nir_bcsel(b, nir_feq_imm(b, alpha, 0.0f), c0_raw, c1_raw);
}

static nir_def *
unproject_cube_dir(nir_builder *b, nir_def *s, nir_def *t,
                   nir_def *major_x, nir_def *major_y, nir_def *ma_neg)
{
   nir_def *u_ndc = nir_fadd_imm(b, nir_fmul_imm(b, s, 2.0f), -1.0f);
   nir_def *v_ndc = nir_fadd_imm(b, nir_fmul_imm(b, t, 2.0f), -1.0f);
   nir_def *neg_u = nir_fneg(b, u_ndc);
   nir_def *neg_v = nir_fneg(b, v_ndc);
   nir_def *ma_sign =
      nir_bcsel(b, ma_neg, nir_imm_float(b, -1.0f), nir_imm_float(b, 1.0f));

   /* Vulkan Table "Selection of cube map face":
    * +X: (+1, -v, -u)   -X: (-1, -v, +u)
    * +Y: (+u, +1, +v)   -Y: (+u, -1, -v)
    * +Z: (+u, -v, +1)   -Z: (-u, -v, -1) */
   nir_def *dir_x = nir_vec3(b, ma_sign, neg_v,
                             nir_bcsel(b, ma_neg, u_ndc, neg_u));
   nir_def *dir_y = nir_vec3(b, u_ndc, ma_sign,
                             nir_bcsel(b, ma_neg, neg_v, v_ndc));
   nir_def *dir_z = nir_vec3(b, nir_bcsel(b, ma_neg, neg_u, u_ndc), neg_v,
                             ma_sign);

   return nir_bcsel(b, major_x, dir_x, nir_bcsel(b, major_y, dir_y, dir_z));
}

/* Minify a level-0 extent to `level_i`, preserving zero for null descriptors. */
static nir_def *
minify_extent(nir_builder *b, nir_def *size0_i, nir_def *level_i,
              unsigned comps)
{
   nir_def *res[3];
   for (unsigned i = 0; i < comps; ++i) {
      nir_def *s = nir_channel(b, size0_i, i);
      nir_def *m = nir_umax_imm(b, nir_ushr(b, s, level_i), 1);
      res[i] = nir_bcsel(b, nir_ieq_imm(b, s, 0), nir_imm_int(b, 0), m);
   }
   return nir_vec(b, res, comps);
}

/* Reduce the texels of a linear footprint that one mip level contributes.
 *
 * The offset stays a source of the taps, as a constant offset may only be
 * encodable as an immediate. */
static nir_def *
sample_level_minmax_linear(nir_builder *b, const struct minmax_tap_ctx *ctx,
                           nir_def *spatial_coord, nir_def *offset_src,
                           nir_def *level_i, nir_def *size0_i)
{
   nir_def *level_f = nir_i2f32(b, level_i);

   nir_def *size_f = NULL;
   if (ctx->orig->sampler_dim != GLSL_SAMPLER_DIM_RECT) {
      nir_def *size_i;
      if (size0_i) {
         const unsigned size_comps =
            ctx->orig->sampler_dim == GLSL_SAMPLER_DIM_CUBE
               ? 1
               : spatial_coord->num_components;
         size_i = minify_extent(b, size0_i, level_i, size_comps);
      } else {
         size_i = build_txs(b, ctx->orig, ctx->tex_handle, level_i);
      }
      size_f = nir_i2f32(b, size_i);
   }

   nir_def *taps[8];
   unsigned num_taps;

   if (ctx->orig->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *rx = nir_channel(b, spatial_coord, 0);
      nir_def *ry = nir_channel(b, spatial_coord, 1);
      nir_def *rz = nir_channel(b, spatial_coord, 2);
      nir_def *ax = nir_fabs(b, rx);
      nir_def *ay = nir_fabs(b, ry);
      nir_def *az = nir_fabs(b, rz);

      nir_def *major_x = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
      nir_def *major_y = nir_iand(b, nir_inot(b, major_x), nir_fge(b, ay, az));

      nir_def *ma_val = nir_bcsel(b, major_x, rx, nir_bcsel(b, major_y, ry, rz));
      nir_def *ma_neg = nir_flt_imm(b, ma_val, 0.0f);
      nir_def *ma_abs = nir_fabs(b, ma_val);

      nir_def *sc_x = nir_bcsel(b, ma_neg, rz, nir_fneg(b, rz));
      nir_def *sc_z = nir_bcsel(b, ma_neg, nir_fneg(b, rx), rx);
      nir_def *sc = nir_bcsel(b, major_x, sc_x, nir_bcsel(b, major_y, rx, sc_z));

      nir_def *tc_y = nir_bcsel(b, ma_neg, nir_fneg(b, rz), rz);
      nir_def *tc =
         nir_bcsel(b, major_y, tc_y, nir_fneg(b, ry));

      nir_def *inv_ma = nir_frcp(b, ma_abs);
      nir_def *s = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, sc, inv_ma), 0.5f), 0.5f);
      nir_def *t = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, tc, inv_ma), 0.5f), 0.5f);

      nir_def *face_size = nir_channel(b, size_f, 0);
      nir_def *inv_face = nir_frcp(b, face_size);
      nir_def *sc_c[2], *tc_c[2];
      linear_axis_centers(b, s, face_size, nir_imm_false(b), &sc_c[0],
                          &sc_c[1]);
      linear_axis_centers(b, t, face_size, nir_imm_false(b), &tc_c[0],
                          &tc_c[1]);

      /* For NON_SEAMLESS_CUBE_MAP, clamp sample centers inside the major face. */
      nir_def *lo = nir_fmul_imm(b, inv_face, 0.5f);
      nir_def *hi = nir_fsub(b, nir_imm_float(b, 1.0f), lo);
      for (unsigned i = 0; i < 2; ++i) {
         sc_c[i] = nir_bcsel(b, ctx->seamful_cube,
                             nir_fclamp(b, sc_c[i], lo, hi), sc_c[i]);
         tc_c[i] = nir_bcsel(b, ctx->seamful_cube,
                             nir_fclamp(b, tc_c[i], lo, hi), tc_c[i]);
      }

      num_taps = 4;
      for (unsigned i = 0; i < num_taps; ++i) {
         taps[i] = unproject_cube_dir(b, sc_c[i & 1], tc_c[i >> 1],
                                      major_x, major_y, ma_neg);
      }
   } else {
      const unsigned comps = spatial_coord->num_components;
      nir_def *c[2][3];
      for (unsigned i = 0; i < comps; ++i) {
         nir_def *coord = nir_channel(b, spatial_coord, i);
         nir_def *axis_size =
            size_f ? nir_channel(b, size_f, i) : nir_imm_float(b, 1.0f);
         linear_axis_centers(b, coord, axis_size, ctx->pixel_coords, &c[0][i],
                             &c[1][i]);
      }

      num_taps = 1u << comps;
      for (unsigned i = 0; i < num_taps; ++i) {
         nir_def *tap[3];
         for (unsigned j = 0; j < comps; ++j)
            tap[j] = c[(i >> j) & 1][j];
         taps[i] = nir_vec(b, tap, comps);
      }
   }

   /* Reduce each pair as soon as it is complete. At most log2(num_taps) + 1
    * results are then live, not all of them, which would cost the whole shader
    * threads. Later scheduling cannot do this: with custom borders, every tap
    * ends in its own if. The results replace the coordinates already used. */
   unsigned depth = 0;
   for (unsigned i = 0; i < num_taps; ++i) {
      taps[depth++] = emit_point_tap(b, ctx, taps[i], level_f, offset_src);
      for (unsigned n = i + 1; !(n & 1); n >>= 1) {
         --depth;
         taps[depth - 1] =
            reduce_pair(b, taps[depth - 1], taps[depth], ctx->is_max,
                        ctx->orig->dest_type, ctx->orig->is_sparse);
      }
   }
   assert(depth == 1);
   return taps[0];
}

static nir_def *
compute_lambda_from_grad(nir_builder *b, const nir_tex_instr *tex,
                         nir_def *spatial_coord, nir_def *dx, nir_def *dy,
                         nir_def *size0_f)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *abs_p = nir_fabs(b, spatial_coord);
      nir_def *abs_x = nir_channel(b, abs_p, 0);
      nir_def *abs_y = nir_channel(b, abs_p, 1);
      nir_def *abs_z = nir_channel(b, abs_p, 2);
      nir_def *cond_z = nir_fge(b, abs_z, nir_fmax(b, abs_x, abs_y));
      nir_def *cond_y = nir_fge(b, abs_y, nir_fmax(b, abs_x, abs_z));
      const unsigned yzx[3] = {1, 2, 0};
      const unsigned xzy[3] = {0, 2, 1};
      nir_def *q = nir_bcsel(b, cond_z, spatial_coord,
                             nir_bcsel(b, cond_y,
                                       nir_swizzle(b, spatial_coord, xzy, 3),
                                       nir_swizzle(b, spatial_coord, yzx, 3)));
      nir_def *dqdx = nir_bcsel(b, cond_z, dx,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dx, xzy, 3),
                                          nir_swizzle(b, dx, yzx, 3)));
      nir_def *dqdy = nir_bcsel(b, cond_z, dy,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dy, xzy, 3),
                                          nir_swizzle(b, dy, yzx, 3)));
      nir_def *recip = nir_frcp(b, nir_channel(b, q, 2));
      nir_def *qxy = nir_trim_vector(b, q, 2);
      nir_def *fdx = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdx, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdx, 2), recip))));
      nir_def *fdy = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdy, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdy, 2), recip))));
      nir_def *m = nir_fmax(b, nir_fdot(b, fdx, fdx), nir_fdot(b, fdy, fdy));
      nir_def *l = nir_channel(b, size0_f, 0);
      return nir_fadd_imm(
         b, nir_fmul_imm(b, nir_flog2(b, nir_fmul(b, nir_fmul(b, l, l), m)), 0.5f),
         -1.0f);
   }

   const unsigned comps = spatial_coord->num_components;
   nir_def *s = nir_trim_vector(b, size0_f, comps);
   nir_def *sx = nir_fmul(b, dx, s);
   nir_def *sy = nir_fmul(b, dy, s);
   nir_def *rho2 = nir_fmax(b, nir_fdot(b, sx, sx), nir_fdot(b, sy, sy));
   return nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f);
}

static nir_def *
load_sampler_heap_word(nir_builder *b, nir_def *heap_index,
                       unsigned element_size_B, unsigned num_words)
{
   assert(num_words == 1 || num_words == 2);
   nir_def *heap = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, nir_load_root_agx(b),
                   hk_root_descriptor_offset(sampler_heap_address)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
   nir_def *addr =
      nir_iadd(b, heap, nir_imul_imm(b, nir_u2u64(b, heap_index), element_size_B));
   return nir_load_global_constant(b, num_words, 32, addr, .align_mul = 8,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_desc_set_base(nir_builder *b, unsigned set)
{
   return nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, nir_load_root_agx(b),
                   hk_root_descriptor_offset(sets) + set * sizeof(uint64_t)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
}

static nir_intrinsic_instr *
find_bindless_image(nir_def *def)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_bindless_image_agx)
      return NULL;
   return intr;
}

static nir_def *
maybe_swizzle_separate_border(nir_builder *b, const nir_tex_instr *tex,
                              enum agx_chip chip, nir_def *tex_handle,
                              unsigned sampler_set,
                              nir_def *sampler_desc_offs_B,
                              nir_def *border)
{
   const unsigned desc_gen = agx_chip_descriptor_generation(chip);
   if (desc_gen != 9 && !agx_chip_has_border_color_swizzle_from_image(chip))
      return border;

   nir_intrinsic_instr *img = find_bindless_image(tex_handle);
   if (!img)
      return border;

   const unsigned tex_set = nir_intrinsic_desc_set(img);
   nir_def *tex_offs_B = img->src[0].ssa;
   const unsigned tex_size = hk_texture_descriptor_size(desc_gen);
   nir_def *tex_sw_offs_B = nir_iadd_imm(b, tex_offs_B, tex_size);

   nir_def *same_desc =
      tex_set == sampler_set
         ? nir_ieq(b, tex_sw_offs_B, sampler_desc_offs_B)
         : nir_imm_false(b);
   if (nir_src_is_const(nir_src_for_ssa(same_desc)) &&
       nir_src_as_bool(nir_src_for_ssa(same_desc)))
      return border;

   nir_def *tex_sw_addr =
      nir_iadd(b, load_desc_set_base(b, tex_set), nir_u2u64(b, tex_sw_offs_B));
   nir_def *word = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, tex_sw_addr,
                   offsetof(struct hk_sampled_image_descriptor_sw, border)),
      .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
   nir_def *known = nir_iand(
      b, nir_inot(b, same_desc),
      nir_ine_imm(b, nir_iand_imm(b, word, BITFIELD_BIT(31)), 0));
   const nir_alu_type T = nir_alu_type_get_base_type(tex->dest_type);
   nir_def *one =
      T == nir_type_float ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1);
   nir_def *channels[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *code = nir_iand_imm(b, nir_ushr_imm(b, word, 3 * c), 7);
      nir_def *value =
         nir_bcsel(b, nir_ieq_imm(b, code, 5), one, nir_imm_int(b, 0));
      for (unsigned i = 0; i < 4; ++i) {
         value = nir_bcsel(b, nir_ieq_imm(b, code, i),
                           nir_channel(b, border, i), value);
      }
      channels[c] = nir_bcsel(b, known, value, nir_channel(b, border, c));
   }
   return nir_vec(b, channels, 4);
}

static nir_def *
emit_minmax_sample(nir_builder *b, const nir_tex_instr *tex, enum agx_chip chip,
                   bool border_active, bool sampler_uniform, bool tex_uniform,
                   bool need_implicit_deriv, nir_def *tex_handle,
                   unsigned sampler_set, nir_def *sampler_desc_offs_B,
                   nir_def *sw_addr, nir_def *red_mode,
                   nir_def *coord_src, nir_def *offset_src, nir_def *lod_src,
                   nir_def *bias_src, nir_def *ddx_src, nir_def *ddy_src,
                   nir_def *min_lod_src)
{
   const unsigned desc_gen = agx_chip_descriptor_generation(chip);
   const bool is_agx2 = hk_descriptor_generation_is_agx2(desc_gen);
   const bool gen4_hal200 =
      agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN4_HAL200;
   const bool is_rect = tex->sampler_dim == GLSL_SAMPLER_DIM_RECT;
   const bool is_cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   /* Vulkan forbids unnormalizedCoordinates=VK_TRUE on 3D, cube, external, and
    * arrayed views (VUID-VkSamplerCreateInfo-unnormalizedCoordinates-01072..
    * 01077); RECT always uses unnormalized pixel coordinates. */
   const bool can_be_unnormalized =
      !tex->is_array && (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
                         tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
   const bool need_hw_lod_bias =
      gen4_hal200 && !is_rect && tex->op != nir_texop_txl;
   const bool need_w1 = can_be_unnormalized || is_cube || need_hw_lod_bias;

   /* Load sampler_index (low 16) and clamp_0_sampler_index_or_negative (high
    * 16, signed) via one aligned 32-bit load to avoid narrow G17P descriptor
    * load hazards. */
   static_assert(
      offsetof(struct hk_sampled_image_descriptor_sw,
               clamp_0_sampler_index_or_negative) ==
         offsetof(struct hk_sampled_image_descriptor_sw, sampler_index) + 2,
      "sampler_index and clamp_0_sampler_index_or_negative must be adjacent");
   nir_def *idx_pair = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, sw_addr,
                   offsetof(struct hk_sampled_image_descriptor_sw,
                            sampler_index)),
      .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
   nir_def *sampler_idx_u32 = nir_iand_imm(b, idx_pair, 0xffff);
   nir_def *clamp_0_i32 = nir_ishr_imm(b, idx_pair, 16);
   nir_def *has_custom_border = nir_ige_imm(b, clamp_0_i32, 0);

   /* Load the sampler's hardware state word (1x32 when w1 is unused, 2x32
    * otherwise) and point-tap handles.
    * On AGX2 (Gen4), sw.sampler carries the original hardware state word while
    * sampler_index / clamp_0 hold the point-tap heap indices.
    * On Gen9 (G15/G16/G17P), sampler_index indexes the original hardware state
    * word in the 32-byte sampler heap, while sw.g17p.unbiased_* carry the
    * point-tap heap indices. */
   nir_def *hw_word;
   nir_def *point_sampler_handle;
   nir_def *point_clamp_0_handle;
   if (is_agx2) {
      hw_word = nir_load_global_constant(b, need_w1 ? 2 : 1, 32, sw_addr,
                                         .align_mul = 8,
                                         .access = ACCESS_CAN_SPECULATE);

      /* Name the point samplers by heap index alone. agx_nir_opt_preamble()
       * may bind a bindless_sampler_agx from its descriptor offset and drop the
       * index, and that word is the original, possibly linear, state here. A
       * linear tap at a texel centre still returns that texel, but a cube tap
       * that crosses a face edge lands off centre on the adjacent face and
       * would blend its neighbours. */
      point_sampler_handle = nir_u2u16(b, sampler_idx_u32);
      point_clamp_0_handle =
         nir_u2u16(b, nir_iand_imm(b, clamp_0_i32, HK_BORDER_IS_INT_BIT - 1));
   } else {
      hw_word = load_sampler_heap_word(
         b, sampler_idx_u32, agx_chip_sampler_heap_element_size(chip),
         need_w1 ? 2 : 1);
      static_assert(
         offsetof(struct hk_sampled_image_descriptor_sw,
                  g17p.unbiased_clamp_0_sampler_index) ==
            offsetof(struct hk_sampled_image_descriptor_sw,
                     g17p.unbiased_sampler_index) +
               2,
         "g17p unbiased sampler indices must be adjacent");
      nir_def *pt_pair = nir_load_global_constant(
         b, 1, 32, sw_addr, .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
      point_sampler_handle = nir_bindless_sampler_agx(
         b, sampler_desc_offs_B, nir_u2u16(b, pt_pair),
         .desc_set = sampler_set);
      point_clamp_0_handle = nir_bindless_sampler_agx(
         b, sampler_desc_offs_B, nir_u2u16(b, nir_ushr_imm(b, pt_pair, 16)),
         .desc_set = sampler_set);
   }

   nir_def *custom_border = NULL;
   if (border_active) {
      /* Keep speculative border loads branchless when both handles are
       * subgroup-uniform so agx_nir_opt_preamble hoists them into uniform
       * registers at zero GPR cost. When either handle is divergent, guard
       * behind has_custom_border to skip the loads and swizzle on lanes using
       * non-custom-border samplers. */
      if (!sampler_uniform || !tex_uniform) {
         nir_if *cb_if = nir_push_if(b, has_custom_border);
         nir_def *loaded = nir_load_global_constant(
            b, 4, 32,
            nir_iadd_imm(b, sw_addr,
                         offsetof(struct hk_sampled_image_descriptor_sw,
                                  border)),
            .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
         loaded = maybe_swizzle_separate_border(
            b, tex, chip, tex_handle, sampler_set, sampler_desc_offs_B, loaded);
         nir_pop_if(b, cb_if);
         custom_border = nir_if_phi(b, loaded, nir_undef(b, 4, 32));
      } else {
         custom_border = nir_load_global_constant(
            b, 4, 32,
            nir_iadd_imm(b, sw_addr,
                         offsetof(struct hk_sampled_image_descriptor_sw,
                                  border)),
            .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
         custom_border = maybe_swizzle_separate_border(
            b, tex, chip, tex_handle, sampler_set, sampler_desc_offs_B,
            custom_border);
      }
   }

   nir_def *w0 = need_w1 ? nir_channel(b, hw_word, 0) : hw_word;
   nir_def *w1 = need_w1 ? nir_channel(b, hw_word, 1) : NULL;

   nir_def *min_lod =
      nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, w0, 0x3ff)), 1.0f / 64.0f);
   nir_def *max_lod = nir_fmul_imm(
      b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, w0, 10), 0x3ff)),
      1.0f / 64.0f);
   nir_def *mag_nearest = nir_ine_imm(
      b, nir_iand_imm(b, nir_ushr_imm(b, w0, 23), 3), AGX_FILTER_LINEAR);
   nir_def *min_nearest = nir_ine_imm(
      b, nir_iand_imm(b, nir_ushr_imm(b, w0, 25), 3), AGX_FILTER_LINEAR);
   nir_def *mip_filter =
      is_rect ? NULL : nir_iand_imm(b, nir_ushr_imm(b, w0, 27), 3);

   nir_def *pixel_coords =
      is_rect ? nir_imm_true(b)
      : can_be_unnormalized
         ? nir_ine_imm(b, nir_iand_imm(b, nir_ushr_imm(b, w1, 6), 1), 0)
         : nir_imm_false(b);
   nir_def *seamful_cube =
      is_cube
         ? nir_ine_imm(
              b, nir_iand_imm(b, nir_ushr_imm(b, w1, gen4_hal200 ? 31 : 25), 1),
              0)
         : NULL;
   nir_def *hw_lod_bias =
      need_hw_lod_bias
         ? nir_fmul_imm(b,
                        nir_i2f32(b, nir_ishr_imm(b, nir_ishl_imm(b, w1, 10),
                                                  21)),
                        1.0f / 64.0f)
         : NULL;

   nir_def *coord_f32 =
      coord_src->bit_size == 32 ? coord_src : nir_f2f32(b, coord_src);
   const unsigned spatial_comps = spatial_coord_components(tex);
   nir_def *spatial_coord = nir_trim_vector(b, coord_f32, spatial_comps);
   nir_def *array_layer =
      tex->is_array ? nir_channel(b, coord_f32, spatial_comps) : NULL;

   if (need_implicit_deriv) {
      ddx_src = nir_ddx(b, spatial_coord);
      ddy_src = nir_ddy(b, spatial_coord);
   }

   nir_def *size0_i = NULL;
   nir_def *lambda;
   if (is_rect) {
      lambda = nir_imm_float(b, 0.0f);
   } else if (tex->op == nir_texop_txl) {
      lambda = nir_f2f32(b, lod_src);
   } else if (tex->op == nir_texop_txd) {
      size0_i = build_txs(b, tex, tex_handle, nir_imm_int(b, 0));
      lambda = compute_lambda_from_grad(b, tex, spatial_coord,
                                        nir_f2f32(b, ddx_src),
                                        nir_f2f32(b, ddy_src),
                                        nir_i2f32(b, size0_i));
      if (need_hw_lod_bias)
         lambda = nir_fadd(b, lambda, hw_lod_bias);
   } else {
      if (ddx_src && ddy_src) {
         size0_i = build_txs(b, tex, tex_handle, nir_imm_int(b, 0));
         lambda = compute_lambda_from_grad(b, tex, spatial_coord, ddx_src,
                                           ddy_src, nir_i2f32(b, size0_i));
      } else {
         lambda = nir_imm_float(b, 0.0f);
      }
      if (bias_src)
         lambda = nir_fadd(b, lambda, nir_f2f32(b, bias_src));
      if (need_hw_lod_bias)
         lambda = nir_fadd(b, lambda, hw_lod_bias);
   }
   if (can_be_unnormalized)
      lambda = nir_bcsel(b, pixel_coords, nir_imm_float(b, 0.0f), lambda);

   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   if (min_lod_src)
      clamped = nir_fmax(b, clamped, nir_f2f32(b, min_lod_src));

   nir_def *is_mag = nir_fle_imm(b, clamped, 0.0f);
   nir_def *use_nearest = nir_bcsel(b, is_mag, mag_nearest, min_nearest);

   struct minmax_tap_ctx ctx = {
      .orig = tex,
      .chip = chip,
      .desc_gen = desc_gen,
      .border_active = border_active,
      .tex_handle = tex_handle,
      .point_sampler_handle = point_sampler_handle,
      .point_clamp_0_handle = point_clamp_0_handle,
      .has_custom_border = has_custom_border,
      .custom_border = custom_border,
      .is_max = nir_ieq_imm(b, red_mode, 2),
      .pixel_coords = pixel_coords,
      .seamful_cube = seamful_cube,
      .array_layer = array_layer,
   };

   /* Every mipmap mode reads at least one level. VK_EXT_sampler_filter_minmax
    * excludes levels of zero weight, so the next level takes part only if dl
    * has a fraction. Rectangle textures always sample level 0 with no mip
    * chain, so skip query_levels and mip-level math completely.
    *
    * Put the 1-tap nearest fast path in the `then` branch and the multi-tap
    * linear path in `else`: nearest skips txs, cube unprojection, linear
    * center math, and 50%-87.5% of taps, while placing linear last lets its
    * inputs die before level 1's peak tap reduction without increasing SIMT
    * register pressure. */
   nir_def *level_i;
   nir_def *need_next_level = NULL;
   if (is_rect) {
      level_i = nir_imm_int(b, 0);
   } else {
      nir_def *levels = build_query_levels(b, tex, tex_handle);
      nir_def *max_level_i =
         nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0));
      nir_def *max_level_f = nir_i2f32(b, max_level_i);
      nir_def *dl = nir_fclamp(b, clamped, nir_imm_float(b, 0.0f), max_level_f);
      if (can_be_unnormalized)
         dl = nir_bcsel(b, pixel_coords, nir_imm_float(b, 0.0f), dl);

      nir_def *is_mip_linear =
         nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_LINEAR);
      if (can_be_unnormalized)
         is_mip_linear = nir_iand(b, nir_inot(b, pixel_coords), is_mip_linear);

      nir_def *floor_f = nir_ffloor(b, dl);
      nir_def *nearest_f =
         nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, dl, 0.5f)), -1.0f);
      level_i = nir_iclamp(
         b, nir_f2i32(b, nir_bcsel(b, is_mip_linear, floor_f, nearest_f)),
         nir_imm_int(b, 0), max_level_i);
      need_next_level = nir_iand(b, is_mip_linear, nir_fneu(b, dl, floor_f));
   }

   nir_if *near_if = nir_push_if(b, use_nearest);
   nir_def *level_f = nir_i2f32(b, level_i);
   nir_def *near_res =
      emit_point_tap(b, &ctx, spatial_coord, level_f, offset_src);
   if (need_next_level) {
      nir_if *mip_if = nir_push_if(b, need_next_level);
      nir_def *next = emit_point_tap(b, &ctx, spatial_coord,
                                     nir_fadd_imm(b, level_f, 1.0f),
                                     offset_src);
      nir_def *both = reduce_pair(b, near_res, next, ctx.is_max, tex->dest_type,
                                  tex->is_sparse);
      nir_pop_if(b, mip_if);
      near_res = nir_if_phi(b, both, near_res);
   }

   nir_push_else(b, near_if);
   /* Reuse size0_i on the primary level when already queried for lambda,
    * avoiding a second descriptor decode without extending live ranges across
    * level-0 taps. */
   nir_def *lin_res = sample_level_minmax_linear(
      b, &ctx, spatial_coord, offset_src, level_i, size0_i);
   if (need_next_level) {
      nir_if *mip_if = nir_push_if(b, need_next_level);
      nir_def *next = sample_level_minmax_linear(
         b, &ctx, spatial_coord, offset_src, nir_iadd_imm(b, level_i, 1), NULL);
      nir_def *both = reduce_pair(b, lin_res, next, ctx.is_max, tex->dest_type,
                                  tex->is_sparse);
      nir_pop_if(b, mip_if);
      lin_res = nir_if_phi(b, both, lin_res);
   }
   nir_pop_if(b, near_if);

   return nir_if_phi(b, near_res, lin_res);
}

static bool
block_dominates_cf_node(const nir_block *block, const nir_cf_node *target)
{
   const nir_cf_node *b_node = &block->cf_node;
   const nir_cf_node *cur = target;
   while (cur && cur->parent != b_node->parent)
      cur = cur->parent;
   if (!cur)
      return false;

   for (const nir_cf_node *n = b_node; n;
        n = nir_cf_node_next((nir_cf_node *)n)) {
      if (n == cur)
         return true;
      if (n->type == nir_cf_node_block &&
          nir_block_ends_in_jump((nir_block *)n))
         return false;
   }
   return false;
}

static bool
same_texture_handle(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;
   nir_intrinsic_instr *ia = find_bindless_image(a);
   nir_intrinsic_instr *ib = find_bindless_image(b);
   if (!ia || !ib || nir_intrinsic_desc_set(ia) != nir_intrinsic_desc_set(ib))
      return false;

   nir_scalar sa = nir_scalar_chase_movs(nir_get_scalar(ia->src[0].ssa, 0));
   nir_scalar sb = nir_scalar_chase_movs(nir_get_scalar(ib->src[0].ssa, 0));
   if (nir_scalar_equal(sa, sb))
      return true;
   return nir_scalar_is_const(sa) && nir_scalar_is_const(sb) &&
          nir_scalar_as_uint(sa) == nir_scalar_as_uint(sb);
}

static bool
if_has_companion_clamp_to_0_tex(nir_if *nif, const nir_tex_instr *tex,
                                nir_def *tex_handle, nir_def *coord_src)
{
   foreach_list_typed(nir_cf_node, node, node, &nif->then_list) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t0 = nir_instr_as_tex(instr);
         if (!(t0->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0))
            continue;
         if (t0->op != tex->op || t0->sampler_dim != tex->sampler_dim ||
             t0->is_array != tex->is_array)
            continue;
         const int t0_tex_idx =
            nir_tex_instr_src_index(t0, nir_tex_src_texture_handle);
         const int t0_coord_idx =
            nir_tex_instr_src_index(t0, nir_tex_src_coord);
         if (t0_tex_idx < 0 || t0_coord_idx < 0)
            continue;
         if (t0->src[t0_coord_idx].src.ssa != coord_src)
            continue;
         if (same_texture_handle(t0->src[t0_tex_idx].src.ssa, tex_handle))
            return true;
      }
   }
   return false;
}

static void
guard_outer_border_if(nir_builder *b, nir_tex_instr *tex, nir_def *tex_handle,
                      nir_def *coord_src, nir_def *is_minmax,
                      struct util_dynarray *guarded_ifs)
{
   nir_foreach_use(src, &tex->def) {
      nir_instr *user = nir_src_use_instr(src);
      if (user->type != nir_instr_type_phi)
         continue;
      nir_cf_node *prev = nir_cf_node_prev(&user->block->cf_node);
      if (!prev || prev->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(prev);

      /* Custom-border emulation places the original sample before the
       * if (has_custom) wrapper with an empty else branch feeding the merge
       * phi. Require structural dominance so guarding nif->condition before
       * nif never references a non-dominating is_minmax, and match the
       * companion clamp-to-0 sample so unrelated ifs are untouched. */
      if (!block_dominates_cf_node(tex->instr.block, &nif->cf_node))
         continue;
      if (!exec_list_is_singular(&nif->else_list) ||
          !exec_list_is_empty(&nir_if_first_else_block(nif)->instr_list))
         continue;
      nir_phi_src *psrc = container_of(src, nir_phi_src, src);
      if (psrc->pred != nir_if_last_else_block(nif))
         continue;
      if (!if_has_companion_clamp_to_0_tex(nif, tex, tex_handle, coord_src))
         continue;

      bool already = false;
      util_dynarray_foreach(guarded_ifs, nir_if *, seen) {
         if (*seen == nif) {
            already = true;
            break;
         }
      }
      if (already)
         continue;

      util_dynarray_append(guarded_ifs, nif);
      b->cursor = nir_before_cf_node(&nif->cf_node);
      nir_def *guarded =
         nir_iand(b, nif->condition.ssa, nir_inot(b, is_minmax));
      nir_src_rewrite(&nif->condition, guarded);
   }
}

static bool
cf_node_reaches(const nir_cf_node *from, const nir_cf_node *target)
{
   for (const nir_cf_node *n = from; n;
        n = nir_cf_node_next((nir_cf_node *)n)) {
      if (n == target)
         return true;
      if (n->type == nir_cf_node_block &&
          nir_block_ends_in_jump((nir_block *)n))
         return false;
   }
   return false;
}

static nir_block *
structural_cf_lca_block(nir_block *a, nir_block *b)
{
   const nir_cf_node *chain_a[64];
   const nir_cf_node *chain_b[64];
   unsigned len_a = 0, len_b = 0;

   for (const nir_cf_node *n = &a->cf_node; n; n = n->parent) {
      if (len_a >= ARRAY_SIZE(chain_a))
         return NULL;
      chain_a[len_a++] = n;
   }
   for (const nir_cf_node *n = &b->cf_node; n; n = n->parent) {
      if (len_b >= ARRAY_SIZE(chain_b))
         return NULL;
      chain_b[len_b++] = n;
   }

   /* Reverse both chains so index 0 is the function root. */
   for (unsigned i = 0; i < len_a / 2; ++i) {
      const nir_cf_node *tmp = chain_a[i];
      chain_a[i] = chain_a[len_a - 1 - i];
      chain_a[len_a - 1 - i] = tmp;
   }
   for (unsigned i = 0; i < len_b / 2; ++i) {
      const nir_cf_node *tmp = chain_b[i];
      chain_b[i] = chain_b[len_b - 1 - i];
      chain_b[len_b - 1 - i] = tmp;
   }

   unsigned k = 0;
   while (k + 1 < len_a && k + 1 < len_b && chain_a[k + 1] == chain_b[k + 1])
      k++;

   if (k + 1 >= len_a || k + 1 >= len_b)
      return NULL;

   const nir_cf_node *common = chain_a[k];
   const nir_cf_node *child_a = chain_a[k + 1];
   const nir_cf_node *child_b = chain_b[k + 1];
   nir_cf_node *prev = NULL;

   if (cf_node_reaches(child_a, child_b)) {
      if (child_a->type == nir_cf_node_block)
         return NULL;
      prev = nir_cf_node_prev((nir_cf_node *)child_a);
   } else if (cf_node_reaches(child_b, child_a)) {
      if (child_b->type == nir_cf_node_block)
         return NULL;
      prev = nir_cf_node_prev((nir_cf_node *)child_b);
   } else if (common->type == nir_cf_node_if) {
      prev = nir_cf_node_prev((nir_cf_node *)common);
   }

   if (!prev || prev->type != nir_cf_node_block)
      return NULL;

   nir_block *lca = nir_cf_node_as_block(prev);
   if (lca == a || lca == b || nir_block_ends_in_jump(lca))
      return NULL;
   if (!block_dominates_cf_node(lca, &a->cf_node) ||
       !block_dominates_cf_node(lca, &b->cf_node))
      return NULL;
   return lca;
}

static void
minmax_remove_def_if_unused(nir_def *def)
{
   if (def && nir_def_is_unused(def))
      nir_instr_remove_v(nir_def_instr(def));
}

struct minmax_sampler_key {
   unsigned sampler_set;
   bool is_const;
   uint64_t const_off;
   nir_scalar dyn_off;
};

struct minmax_sampler_emitted {
   nir_def *root;
   nir_def *set_ptr_addr;
   nir_def *set_base;
   nir_def *u64_off;
   nir_def *sw_addr;
   nir_def *sc_addr;
   nir_def *sc_pair;
   nir_def *red_shift;
   nir_def *red_mode;
   nir_def *is_minmax;
};

struct minmax_sampler_cache_entry {
   struct minmax_sampler_key key;
   struct minmax_sampler_emitted emitted;
};

static struct minmax_sampler_key
make_minmax_sampler_key(unsigned sampler_set, nir_def *sampler_desc_offs_B)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(sampler_desc_offs_B, 0));
   struct minmax_sampler_key key = {
      .sampler_set = sampler_set,
   };
   if (nir_scalar_is_const(s)) {
      key.is_const = true;
      key.const_off = nir_scalar_as_uint(s);
   } else {
      key.dyn_off = s;
   }
   return key;
}

static bool
minmax_sampler_keys_equal(const struct minmax_sampler_key *a,
                          const struct minmax_sampler_key *b)
{
   if (a->sampler_set != b->sampler_set || a->is_const != b->is_const)
      return false;
   return a->is_const ? a->const_off == b->const_off
                      : nir_scalar_equal(a->dyn_off, b->dyn_off);
}

static void
emit_minmax_sampler_check(nir_builder *b, unsigned sampler_set, bool is_const,
                          uint64_t const_off, nir_def *sampler_desc_offs_B,
                          struct minmax_sampler_emitted *out)
{
   nir_def *root = nir_load_root_agx(b);
   nir_def *set_ptr_addr = nir_iadd_imm(
      b, root, hk_root_descriptor_offset(sets) + sampler_set * sizeof(uint64_t));
   nir_def *set_base = nir_load_global_constant(
      b, 1, 64, set_ptr_addr, .align_mul = 8, .access = ACCESS_CAN_SPECULATE);

   nir_def *u64_off = NULL;
   nir_def *sw_addr;
   if (is_const) {
      sw_addr = const_off ? nir_iadd_imm(b, set_base, const_off) : set_base;
   } else {
      u64_off = nir_u2u64(b, sampler_desc_offs_B);
      sw_addr = nir_iadd(b, set_base, u64_off);
   }

   /* Read scaled_conversion as the upper half of the aligned 32-bit word at
    * min_lod_uint16 to avoid the narrow 16-bit load hazard on G17P. */
   static_assert(
      offsetof(struct hk_sampled_image_descriptor_sw, scaled_conversion) ==
         offsetof(struct hk_sampled_image_descriptor_sw, min_lod_uint16) + 2,
      "min_lod_uint16 and scaled_conversion must be adjacent");
   nir_def *sc_addr = nir_iadd_imm(
      b, sw_addr,
      offsetof(struct hk_sampled_image_descriptor_sw, min_lod_uint16));
   nir_def *sc_pair = nir_load_global_constant(
      b, 1, 32, sc_addr, .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
   nir_def *red_shift =
      nir_ushr_imm(b, sc_pair, 16 + HK_SAMPLER_REDUCTION_MODE_SHIFT);
   nir_def *red_mode = nir_iand_imm(b, red_shift, 3);
   nir_def *is_minmax = nir_ine_imm(b, red_mode, 0);

   *out = (struct minmax_sampler_emitted){
      .root = root,
      .set_ptr_addr = set_ptr_addr,
      .set_base = set_base,
      .u64_off = u64_off,
      .sw_addr = sw_addr,
      .sc_addr = sc_addr,
      .sc_pair = sc_pair,
      .red_shift = red_shift,
      .red_mode = red_mode,
      .is_minmax = is_minmax,
   };
}

static void
remove_minmax_sampler_emitted(const struct minmax_sampler_emitted *em)
{
   minmax_remove_def_if_unused(em->is_minmax);
   minmax_remove_def_if_unused(em->red_mode);
   minmax_remove_def_if_unused(em->red_shift);
   minmax_remove_def_if_unused(em->sc_pair);
   if (em->sc_addr != em->sw_addr)
      minmax_remove_def_if_unused(em->sc_addr);
   if (em->sw_addr != em->set_base)
      minmax_remove_def_if_unused(em->sw_addr);
   minmax_remove_def_if_unused(em->u64_off);
   minmax_remove_def_if_unused(em->set_base);
   if (em->set_ptr_addr != em->root)
      minmax_remove_def_if_unused(em->set_ptr_addr);
   minmax_remove_def_if_unused(em->root);
}

struct minmax_candidate {
   nir_tex_instr *tex;
   bool sampler_uniform;
   bool tex_uniform;
};

bool
hk_nir_lower_sampler_minmax(nir_shader *nir, enum agx_chip chip,
                            bool border_active)
{
   if (hk_chip_has_native_sampler_minmax(chip))
      return false;

   bool progress = false;
   const bool can_implicit_deriv =
      nir->info.stage == MESA_SHADER_FRAGMENT ||
      nir->info.derivative_group != DERIVATIVE_GROUP_NONE;

   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray candidates = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                hk_nir_tex_is_minmax_op(nir_instr_as_tex(instr))) {
               struct minmax_candidate cand = {
                  .tex = nir_instr_as_tex(instr),
               };
               util_dynarray_append(&candidates, cand);
            }
         }
      }

      if (!candidates.size) {
         util_dynarray_fini(&candidates);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_divergence);
      util_dynarray_foreach(&candidates, struct minmax_candidate, cand) {
         nir_tex_instr *tex = cand->tex;
         const int samp_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
         const int tex_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
         if (samp_idx >= 0) {
            nir_intrinsic_instr *bindless =
               find_bindless_sampler(tex->src[samp_idx].src.ssa);
            if (bindless) {
               cand->sampler_uniform = !tex->sampler_non_uniform &&
                                       !bindless->src[0].ssa->divergent;
            }
         }
         if (tex_idx >= 0) {
            cand->tex_uniform = !tex->texture_non_uniform &&
                                !tex->src[tex_idx].src.ssa->divergent;
         }
      }

      nir_builder b = nir_builder_create(impl);
      struct util_dynarray guarded_ifs = UTIL_DYNARRAY_INIT;
      struct util_dynarray sampler_cache = UTIL_DYNARRAY_INIT;
      bool impl_progress = false;

      util_dynarray_foreach(&candidates, struct minmax_candidate, cand) {
         nir_tex_instr *tex = cand->tex;
         const int samp_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
         const int tex_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
         const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (samp_idx < 0 || tex_idx < 0 || coord_idx < 0)
            continue;

         nir_intrinsic_instr *bindless =
            find_bindless_sampler(tex->src[samp_idx].src.ssa);
         if (!bindless)
            continue;

         const unsigned sampler_set = nir_intrinsic_desc_set(bindless);
         nir_def *sampler_desc_offs_B = bindless->src[0].ssa;
         nir_def *tex_handle = tex->src[tex_idx].src.ssa;
         nir_def *coord_src = tex->src[coord_idx].src.ssa;

         const int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
         const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         const int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
         const int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
         const int ddy_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
         const int min_lod_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_min_lod);

         nir_def *offset_src = off_idx >= 0 ? tex->src[off_idx].src.ssa : NULL;
         nir_def *lod_src = lod_idx >= 0 ? tex->src[lod_idx].src.ssa : NULL;
         nir_def *bias_src = bias_idx >= 0 ? tex->src[bias_idx].src.ssa : NULL;
         nir_def *ddx_src = ddx_idx >= 0 ? tex->src[ddx_idx].src.ssa : NULL;
         nir_def *ddy_src = ddy_idx >= 0 ? tex->src[ddy_idx].src.ssa : NULL;
         nir_def *min_lod_src =
            min_lod_idx >= 0 ? tex->src[min_lod_idx].src.ssa : NULL;

         /* Reuse the sampler descriptor address and reduction-mode check across
          * samples sharing the same canonical (set, offset) descriptor, and
          * hoist constant-offset checks to the structural CF LCA when shared
          * across sibling branches. Dynamic offsets never hoist past guards. */
         struct minmax_sampler_key key =
            make_minmax_sampler_key(sampler_set, sampler_desc_offs_B);
         nir_def *sw_addr = NULL;
         nir_def *red_mode = NULL;
         nir_def *is_minmax = NULL;
         struct minmax_sampler_cache_entry *hoist_cand = NULL;
         util_dynarray_foreach(&sampler_cache, struct minmax_sampler_cache_entry,
                               e) {
            if (!minmax_sampler_keys_equal(&e->key, &key))
               continue;
            nir_block *e_block = nir_def_instr(e->emitted.is_minmax)->block;
            if (block_dominates_cf_node(e_block, &tex->instr.block->cf_node)) {
               sw_addr = e->emitted.sw_addr;
               red_mode = e->emitted.red_mode;
               is_minmax = e->emitted.is_minmax;
               break;
            }
            if (key.is_const && e->key.is_const && !hoist_cand)
               hoist_cand = e;
         }

         if (!is_minmax && hoist_cand) {
            nir_block *e_block =
               nir_def_instr(hoist_cand->emitted.is_minmax)->block;
            nir_block *lca = structural_cf_lca_block(e_block, tex->instr.block);
            if (lca) {
               struct minmax_sampler_emitted old = hoist_cand->emitted;
               b.cursor = nir_after_block_before_jump(lca);
               emit_minmax_sampler_check(&b, sampler_set, true, key.const_off,
                                         NULL, &hoist_cand->emitted);
               nir_def_rewrite_uses(old.is_minmax,
                                    hoist_cand->emitted.is_minmax);
               nir_def_rewrite_uses(old.red_mode, hoist_cand->emitted.red_mode);
               nir_def_rewrite_uses(old.sw_addr, hoist_cand->emitted.sw_addr);
               remove_minmax_sampler_emitted(&old);

               sw_addr = hoist_cand->emitted.sw_addr;
               red_mode = hoist_cand->emitted.red_mode;
               is_minmax = hoist_cand->emitted.is_minmax;
            }
         }

         b.cursor = nir_before_instr(&tex->instr);
         if (!is_minmax) {
            struct minmax_sampler_cache_entry entry = {
               .key = key,
            };
            emit_minmax_sampler_check(&b, sampler_set, key.is_const,
                                      key.const_off, sampler_desc_offs_B,
                                      &entry.emitted);
            sw_addr = entry.emitted.sw_addr;
            red_mode = entry.emitted.red_mode;
            is_minmax = entry.emitted.is_minmax;
            util_dynarray_append(&sampler_cache, entry);
         }

         const bool implicit_deriv =
            (tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
            tex->sampler_dim != GLSL_SAMPLER_DIM_RECT && can_implicit_deriv;

         /* When the sampler handle is subgroup-uniform, is_minmax is uniform
          * across every quad so implicit derivatives stay inside if (is_minmax)
          * and ordinary weighted-average samples pay zero derivative cost.
          * Only compute derivatives outside the branch when the sampler itself
          * may diverge across lanes of a quad. */
         const bool defer_implicit_deriv =
            implicit_deriv && cand->sampler_uniform;
         if (implicit_deriv && !defer_implicit_deriv) {
            nir_def *coord_f32 =
               coord_src->bit_size == 32 ? coord_src : nir_f2f32(&b, coord_src);
            nir_def *spatial =
               nir_trim_vector(&b, coord_f32, spatial_coord_components(tex));
            ddx_src = nir_ddx(&b, spatial);
            ddy_src = nir_ddy(&b, spatial);
         }

         /* When custom-border emulation wraps this sample, guard its outer
          * weighted-average border blend so min/max samples use only their
          * per-tap border replacement. */
         if (border_active)
            guard_outer_border_if(&b, tex, tex_handle, coord_src, is_minmax,
                                  &guarded_ifs);

         b.cursor = nir_before_instr(&tex->instr);
         nir_if *nif = nir_push_if(&b, is_minmax);
         nir_def *minmax_res = emit_minmax_sample(
            &b, tex, chip, border_active, cand->sampler_uniform,
            cand->tex_uniform, defer_implicit_deriv, tex_handle, sampler_set,
            sampler_desc_offs_B, sw_addr, red_mode, coord_src, offset_src,
            lod_src, bias_src, ddx_src, ddy_src, min_lod_src);
         nir_push_else(&b, nif);
         nir_instr_remove(&tex->instr);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_pop_if(&b, nif);

         nir_def *orig_def = &tex->def;
         nir_def *phi = nir_if_phi(&b, minmax_res, orig_def);
         nir_foreach_use_including_if_safe(use_src, orig_def) {
            if (!nir_src_is_if(use_src) &&
                nir_src_use_instr(use_src) == nir_def_instr(phi))
               continue;
            nir_src_rewrite(use_src, phi);
         }

         impl_progress = true;
      }

      util_dynarray_fini(&sampler_cache);
      util_dynarray_fini(&guarded_ifs);
      util_dynarray_fini(&candidates);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}
