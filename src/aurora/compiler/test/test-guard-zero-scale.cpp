/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <vector>
#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "agx_test.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

nir_def *
emit_tex_shadow_txl(nir_builder *b, nir_def *coord, nir_def *cmp,
                    nir_def *lod, unsigned tex_idx)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->is_shadow = true;
   tex->is_new_style_shadow = true;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, cmp);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);

   nir_def_init(&tex->instr, &tex->def, 1, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

nir_def *
emit_tex_explicit(nir_builder *b, nir_texop op, nir_def *coord, nir_def *lod,
                  unsigned tex_idx)
{
   unsigned num_srcs = op == nir_texop_txl ? 2 : 1;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (op == nir_texop_txl)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

nir_def *
emit_tex_implicit(nir_builder *b, nir_texop op, nir_def *coord, nir_def *bias,
                  unsigned tex_idx)
{
   unsigned num_srcs = op == nir_texop_txb ? 2 : 1;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (op == nir_texop_txb)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

unsigned
count_ifs_recursive(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n++;
         n += count_ifs_recursive(&nif->then_list);
         n += count_ifs_recursive(&nif->else_list);
      }
   }
   return n;
}

unsigned
count_ifs(nir_shader *s)
{
   return count_ifs_recursive(&nir_shader_get_entrypoint(s)->body);
}

unsigned
count_top_level_tex(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

unsigned
count_tex_in_ifs(nir_shader *s)
{
   unsigned total = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex)
            total++;
      }
   }
   return total - count_top_level_tex(s);
}

struct EvalResult {
   uint32_t out_bits[4] = {};
   unsigned tex_execs = 0;
};

struct BitExactEvaluator {
   uint32_t in_bits[4] = {};
   uint32_t extra_bits[4] = {};
   std::map<const nir_def *, std::vector<uint32_t>> vals;
   const nir_block *prev_block = nullptr;
   EvalResult res;

   uint32_t get(const nir_src &src, unsigned comp = 0) const
   {
      return vals.at(src.ssa)[comp];
   }

   void eval_list(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_block) {
            eval_block(nir_cf_node_as_block(node));
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool cond = get(nif->condition) != 0;
            eval_list(cond ? &nif->then_list : &nif->else_list);
         } else {
            ADD_FAILURE() << "unexpected CF node";
         }
      }
   }

   void eval_block(nir_block *block)
   {
      std::vector<std::pair<const nir_def *, std::vector<uint32_t>>> phi_vals;
      nir_foreach_phi(phi, block) {
         nir_phi_src *ps =
            nir_phi_get_src_from_block(phi, (nir_block *)prev_block);
         ASSERT_NE(ps, nullptr);
         std::vector<uint32_t> v(phi->def.num_components);
         for (unsigned c = 0; c < phi->def.num_components; ++c)
            v[c] = get(ps->src, c);
         phi_vals.push_back({&phi->def, std::move(v)});
      }
      for (auto &kv : phi_vals)
         vals[kv.first] = std::move(kv.second);

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
            break;
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            std::vector<uint32_t> v(lc->def.num_components);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               v[c] = (uint32_t)nir_const_value_as_uint(lc->value[c],
                                                        lc->def.bit_size);
            vals[&lc->def] = std::move(v);
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info &info = nir_op_infos[alu->op];
            unsigned bits = nir_alu_type_get_type_size(info.output_type)
                               ? 0
                               : alu->def.bit_size;
            for (unsigned i = 0; i < info.num_inputs; ++i) {
               if (!bits && !nir_alu_type_get_type_size(info.input_types[i]))
                  bits = nir_src_bit_size(alu->src[i].src);
            }
            nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
            nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
            nir_const_value dst[NIR_MAX_VEC_COMPONENTS] = {};
            for (unsigned i = 0; i < info.num_inputs; ++i) {
               for (unsigned c = 0;
                    c < nir_ssa_alu_instr_src_components(alu, i); ++c) {
                  src[i][c] = nir_const_value_for_raw_uint(
                     get(alu->src[i].src, alu->src[i].swizzle[c]),
                     nir_src_bit_size(alu->src[i].src));
               }
               srcs[i] = src[i];
            }
            nir_eval_const_opcode(alu->op, dst, NULL, alu->def.num_components,
                                  bits ? bits : 32, srcs, 0);
            std::vector<uint32_t> v(alu->def.num_components);
            for (unsigned c = 0; c < alu->def.num_components; ++c)
               v[c] = (uint32_t)nir_const_value_as_uint(dst[c],
                                                        alu->def.bit_size);
            vals[&alu->def] = std::move(v);
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            res.tex_execs++;
            if (tex->is_shadow) {
               /* Deterministic shadow compare result in [+0.0, 1.0]. */
               float v = 0.25f * (float)((tex->texture_index % 4) + 1);
               vals[&tex->def] = {fui(v)};
            } else {
               std::vector<uint32_t> v(tex->def.num_components);
               for (unsigned c = 0; c < tex->def.num_components; ++c)
                  v[c] = fui(0.2f + 0.1f * (float)(tex->texture_index + c));
               vals[&tex->def] = std::move(v);
            }
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_input) {
               unsigned base = nir_intrinsic_base(intr);
               const uint32_t *arr = base == 0 ? in_bits : extra_bits;
               std::vector<uint32_t> v(intr->def.num_components, 0);
               for (unsigned c = 0; c < v.size() && c < 4; ++c)
                  v[c] = arr[c];
               vals[&intr->def] = std::move(v);
            } else if (intr->intrinsic == nir_intrinsic_store_output) {
               for (unsigned c = 0; c < nir_src_num_components(intr->src[0]);
                    ++c)
                  res.out_bits[c] = get(intr->src[0], c);
            } else {
               ADD_FAILURE() << "unexpected intrinsic in evaluator";
            }
            break;
         }
         default:
            ADD_FAILURE() << "unexpected instr in evaluator";
         }
      }
      prev_block = block;
   }
};

EvalResult
eval_exact(nir_shader *s, const uint32_t in0[4], const uint32_t in1[4])
{
   BitExactEvaluator ev;
   memcpy(ev.in_bits, in0, sizeof(ev.in_bits));
   memcpy(ev.extra_bits, in1, sizeof(ev.extra_bits));
   ev.eval_list(&nir_shader_get_entrypoint(s)->body);
   return ev.res;
}

bool
bits_ieee_equal(uint32_t a, uint32_t b)
{
   float fa = uif(a), fb = uif(b);
   if (std::isnan(fa) && std::isnan(fb))
      return true;
   /* Exact bit match including +0.0 vs -0.0. */
   return a == b;
}

/* Build a shadowed spotlight shader with exact + preserve:sz,inf,nan:
 *   cone = fsat(in0.z)
 *   scale = fmul(cone, in0.w)          // exact, preserve:sz,inf,nan
 *   p0..p3 = fmul(scale, color_i)      // exact, preserve:sz,inf,nan
 *   shadow = ffma(fsat(in0.x) * sum(4 shadow txl), 0.25, fsat(in0.y))
 *   spec_shadow = bcsel(flt(shadow, ambient), ambient, shadow)
 *   out.rgb = shadow * p0..p2, out.a = spec_shadow * p3 */
nir_shader *
build_exact_shadow_spotlight_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "exact_shadow_spot");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *in1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 1);

   nir_def *u = nir_channel(&b, in0, 0);
   nir_def *v = nir_channel(&b, in0, 1);
   nir_def *cone_in = nir_channel(&b, in0, 2);
   nir_def *atten = nir_channel(&b, in0, 3);
   nir_def *ambient = nir_channel(&b, in1, 0);
   nir_def *c_r = nir_channel(&b, in1, 1);
   nir_def *c_g = nir_channel(&b, in1, 2);
   nir_def *c_b = nir_channel(&b, in1, 3);

   b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
   nir_def *cone = nir_fsat(&b, cone_in);
   nir_def *scale = nir_fmul(&b, cone, atten);
   nir_def *p0 = nir_fmul(&b, scale, c_r);
   nir_def *p1 = nir_fmul(&b, scale, c_g);
   nir_def *p2 = nir_fmul(&b, scale, c_b);
   nir_def *p3 = nir_fmul(&b, scale, nir_imm_float(&b, 0.5f));

   /* 4x4 shadow projection + frcp + 4 shadow txl taps */
   nir_def *w = nir_fadd(&b, nir_fmul(&b, u, nir_imm_float(&b, 0.2f)),
                         nir_imm_float(&b, 1.0f));
   nir_def *inv_w = nir_frcp(&b, w);
   nir_def *su = nir_fmul(&b, nir_fadd(&b, u, nir_imm_float(&b, 0.5f)), inv_w);
   nir_def *sv = nir_fmul(&b, nir_fadd(&b, v, nir_imm_float(&b, 0.5f)), inv_w);
   nir_def *cmp = nir_fadd(&b, nir_fmul(&b, u, nir_imm_float(&b, 0.1f)),
                           nir_imm_float(&b, 0.5f));
   nir_def *lod0 = nir_imm_float(&b, 0.0f);

   nir_def *t0 = emit_tex_shadow_txl(
      &b, nir_vec2(&b, nir_fadd(&b, su, nir_imm_float(&b, -0.001f)), sv), cmp,
      lod0, 0);
   nir_def *t1 = emit_tex_shadow_txl(
      &b, nir_vec2(&b, nir_fadd(&b, su, nir_imm_float(&b, 0.001f)), sv), cmp,
      lod0, 1);
   nir_def *t2 = emit_tex_shadow_txl(
      &b, nir_vec2(&b, su, nir_fadd(&b, sv, nir_imm_float(&b, -0.001f))), cmp,
      lod0, 2);
   nir_def *t3 = emit_tex_shadow_txl(
      &b, nir_vec2(&b, su, nir_fadd(&b, sv, nir_imm_float(&b, 0.001f))), cmp,
      lod0, 3);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, t0, t1), nir_fadd(&b, t2, t3));
   nir_def *fade = nir_fsat(&b, nir_ffma(&b, u, nir_imm_float(&b, 2.0f),
                                         nir_imm_float(&b, 0.25f)));
   nir_def *faded = nir_fmul(&b, fade, sum);
   nir_def *bias = nir_fsat(&b, nir_ffma(&b, v, nir_imm_float(&b, 0.5f),
                                         nir_imm_float(&b, 0.1f)));
   nir_def *shadow = nir_ffma(&b, faded, nir_imm_float(&b, 0.25f), bias);

   nir_def *lt = nir_flt(&b, shadow, ambient);
   nir_def *spec_shadow = nir_bcsel(&b, lt, ambient, shadow);

   nir_def *out[4] = {
      nir_fmul(&b, shadow, p0),
      nir_fmul(&b, shadow, p1),
      nir_fmul(&b, shadow, p2),
      nir_fmul(&b, spec_shadow, p3),
   };
   nir_store_output(&b, nir_vec(&b, out, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf);
   return b.shader;
}

} /* namespace */

TEST(GuardZeroScale, ExactShadowSpotlightBitExactAcrossAllIeeeClasses)
{
   nir_shader *ref = build_exact_shadow_spotlight_shader();
   nir_shader *opt = nir_shader_clone(NULL, ref);

   nir_divergence_analysis(opt);
   ASSERT_TRUE(agx_nir_opt_guard_zero_scale(opt));
   nir_validate_shader(opt, "after guard_zero_scale iter 1");
   nir_opt_dce(opt);
   nir_divergence_analysis(opt);

   /* Second iteration guards inner shadow fade `fade = fsat(...)`. */
   EXPECT_TRUE(agx_nir_opt_guard_zero_scale(opt));
   nir_validate_shader(opt, "after guard_zero_scale iter 2");
   nir_opt_dce(opt);
   nir_divergence_analysis(opt);

   /* Third iteration must be a fixed point. */
   EXPECT_FALSE(agx_nir_opt_guard_zero_scale(opt));

   EXPECT_EQ(count_top_level_tex(opt), 0u);
   EXPECT_EQ(count_tex_in_ifs(opt), 4u);

   const uint32_t pos_zero = 0x00000000u;
   const uint32_t neg_zero = 0x80000000u;
   const uint32_t pos_inf = 0x7f800000u;
   const uint32_t neg_inf = 0xff800000u;
   const uint32_t qnan = 0x7fc00000u;

   const uint32_t cone_cases[] = {
      fui(-1.0f), pos_zero, neg_zero, fui(0.5f), fui(2.0f), pos_inf, neg_inf, qnan,
   };
   const uint32_t atten_cases[] = {
      pos_zero, neg_zero, fui(-0.5f), fui(1.0f), pos_inf, neg_inf, qnan,
   };
   const uint32_t ambient_cases[] = {
      pos_zero, neg_zero, fui(-1.0f), fui(0.2f), fui(5.0f), pos_inf, neg_inf, qnan,
   };
   const uint32_t color_cases[] = {
      fui(1.0f), fui(-2.0f), pos_zero, neg_zero, pos_inf, qnan,
   };

   for (uint32_t cone_b : cone_cases) {
      for (uint32_t atten_b : atten_cases) {
         for (uint32_t amb_b : ambient_cases) {
            for (uint32_t col_b : color_cases) {
               uint32_t in0[4] = {fui(0.3f), fui(0.4f), cone_b, atten_b};
               uint32_t in1[4] = {amb_b, col_b, fui(-0.75f), fui(0.25f)};
               EvalResult r_ref = eval_exact(ref, in0, in1);
               EvalResult r_opt = eval_exact(opt, in0, in1);
               for (unsigned c = 0; c < 4; ++c) {
                  ASSERT_TRUE(bits_ieee_equal(r_ref.out_bits[c],
                                              r_opt.out_bits[c]))
                     << "c=" << c << " cone=0x" << std::hex << cone_b
                     << " atten=0x" << atten_b << " amb=0x" << amb_b
                     << " col=0x" << col_b << " ref=0x" << r_ref.out_bits[c]
                     << " opt=0x" << r_opt.out_bits[c];
               }
               /* Verify all 4 shadow taps are skipped when cone <= 0 and atten is finite,
                * or when atten == +-0.0 (preferring deeper scale `scale = cone * atten`). */
               float fc = uif(cone_b), fa = uif(atten_b);
               if ((!(fc > 0.0f) && std::isfinite(fa)) || (fa == 0.0f && !std::isnan(fc))) {
                  EXPECT_EQ(r_opt.tex_execs, 0u);
               }
            }
         }
      }
   }

   ralloc_free(ref);
   ralloc_free(opt);
}

TEST(GuardZeroScale, InlineBlendHoistsBeforeTileLoadAndKeepsProtocol)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "inline_blend_fog");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0);
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in0 = nir_load_interpolated_input(
         &b, 4, 32, bary, nir_imm_int(&b, 0),
         .base = 0, .component = 0, .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *alpha_raw = nir_channel(&b, in0, 3);

      /* RGB-only work: 2 explicit-LOD txl + frcp + ALU. */
      nir_def *lod0 = nir_imm_float(&b, 0.0f);
      nir_def *lut0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v),
                                        lod0, 0);
      nir_def *lut1 = emit_tex_explicit(
         &b, nir_texop_txl,
         nir_vec2(&b, nir_fadd(&b, u, nir_imm_float(&b, 0.25f)), v), lod0, 1);
      nir_def *inv_l =
         nir_frcp(&b, nir_fmax(&b, nir_imm_float(&b, 1.0f), nir_channel(&b, lut0, 0)));
      nir_def *rgb[3];
      for (unsigned c = 0; c < 3; ++c) {
         nir_def *m = nir_fmul(&b, nir_channel(&b, lut0, c), inv_l);
         rgb[c] = nir_ffma(&b, nir_channel(&b, lut1, c),
                           nir_fadd(&b, m, nir_imm_float(&b, 0.5f)), m);
      }

      /* Tile load followed by SRC_ALPHA / ONE_MINUS_SRC_ALPHA inline blend. */
      nir_def *mask = nir_imm_intN_t(&b, 0xff, 16);
      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, mask, .base = 0, .format = PIPE_FORMAT_R8_UNORM);
      nir_def *src_a = nir_fsat(&b, alpha_raw);
      nir_def *inv_a = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, src_a));

      nir_def *out[4];
      for (unsigned c = 0; c < 3; ++c) {
         nir_def *src_c = nir_fsat(&b, rgb[c]);
         nir_def *pdst = nir_fmul(&b, nir_channel(&b, dst, c), inv_a);
         out[c] = nir_ffma(&b, src_c, src_a, pdst);
      }
      out[3] = nir_ffma(&b, src_a, src_a,
                        nir_fmul(&b, nir_channel(&b, dst, 3), inv_a));

      agx_test_store_local_pixel_agx(&b, nir_vec(&b, out, 4), mask,
                                     nir_undef(&b, 2, 16), 0, 0xf,
                                     PIPE_FORMAT_R8_UNORM);

      agx_preprocess_nir(b.shader);
      agx_nir_lower_texture(b.shader);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.fs.nr_samples = 1;
      key.fs.generated_blend = true;
      key.no_preamble = true;
      BITSET_SET(key.g17p_tile_partitions, 0);

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "chip=" << chip;
      ASSERT_NE(part.binary, nullptr) << "chip=" << chip;
      EXPECT_EQ(part.info.scratch_size, 0u) << "chip=" << chip;
      EXPECT_TRUE(part.info.reads_tib) << "chip=" << chip;

      /* Guard must wrap both RGB txl ops BEFORE load_local_pixel_agx, keeping
       * load_local_pixel_agx and store_local_pixel_agx in the final block. */
      EXPECT_GE(count_ifs(b.shader), 1u) << "chip=" << chip;
      EXPECT_EQ(count_top_level_tex(b.shader), 0u) << "chip=" << chip;
      EXPECT_EQ(count_tex_in_ifs(b.shader), 2u) << "chip=" << chip;

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_block *last_block = nir_impl_last_block(impl);
      unsigned loads_in_last = 0, stores_in_last = 0;
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op iop = nir_instr_as_intrinsic(instr)->intrinsic;
            if (iop == nir_intrinsic_load_local_pixel_agx) {
               EXPECT_EQ(blk, last_block);
               loads_in_last++;
            } else if (iop == nir_intrinsic_store_local_pixel_agx) {
               EXPECT_EQ(blk, last_block);
               stores_in_last++;
            }
         }
      }
      EXPECT_EQ(loads_in_last, 1u);
      EXPECT_EQ(stores_in_last, 1u);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(GuardZeroScale, FastMathOneMinusAndMixDiffGuardsSlice)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "one_minus_mix");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *u = nir_channel(&b, in0, 0);
   nir_def *v = nir_channel(&b, in0, 1);
   nir_def *base = nir_channel(&b, in0, 2);
   nir_def *t = nir_fsat(&b, nir_channel(&b, in0, 3));
   nir_def *inv_t = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, t));

   nir_def *t0 =
      emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v), nir_imm_float(&b, 0.0f), 0);
   nir_def *t1 =
      emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, v, u), nir_imm_float(&b, 1.0f), 1);

   nir_def *out[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *y = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
      nir_def *diff = nir_fadd(&b, y, nir_fneg(&b, base));
      out[c] = nir_ffma(&b, inv_t, diff, base);
   }
   nir_store_output(&b, nir_vec(&b, out, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_guard_zero_scale(b.shader));
   nir_validate_shader(b.shader, "after one_minus_mix");
   EXPECT_EQ(count_ifs(b.shader), 1u);
   EXPECT_EQ(count_top_level_tex(b.shader), 0u);
   EXPECT_EQ(count_tex_in_ifs(b.shader), 2u);

   ralloc_free(b.shader);
}

TEST(GuardZeroScale, FastMathSpecularSfuChainGuardedByNdotL)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fast_specular");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *x = nir_channel(&b, in0, 0);
   nir_def *y = nir_channel(&b, in0, 1);
   nir_def *ndotl = nir_fsat(&b, nir_channel(&b, in0, 2));
   nir_def *gloss = nir_channel(&b, in0, 3);

   /* 4 SFU ops + >= 12 ALU chain for specular */
   nir_def *len1 = nir_ffma(&b, x, x, nir_fmul(&b, y, y));
   nir_def *inv1 = nir_frsq(&b, nir_fadd(&b, len1, nir_imm_float(&b, 1e-4f)));
   nir_def *hx = nir_fmul(&b, x, inv1);
   nir_def *hy = nir_fmul(&b, y, inv1);
   nir_def *len2 = nir_ffma(&b, hx, hx, nir_fmul(&b, hy, hy));
   nir_def *inv2 = nir_frsq(&b, nir_fadd(&b, len2, nir_imm_float(&b, 1e-4f)));
   nir_def *ndoth = nir_fsat(&b, nir_ffma(&b, hx, inv2, nir_fmul(&b, hy, inv2)));
   nir_def *lg = nir_flog2(&b, ndoth);
   nir_def *pw = nir_fexp2(&b, nir_fmul(&b, lg, nir_ffma(&b, gloss, nir_imm_float(&b, 64.0f), nir_imm_float(&b, 1.0f))));
   nir_def *spec = nir_fadd(&b, nir_fmul(&b, pw, nir_imm_float(&b, 0.8f)), nir_imm_float(&b, 0.2f));
   nir_def *out = nir_fmul(&b, ndotl, spec);
   nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_guard_zero_scale(b.shader));
   nir_validate_shader(b.shader, "after fast_specular");
   EXPECT_EQ(count_ifs(b.shader), 1u);

   ralloc_free(b.shader);
}

TEST(GuardZeroScale, UniformScaleGuardsSingleExplicitTxl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "uniform_1txl");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *uv = nir_channels(&b, in0, 0x3);
   nir_def *u_scale = nir_load_preamble(&b, 1, 32, .base = 0);

   nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 0.0f), 0);
   nir_def *out[4];
   for (unsigned c = 0; c < 4; ++c)
      out[c] = nir_fmul(&b, u_scale, nir_channel(&b, t0, c));
   nir_store_output(&b, nir_vec(&b, out, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_guard_zero_scale(b.shader));
   nir_validate_shader(b.shader, "after uniform_1txl");
   EXPECT_EQ(count_ifs(b.shader), 1u);
   EXPECT_EQ(count_top_level_tex(b.shader), 0u);
   EXPECT_EQ(count_tex_in_ifs(b.shader), 1u);

   ralloc_free(b.shader);
}

TEST(GuardZeroScale, NegativeSafetyCasesNeverGuard)
{
   /* 1. preserve:nan / preserve:inf with non-shadow texture (unproven finiteness). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "preserve_nan_tex");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 1.0f), 1);

      b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_nan;
      nir_def *sum = nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0));
      nir_def *out = nir_fmul(&b, s, sum);
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. preserve:sz with possibly-negative finite y (fadd(fsat, -0.5)). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "preserve_sz_neg");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f), nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f), nir_imm_float(&b, 0.0f), 1);

      b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *y = nir_fadd(&b, nir_fadd(&b, t0, t1), nir_imm_float(&b, -0.5f));
      nir_def *out = nir_fmul(&b, s, y);
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Implicit-LOD tex / txb must never move into divergent if. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "implicit_tex");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_implicit(&b, nir_texop_tex, uv, NULL, 0);
      nir_def *t1 = emit_tex_implicit(&b, nir_texop_txb, uv, nir_imm_float(&b, 0.5f), 1);
      nir_def *out = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)));
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Unprofitable tiny slice (few ALU ops, no tex/loads/SFU). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "tiny_alu");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *y = nir_fadd(&b, nir_fmul(&b, u, v), nir_imm_float(&b, 1.0f));
      nir_def *out = nir_fmul(&b, s, y);
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. Escaping use of slice tex outside matched consumers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "escaping_tex");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 1.0f), 1);
      nir_def *r0 = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)));
      nir_def *r1 = nir_fadd(&b, nir_channel(&b, t0, 1), nir_channel(&b, t1, 1));
      nir_store_output(&b, nir_vec2(&b, r0, r1), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x3);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 6. Scale depends on tile load (DST_ALPHA): must not split load/store tile ops. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "dst_alpha_tile");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 1.0f), 1);
      nir_def *mask = nir_imm_intN_t(&b, 0xff, 16);
      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, mask, .base = 0, .format = PIPE_FORMAT_R8_UNORM);
      nir_def *dst_a = nir_fsat(&b, nir_channel(&b, dst, 3));
      nir_def *out[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *src_c = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         out[c] = nir_ffma(&b, src_c, dst_a, nir_channel(&b, dst, c));
      }
      agx_test_store_local_pixel_agx(&b, nir_vec(&b, out, 4), mask,
                                     nir_undef(&b, 2, 16), 0, 0xf,
                                     PIPE_FORMAT_R8_UNORM);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 7. Demote between tile load and consumer: must not hoist past demote. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "demote_barrier");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv, nir_imm_float(&b, 1.0f), 1);
      nir_def *mask = nir_imm_intN_t(&b, 0xff, 16);
      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, mask, .base = 0, .format = PIPE_FORMAT_R8_UNORM);
      nir_demote_if(&b, nir_flt(&b, nir_channel(&b, in0, 2), nir_imm_float(&b, 0.0f)));
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 3));
      nir_def *out[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *src_c = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         out[c] = nir_ffma(&b, src_c, s, nir_channel(&b, dst, c));
      }
      agx_test_store_local_pixel_agx(&b, nir_vec(&b, out, 4), mask,
                                     nir_undef(&b, 2, 16), 0, 0xf,
                                     PIPE_FORMAT_R8_UNORM);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 8. bcsel(flt(u, y), y, u) under preserve:sz can flip u = -0.0 sign bit. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "bcsel_u_lt_y_preserve_sz");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *u = nir_channel(&b, in0, 2);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 3));
      nir_def *t0 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                        nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                        nir_imm_float(&b, 0.0f), 1);

      b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *y = nir_fadd(&b, t0, t1);
      nir_def *m = nir_bcsel(&b, nir_flt(&b, u, y), y, u);
      nir_def *out = nir_fmul(&b, s, m);
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 9. Derivative intrinsic (ddx) must never move into divergent if. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "deriv_intrinsic");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *dx = nir_ddx(&b, u);
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, dx, v),
                                      nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, v, dx),
                                      nir_imm_float(&b, 1.0f), 1);
      nir_def *out = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, t0, 0),
                                              nir_channel(&b, t1, 0)));
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      /* t0 and t1 can be guarded, but ddx must remain outside the if. */
      EXPECT_TRUE(agx_nir_opt_guard_zero_scale(b.shader));
      nir_validate_shader(b.shader, "after deriv_intrinsic");
      unsigned top_ddx = 0;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_block)
            continue;
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_ddx)
               top_ddx++;
         }
      }
      EXPECT_EQ(top_ddx, 1u);
      ralloc_free(b.shader);
   }

   /* 10. Demote between consumers (without tile ops) must not hoist tex across demote. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "demote_between_consumers");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 3));
      nir_def *r0 = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, in0, 0),
                                             nir_imm_float(&b, 0.5f)));
      nir_demote_if(&b, nir_flt(&b, nir_channel(&b, in0, 2),
                                nir_imm_float(&b, 0.0f)));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 1.0f), 1);
      nir_def *r1 = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, t0, 0),
                                             nir_channel(&b, t1, 0)));
      nir_store_output(&b, nir_vec2(&b, r0, r1), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x3);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 11. Memory write / fence before consumer must not sink tex past it. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mem_sink_barrier");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 1.0f), 1);
      nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x1000));
      nir_fence_mem_to_tex_agx(&b);
      nir_def *out = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, t0, 0),
                                              nir_channel(&b, t1, 0)));
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 12. Memory write / fence between consumers must not hoist tex above it. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mem_hoist_barrier");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *r0 = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, in0, 0),
                                             nir_imm_float(&b, 0.5f)));
      nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x1000));
      nir_fence_mem_to_tex_agx(&b);
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 1.0f), 1);
      nir_def *r1 = nir_fmul(&b, s, nir_fadd(&b, nir_channel(&b, t0, 0),
                                             nir_channel(&b, t1, 0)));
      nir_store_output(&b, nir_vec2(&b, r0, r1), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x3);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 13. nir_op_fmax under preserve_signed_zero must not guard (GTN tie bug). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fmax_preserve_sz");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *u = nir_channel(&b, in0, 2);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 3));
      nir_def *t0 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                        nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                        nir_imm_float(&b, 0.0f), 1);
      nir_def *y = nir_fadd(&b, t0, t1);
      nir_def *m = nir_fmax(&b, y, u);
      b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *out = nir_fmul(&b, s, m);
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 14. 16-bit fsat under preserve_signed_zero may produce -0.0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fsat16_preserve_sz");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_f2f16(&b, nir_fsat(&b, nir_channel(&b, in0, 2)));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 1.0f), 1);

      b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *sum = nir_f2f16(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                            nir_channel(&b, t1, 0)));
      nir_def *y = nir_fsat(&b, sum);
      nir_def *out = nir_f2f32(&b, nir_fmul(&b, s, y));
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }

   /* 15. fp32 rounding cancellation chain evaluates negative (-0.25f) when
    * t0 = t1 = 0 despite exact-real lower bound +0.15; outward rounding must
    * reject preserve_signed_zero. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fp32_cancel_preserve_sz");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *s = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                        nir_imm_float(&b, 0.0f), 0);
      nir_def *t1 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                        nir_imm_float(&b, 0.0f), 1);

      b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *v1 = nir_fadd(&b, nir_fadd(&b, t0, t1),
                             nir_imm_float(&b, 16777216.0f));
      nir_def *v2 = nir_fadd(&b, v1, nir_imm_float(&b, 0.4f));
      nir_def *v3 = nir_fadd(&b, v2, nir_imm_float(&b, -16777216.0f));
      nir_def *v4 = nir_fadd(&b, v3, nir_imm_float(&b, -0.25f));
      nir_def *out = nir_fmul(&b, s, v4);
      nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(GuardZeroScale, Form2MaxConsumerBeforeScaleHoistsScaleCleanly)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "max_before_scale");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *uv = nir_channels(&b, in0, 0x3);
   nir_def *amb = nir_channel(&b, in0, 2);
   nir_def *cone_in = nir_channel(&b, in0, 3);

   nir_def *t0 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                     nir_imm_float(&b, 0.0f), 0);
   nir_def *t1 = emit_tex_shadow_txl(&b, uv, nir_imm_float(&b, 0.5f),
                                     nir_imm_float(&b, 0.0f), 1);
   nir_def *y = nir_fadd(&b, t0, t1);
   nir_def *m = nir_bcsel(&b, nir_flt(&b, y, amb), amb, y);

   /* Scale is defined AFTER the Form-2 max consumer `m`. */
   nir_def *s = nir_fsat(&b, cone_in);
   nir_def *out = nir_fmul(&b, s, m);
   nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

   nir_shader *ref = nir_shader_clone(NULL, b.shader);
   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_guard_zero_scale(b.shader));
   nir_validate_shader(b.shader, "after max_before_scale");
   EXPECT_EQ(count_top_level_tex(b.shader), 0u);
   EXPECT_EQ(count_tex_in_ifs(b.shader), 2u);

   uint32_t zero_in[4] = {fui(0.2f), fui(0.3f), fui(0.1f), fui(0.0f)};
   uint32_t pos_in[4] = {fui(0.2f), fui(0.3f), fui(0.1f), fui(0.75f)};
   uint32_t extra[4] = {};
   EvalResult r0_ref = eval_exact(ref, zero_in, extra);
   EvalResult r0_opt = eval_exact(b.shader, zero_in, extra);
   EXPECT_TRUE(bits_ieee_equal(r0_ref.out_bits[0], r0_opt.out_bits[0]));
   EXPECT_EQ(r0_opt.tex_execs, 0u);

   EvalResult r1_ref = eval_exact(ref, pos_in, extra);
   EvalResult r1_opt = eval_exact(b.shader, pos_in, extra);
   EXPECT_TRUE(bits_ieee_equal(r1_ref.out_bits[0], r1_opt.out_bits[0]));
   EXPECT_EQ(r1_opt.tex_execs, 2u);

   ralloc_free(ref);
   ralloc_free(b.shader);
}

TEST(GuardZeroScale, DenormPreserveUsesBitExactZeroGuardAndReachesFixpoint)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "denorm_preserve");
   b.shader->info.float_controls_execution_mode |=
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *uv = nir_channels(&b, in0, 0x3);
   nir_def *s = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                   nir_imm_float(&b, 0.0f), 0);
   nir_def *out = nir_fmul(&b, s, nir_channel(&b, t0, 0));
   nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1);

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_guard_zero_scale(b.shader));
   nir_validate_shader(b.shader, "after denorm_preserve iter 1");
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);

   /* Must reach fixed point (enclosing_if_proves_nonzero recognizes iand/ine). */
   EXPECT_FALSE(agx_nir_opt_guard_zero_scale(b.shader));

   /* Verify the guard condition uses bit-exact iand/ine, not fneu. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *nif = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         nif = nir_cf_node_as_if(node);
         break;
      }
   }
   ASSERT_NE(nif, nullptr);
   nir_alu_instr *cond_alu = nir_def_as_alu(nif->condition.ssa);
   EXPECT_EQ(cond_alu->op, nir_op_ine);

   ralloc_free(b.shader);
}
