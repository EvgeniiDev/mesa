/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

TEST(ShaderProfile, BoundedVertexStride)
{
   for (unsigned mode = 0; mode < 9; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_VERTEX;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index partial = agx_temp(ctx, AGX_SIZE_32);
      agx_iadd_to(b, partial, agx_zero(), x, 1);
      agx_index offset = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *shift = agx_iadd_to(b, offset, agx_immediate(mode == 4),
                                     partial, mode == 5 ? 3 : 4);
      shift->bounded_stride = mode != 1;
      if (mode == 2)
         agx_iadd(b, offset, x, 0);

      agx_instr *load = agx_device_load_to(
         b, agx_temp(ctx, AGX_SIZE_32), agx_uniform(0, AGX_SIZE_64),
         mode == 3 ? offset : agx_abs(offset), AGX_FORMAT_I32, 1, 0, false);
      load->memory_index_is_bytes = mode != 6;
      load->memory_byte_offset = -16;
      if (mode == 7)
         shift->saturate = true;
      if (mode == 8)
         load->format = AGX_FORMAT_I16;

      EXPECT_EQ(agx3_fold_bounded_stride(ctx), mode == 0 ? 1u : 0u);
      EXPECT_EQ(unsigned(load->src[1].value), mode == 0 ? partial.value : offset.value);
      EXPECT_EQ(bool(load->src[1].abs), mode != 3);
      EXPECT_EQ(bool(load->memory_index_is_bytes), mode != 0 && mode != 6);
      EXPECT_EQ(load->memory_byte_offset, -16);
      EXPECT_EQ(unsigned(load->shift), mode == 0 ? 2u : 0u);
      EXPECT_FALSE(agx3_fold_bounded_stride(ctx));
      ralloc_free(mem);
   }
}

} // namespace

TEST(ShaderProfile, SampledOffsetsRespectBothAllocatedAdds)
{
   for (unsigned mode = 0; mode <= 12; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto reg = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      agx_index tex = reg(8);
      tex.channels_m1 = mode == 11 ? 0 : 1;
      agx_texture_sample_to(b, tex, reg(4), agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, mode == 11 ? 1 : 3, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *x = agx_fadd_to(b, reg(12), reg(16), reg(10));
      agx_instr *y = agx_fadd_to(b, reg(14), reg(mode == 12 ? 30 : 8), reg(18));
      if (mode == 9)
         y->agx3_tex_coord_component = true;
      if (mode == 10)
         agx_device_store(b, reg(4), agx_uniform(4, AGX_SIZE_64), reg(8),
                          AGX_FORMAT_I32, 1, 2, false);

      /* RAW, WAW and WAR against each of the two adds. */
      unsigned dst = mode == 3 ? 12 : mode == 4 ? 14 : mode == 5 ? 16 :
                     mode == 6 ? 18 : mode == 7 ? 10 : mode == 8 ? 8 : 22;
      unsigned src = mode == 1 ? 12 : mode == 2 ? 14 : 24;
      agx_instr *first = agx_fadd_to(b, reg(dst), reg(src), reg(26));
      agx_instr *last = agx_fadd_to(b, reg(28), reg(14), reg(24));
      EXPECT_EQ(agx3_space_sample_offsets(b->shader), mode == 0);
      if (mode == 0) {
         EXPECT_EQ(first->link.next, &x->link);
         EXPECT_EQ(x->link.next, &y->link);
         EXPECT_EQ(y->link.next, &last->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, IndependentFilterTapsLeadWithFirstConsumer)
{
   enum Case { Reverse, Forward, Depends, Staged, Coherent, Barrier, OtherDim };
   for (unsigned mode = Reverse; mode <= OtherDim; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_instr *samples[5];
      agx_index first = agx_null();
      for (unsigned i = 0; i < 5; ++i) {
         agx_index offset = mode == Depends && i == 4 ?
            first : agx_uniform(10 + 2 * i, AGX_SIZE_32);
         agx_index t = agx_fadd(b, x, offset);
         if (i == 0)
            first = t;
         agx_index coord = agx_fmul(b, t, x);
         if (mode == Barrier && i == 2)
            agx_device_store(b, x, agx_uniform(4, AGX_SIZE_64), x,
                             AGX_FORMAT_I32, 1, 0, false);
         samples[i] = agx_texture_sample_to(
            b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coord, agx_zero(),
            agx_zero(), agx_zero(), agx_zero(), agx_null(),
            mode == OtherDim ? AGX_DIM_2D : AGX_DIM_2D_ARRAY,
            AGX_LOD_MODE_AUTO_LOD, 15, false, false, false, AGX_GATHER_NONE,
            false);
      }
      samples[2]->agx3_tex_coord_stage = mode == Staged;
      samples[1]->coherent = mode == Coherent;
      for (unsigned i = 0; i < 5; ++i) {
         agx_instr *sample = samples[mode == Forward ? i : 4 - i];
         agx_instr *split = agx_split(b, 4, sample->dest[0]);
         for (unsigned j = 0; j < 4; ++j)
            split->dest[j] = agx_temp(b->shader, AGX_SIZE_32);
      }

      EXPECT_EQ(agx3_schedule_filter_taps(b->shader), mode == Reverse);
      EXPECT_FALSE(agx3_schedule_filter_taps(b->shader));
      unsigned k = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
            ASSERT_LT(k, 5u);
            EXPECT_EQ(I, samples[mode == Reverse ? 4 - k : k]);
            ++k;
         }
      }
      EXPECT_EQ(k, 5u);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, VertexSampleHidesWaitWithoutCrossingPhysicalHazards)
{
   enum Case { Good, ReadsResult, WritesResult, WritesCoord, Stage, Overwrite,
               Use, Output, NoClamp, Multi, Store };
   for (unsigned mode = Good; mode <= Store; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto r = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      unsigned dst = mode == WritesResult ? 8 : mode == WritesCoord ? 4 : 16;
      agx_instr *mul =
         agx_fmul_to(b, r(dst), r(mode == ReadsResult ? 8 : 12), r(14));
      mul->agx3_tex_coord_stage = mode == Stage;
      agx_instr *prior = agx_fadd_to(b, r(mode == Overwrite ? 12 :
                                          mode == Output ? 16 : 20),
                                     r(mode == Use ? 16 : 22), r(24));
      if (mode == Store)
         agx_device_store(b, r(18), agx_uniform(4, AGX_SIZE_64), r(26),
                          AGX_FORMAT_I32, 1, 2, false);

      agx_index tex = r(8);
      tex.channels_m1 = mode == Multi;
      agx_instr *sample = agx_texture_sample_to(
         b, tex, r(4), agx_zero(), agx_zero(), agx_zero(), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, mode == Multi ? 3 : 1,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *add = agx_fadd_to(b, r(8), r(8), agx_zero());
      add->saturate = mode != NoClamp;
      EXPECT_EQ(agx3_space_vertex_sample(b->shader), mode == Good);
      if (mode == Good) {
         EXPECT_EQ(prior->link.next, &sample->link);
         EXPECT_EQ(sample->link.next, &mul->link);
         EXPECT_EQ(mul->link.next, &add->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, VertexClampAndScaleKeepAllDependencies)
{
   enum Case { Good, LoadReads, LoadWrites, Coherent, Reads, Writes, ScaleReads,
               ScaleWrites, Uniform };
   for (unsigned mode = Good; mode <= Uniform; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto r = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      agx_instr *sample = agx_texture_sample_to(
         b, r(8), r(4), agx_zero(), agx_zero(), agx_zero(), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 1,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *add = agx_fadd_to(b, r(8), r(8), agx_zero());
      add->saturate = true;
      agx_instr *load = agx_device_load_to(
         b, r(mode == LoadWrites ? 8 : 16), agx_uniform(4, AGX_SIZE_64),
         r(mode == LoadReads ? 8 : 22), AGX_FORMAT_I32, 1, 2, mode == Coherent);
      agx_instr *scale = agx_fmul_to(b, r(18), r(8),
                                    mode == Uniform ? r(20) :
                                                      agx_uniform(6, AGX_SIZE_32));
      agx_instr *mul = agx_fmul_to(
         b, r(mode == Writes ? 8 : mode == ScaleWrites ? 18 : 24),
         r(mode == Reads ? 8 : mode == ScaleReads ? 18 : 26), r(28));
      bool move = mode != LoadReads && mode != LoadWrites && mode != Coherent;
      EXPECT_EQ(agx3_space_vertex_sample(b->shader), move);
      EXPECT_EQ(sample->link.next, move ? &load->link : &add->link);
      if (move) {
         EXPECT_EQ(add->link.next, &scale->link);
         EXPECT_EQ(load->link.next, mode == Good ? &mul->link : &add->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, FragmentFetchGroupUsesOnlyIndependentReadSlots)
{
   enum Case { Good, IndexWAR, IndexWAW, CoordRAW, TexWAR, TexWAW,
               Coherent, Ordered, Stage, Store, NoUse };
   for (unsigned mode = Good; mode <= NoUse; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      auto r = [](unsigned n) { return agx_register(n, AGX_SIZE_32); };
      auto fetch = [&](unsigned n, unsigned c, unsigned src) {
         agx_index dst = r(n);
         dst.channels_m1 = c - 1;
         return agx_texture_load_to(
            b, dst, r(src), agx_zero(), agx_zero(), agx_uniform(6, AGX_SIZE_64),
            agx_zero(), agx_null(), AGX_DIM_2D_ARRAY, AGX_LOD_MODE_LOD_MIN,
            (1u << c) - 1, false, false);
      };
      agx_instr *first = fetch(8, 1, mode == IndexWAR ? 24 : 4);
      fetch(10, 1, 4);
      fetch(12, 1, 4);
      agx_instr *wide = fetch(14, 3, 4);
      wide->agx3_tex_coords_staged = mode == Stage;
      agx_instr *index = agx_device_load_to(
         b, r(mode == IndexWAW ? 18 : 24), agx_uniform(4, AGX_SIZE_64),
         agx_immediate(60), AGX_FORMAT_I32, 1, 2, mode == Coherent);
      index->memory_can_reorder = mode != Ordered;
      agx_instr *add = agx_iadd_to(b, r(26), r(mode == NoUse ? 22 : 24),
                                   agx_immediate(4), 0);
      agx_iadd_to(b, r(28), r(mode == TexWAR ? 46 : 26), agx_zero(), 0);
      agx_iadd_to(b, r(30), r(28), agx_zero(), 0);
      agx_iadd_to(b, r(32), r(30), agx_zero(), 1);
      if (mode == Store)
         agx_device_store(b, r(12), agx_uniform(8, AGX_SIZE_64), r(32),
                          AGX_FORMAT_I32, 1, 2, false);
      agx_device_load_to(b, r(mode == TexWAW ? 44 : 34),
                         agx_uniform(8, AGX_SIZE_64), r(32),
                         AGX_FORMAT_I32, 1, 2, false)->memory_can_reorder = true;
      agx_instr *urgent = fetch(40, 4, mode == CoordRAW ? 30 : 4);
      EXPECT_EQ(agx3_space_fetch_groups(b->shader), mode == Good);
      if (mode == Good) {
         EXPECT_EQ(index->link.next, &first->link);
         EXPECT_EQ(urgent->link.next, &wide->link);
         EXPECT_EQ(wide->link.next, &add->link);
         EXPECT_FALSE(agx3_space_fetch_groups(b->shader));
      } else {
         EXPECT_EQ(wide->link.next, &index->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, VolumeWriteJoinsAtLastCommonEdge)
{
   enum Case { Good, Set, Base, Coord, Level, Type, Coherent, Volatile,
               OtherDimension, FollowingInstruction, OneArm };
   for (unsigned mode = Good; mode <= OneArm; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "volume_write");
      b.shader->info.internal = false;
      nir_def *id = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, id, 0);
      nir_def *y = nir_channel(&b, id, 1);
      nir_def *z = nir_channel(&b, id, 2);
      auto write = [&](bool second) {
         nir_def *p = nir_load_preamble(&b, 1, 32,
                                       .base = second && mode == Base ? 4 : 2);
         nir_def *img = nir_bindless_image_agx(
            &b, p, .desc_set = second && mode == Set ? 8u : 4u);
         nir_def *xyz = nir_vec4(&b, x, y, second && mode == Coord ? y : z,
                                 nir_undef(&b, 1, 32));
         nir_def *zero = nir_imm_intN_t(&b, 0, 16);
         nir_def *level = second && mode == Level ? nir_imm_intN_t(&b, 1, 16)
                                                  : zero;
         nir_def *value = nir_imm_vec4(&b, second ? 0 : 1, 2, 3, 4);
         enum gl_access_qualifier access =
            mode == Coherent ? ACCESS_COHERENT :
            mode == Volatile ? ACCESS_VOLATILE : ACCESS_NON_READABLE;
         nir_intrinsic_instr *st = nir_bindless_image_store(
            &b, img, xyz, zero, value, level,
            .image_dim = mode == OtherDimension ? GLSL_SAMPLER_DIM_2D
                                                : GLSL_SAMPLER_DIM_3D,
            .src_type = second && mode == Type ? nir_type_uint32
                                               : nir_type_float32);
         nir_intrinsic_set_access(st, access);
         return st;
      };
      nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, x, 0));
      nir_intrinsic_instr *store = write(false);
      if (mode == FollowingInstruction)
         nir_iadd_imm(&b, y, 1);
      nir_push_else(&b, nif);
      if (mode != OneArm)
         write(true);
      nir_pop_if(&b, nif);
      nir_intrinsic_instr *fence = nir_barrier(
         &b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
         .memory_semantics = NIR_MEMORY_ACQ_REL,
         .memory_modes = nir_var_mem_shared);
      EXPECT_EQ(agx_nir_join_volume_writes(b.shader), mode == Good);
      if (mode == Good) {
         EXPECT_EQ(nir_instr_next(&store->instr), &fence->instr);
         unsigned count = 0;
         nir_foreach_phi (phi, fence->instr.block) {
            EXPECT_EQ(phi->def.num_components, 1);
            ++count;
         }
         EXPECT_EQ(count, 4u);
         nir_validate_shader(b.shader, "joined volume");
         EXPECT_FALSE(agx_nir_join_volume_writes(b.shader));
      } else {
         EXPECT_EQ(store->instr.block, nir_if_last_then_block(nif));
      }
      ralloc_free(b.shader);
   }
}
