/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only regression tests for AGX3B compact 88B vs candidate 304B ray-query
 * CDM stream splitting, control-stream merge gating, indirect SCS contract
 * validation, shader-binary deserialization gating, and the per-profile grouping
 * of vkCmdTraceRays* kernels. */
#undef NDEBUG
#include <assert.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_compile.h"
#include "agx_nir_gen1_ray_query.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_gen1_rt_indirect_contract.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_abi.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"
#include "util/blob.h"
#include "vk_alloc.h"

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return error;
}

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct agx_bo state_bo;
   struct agx_bo compact_bo;
   uint8_t streams_buf[16 * 1024 * 64];
   uint8_t main_buf[64 * 1024];
};

#define MAIN_BASE UINT64_C(0x30000000)

static struct fixture g_fixture;

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.params.gpu_generation = 17;
   f->pdev.dev.params.num_clusters_total = 2;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.gpu_generation = 17;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.gen1_native_rq = true;
   f->dev.gen1_rq_instances = true;
   f->dev.gen1_rq_candidates = true;
   f->dev.gen1_rq_state = &f->state_bo;
   f->dev.gen1_rq_compact_state = &f->compact_bo;
   u_rwlock_init(&f->dev.host_alias.patch_lock);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.control_streams);
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;
   f->cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f->cmd.large_bos = UTIL_DYNARRAY_INIT;
   f->cmd.uploader.streams.map = f->streams_buf;
   f->cmd.uploader.streams.capacity = sizeof(f->streams_buf);
   f->cmd.uploader.streams.base = UINT64_C(0x20000000);
   f->cmd.uploader.main.map = f->main_buf;
   f->cmd.uploader.main.capacity = sizeof(f->main_buf);
   f->cmd.uploader.main.base = MAIN_BASE;
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.large_bos);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
}

static struct hk_cs *
alloc_cdm_cs(struct hk_cmd_buffer *cmd, uint8_t *buf, size_t cap, size_t used,
             uint32_t cmds, bool gen1_rq, bool compact)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs != NULL);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->start = buf;
   cs->current = buf + used;
   cs->end = buf + cap;
   cs->stats.cmds = cmds;
   cs->stats.calls = cmds;
   cs->sync.kind = HK_SYNC_COMPUTE;
   cs->gen1_native_rq = gen1_rq;
   cs->gen1_native_rq_compact = compact;
   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static void
test_agx3b_rq_stream_split_and_sync_cut(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);

   /* 1. Start with a compact 88B ray-query dispatch on cs1. */
   struct hk_cs *cs1 = hk_cmd_buffer_get_cs(&f->cmd, true);
   assert(cs1 != NULL);
   cs1->gen1_native_rq = true;
   cs1->gen1_native_rq_compact = true;
   cs1->stats.cmds = 1;
   cs1->stats.calls = 1;
   cs1->current = (uint8_t *)cs1->start + 64;

   /* Same-profile compact dispatch and non-RQ dispatch stay in cs1. */
   assert(hk_cmd_buffer_agx3b_rq_profile_cs(&f->cmd, &f->cmd.current_cs.cs, cs1,
                                            true, true) == cs1);
   assert(hk_cmd_buffer_agx3b_rq_profile_cs(&f->cmd, &f->cmd.current_cs.cs, cs1,
                                            false, false) == cs1);
   assert(list_length(&f->cmd.control_streams) == 1);

   /* 2. Switching to a candidate 304B ray-query dispatch splits into cs2 with
    * an explicit sync cut waiting on cs1. */
   struct hk_cs *cs2 = hk_cmd_buffer_agx3b_rq_profile_cs(
      &f->cmd, &f->cmd.current_cs.cs, cs1, true, false);
   assert(cs2 != NULL && cs2 != cs1);
   assert(f->cmd.current_cs.cs == cs2);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(!cs2->gen1_native_rq && !cs2->gen1_native_rq_compact);
   assert(cs2->sync.dep[hk_sync_sq(cs1)].cut == cs1);

   cs2->gen1_native_rq = true;
   cs2->gen1_native_rq_compact = false;
   cs2->stats.cmds = 1;
   cs2->stats.calls = 1;
   cs2->current = (uint8_t *)cs2->start + 64;

   /* Same-profile candidate dispatch stays in cs2. */
   assert(hk_cmd_buffer_agx3b_rq_profile_cs(&f->cmd, &f->cmd.current_cs.cs, cs2,
                                            true, false) == cs2);
   assert(list_length(&f->cmd.control_streams) == 2);

   /* 3. Switching back to compact 88B splits into cs3 waiting on cs2. */
   struct hk_cs *cs3 = hk_cmd_buffer_agx3b_rq_profile_cs(
      &f->cmd, &f->cmd.current_cs.cs, cs2, true, true);
   assert(cs3 != NULL && cs3 != cs2 && cs3 != cs1);
   assert(f->cmd.current_cs.cs == cs3);
   assert(list_length(&f->cmd.control_streams) == 3);
   assert(!cs3->gen1_native_rq && !cs3->gen1_native_rq_compact);
   assert(cs3->sync.dep[hk_sync_sq(cs2)].cut == cs2);

   cs3->gen1_native_rq = true;
   cs3->gen1_native_rq_compact = true;
   cs3->stats.cmds = 1;
   cs3->stats.calls = 1;
   cs3->current = (uint8_t *)cs3->start + 64;

   hk_cmd_buffer_end_compute(&f->cmd);
   assert(f->cmd.current_cs.cs == NULL);

   /* 4. vkEndCommandBuffer's merge pass must keep all three alternating-profile
    * streams unmerged and preserve their distinct gen1_native_rq_compact flags. */
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 3);

   struct hk_cs *seen[3] = {NULL, NULL, NULL};
   unsigned idx = 0;
   list_for_each_entry(struct hk_cs, it, &f->cmd.control_streams, node) {
      assert(idx < 3);
      seen[idx++] = it;
   }
   assert(seen[0] == cs1 && seen[0]->gen1_native_rq &&
          seen[0]->gen1_native_rq_compact);
   assert(seen[1] == cs2 && seen[1]->gen1_native_rq &&
          !seen[1]->gen1_native_rq_compact);
   assert(seen[2] == cs3 && seen[2]->gen1_native_rq &&
          seen[2]->gen1_native_rq_compact);

   /* 5. Submit-time sync resolution emits explicit CDM barriers across cuts. */
   struct hk_queue queue = {0};
   struct hk_cmd_buffer *cmds[] = {&f->cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));
   assert(cs1->sync.resolved.index == 1);
   assert(cs2->sync.resolved.index == 2);
   assert(cs3->sync.resolved.index == 3);
   assert(cs2->sync.resolved.barrier[HK_SYNC_CDM] == cs1->sync.resolved.index);
   assert(cs3->sync.resolved.barrier[HK_SYNC_CDM] == cs2->sync.resolved.index);

   fixture_fini(f);
}

static void
test_agx3b_rq_merge_control_streams_matrix(void)
{
   struct fixture *f = &g_fixture;
   static uint8_t buf_a[0x1000], buf_b[0x1000], buf_c[0x1000];

   /* 1. [compact, candidate] stay separate. */
   fixture_init(f);
   struct hk_cs *a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, true);
   struct hk_cs *b = alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->gen1_native_rq && a->gen1_native_rq_compact);
   assert(b->gen1_native_rq && !b->gen1_native_rq_compact);
   fixture_fini(f);

   /* 2. [candidate, compact] stay separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, false);
   b = alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, true);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->gen1_native_rq && !a->gen1_native_rq_compact);
   assert(b->gen1_native_rq && b->gen1_native_rq_compact);
   fixture_fini(f);

   /* 3. [compact, compact] merge into one compact stream. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, true);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, true);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 1);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && a->gen1_native_rq_compact);
   fixture_fini(f);

   /* 4. [candidate, candidate] merge into one candidate stream. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, false);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 1);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && !a->gen1_native_rq_compact);
   fixture_fini(f);

   /* 5. [compact, non-RQ, candidate]: first two merge as compact, third stays separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, true);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, false, false);
   struct hk_cs *c = alloc_cdm_cs(&f->cmd, buf_c, sizeof(buf_c), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && a->gen1_native_rq_compact);
   assert(c->stats.cmds == 1 && c->gen1_native_rq && !c->gen1_native_rq_compact);
   fixture_fini(f);

   /* 6. [non-RQ, compact, candidate]: first two merge as compact, third stays separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, false, false);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, true);
   c = alloc_cdm_cs(&f->cmd, buf_c, sizeof(buf_c), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && a->gen1_native_rq_compact);
   assert(c->stats.cmds == 1 && c->gen1_native_rq && !c->gen1_native_rq_compact);
   fixture_fini(f);

   /* 7. [non-RQ, candidate, compact]: first two merge as candidate, third stays separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, false, false);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, false);
   c = alloc_cdm_cs(&f->cmd, buf_c, sizeof(buf_c), 64, 1, true, true);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && !a->gen1_native_rq_compact);
   assert(c->stats.cmds == 1 && c->gen1_native_rq && c->gen1_native_rq_compact);
   fixture_fini(f);
}

static void
test_agx3b_rq_indirect_contract(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);

   struct hk_gen1_rt_indirect_contract compact = {0};
   const uint64_t compact_layout =
      hk_gen1_ray_query_scs_layout_for(&f->dev, false);
   assert(compact_layout == HK_GEN1_RT_COMPACT_LAYOUT);
   assert(hk_gen1_rt_indirect_contract_init(compact_layout, &compact));
   assert(compact.cliques == 96);
   assert(compact.physical_slots == HK_GEN1_RQ_PHYSICAL_SLOTS);
   assert(compact.query_base == 0x2f8000);
   assert(compact.query_stride == 88u * 32u);
   assert(compact.driver_end == 0x2f8000 + 96u * 88u * 32u);

   struct hk_gen1_rt_indirect_contract candidate = {0};
   const uint64_t candidate_layout =
      hk_gen1_ray_query_scs_layout_for(&f->dev, true);
   assert(candidate_layout == HK_GEN1_RT_CANDIDATE_LAYOUT);
   assert(hk_gen1_rt_indirect_contract_init(candidate_layout, &candidate));
   assert(candidate.cliques == 96);
   assert(candidate.physical_slots == HK_GEN1_RQ_PHYSICAL_SLOTS);
   assert(candidate.query_base == 0x2f8000);
   assert(candidate.query_stride == 304u * 32u);
   assert(candidate.driver_end == 0x2f8000 + 96u * 304u * 32u);

   /* Every native AGX3B libagx table must satisfy the indirect trace-rays
    * setup metadata contract (including when rodata folds away and push_count
    * equals AGX_ABI_AGX3_PRECOMP_ARG_HALFS + sizeof(args) / 2 == 24). */
   const uint32_t *const *agx3b_tables[] = {
      libagx_g15g,
      libagx_g15s,
      libagx_g16g,
      libagx_g17p,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3b_tables); ++i) {
      const struct agx_precompiled_kernel_info *setup_info =
         (const void *)agx3b_tables[i][LIBAGX_TRACE_RAYS_INDIRECT_SETUP];
      assert(hk_gen1_trace_rays_indirect_setup_info_valid(setup_info));
   }

   struct agx_precompiled_kernel_info synth =
      *(const struct agx_precompiled_kernel_info *)
         libagx_g16g[LIBAGX_TRACE_RAYS_INDIRECT_SETUP];
   synth.push_count = AGX_ABI_AGX3_PRECOMP_ARG_HALFS +
                      sizeof(struct libagx_trace_rays_indirect_setup_args) / 2;
   assert(hk_gen1_trace_rays_indirect_setup_info_valid(&synth));
   synth.push_count--;
   assert(!hk_gen1_trace_rays_indirect_setup_info_valid(&synth));
   assert(!hk_gen1_trace_rays_indirect_setup_info_valid(NULL));

   /* Reject unsupported layouts and NULL out pointer. */
   assert(!hk_gen1_rt_indirect_contract_init(0, &compact));
   assert(!hk_gen1_rt_indirect_contract_init(UINT64_C(0x0028000060000070),
                                             &compact));
   assert(!hk_gen1_rt_indirect_contract_init(compact_layout, NULL));

   fixture_fini(f);
}

static void
test_agx3b_rq_deserialize_requires_compact_state(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);

   struct hk_shader *in = calloc(1, sizeof(*in));
   struct hk_shader *out = calloc(1, sizeof(*out));
   assert(in && out);

   /* 1. Compact-RQ shader rejects when gen1_rq_compact_state is absent. */
   in->info.stage = MESA_SHADER_COMPUTE;
   in->info.agx3b_gen1_rq_compact = true;
   in->b.info.uses_ray_traversal = true;

   struct blob blob;
   blob_init(&blob);
   hk_shader_serialize(&f->dev.vk, in, &blob);
   assert(!blob.out_of_memory);

   f->dev.gen1_rq_compact_state = NULL;
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_deserialize_shader(&f->dev, &reader, out, true, false) ==
          VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* 2. Same compact-RQ shader succeeds when gen1_rq_compact_state is present. */
   f->dev.gen1_rq_compact_state = &f->compact_bo;
   memset(out, 0, sizeof(*out));
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_deserialize_shader(&f->dev, &reader, out, true, false) ==
          VK_SUCCESS);
   assert(out->info.agx3b_gen1_rq_compact);
   blob_finish(&blob);

   /* 3. Candidate-RQ shader succeeds even when gen1_rq_compact_state is NULL. */
   memset(in, 0, sizeof(*in));
   in->info.stage = MESA_SHADER_COMPUTE;
   in->info.agx3b_gen1_rq_compact = false;
   in->b.info.uses_ray_traversal = true;
   blob_init(&blob);
   hk_shader_serialize(&f->dev.vk, in, &blob);
   assert(!blob.out_of_memory);

   f->dev.gen1_rq_compact_state = NULL;
   memset(out, 0, sizeof(*out));
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_deserialize_shader(&f->dev, &reader, out, true, false) ==
          VK_SUCCESS);
   assert(!out->info.agx3b_gen1_rq_compact);
   blob_finish(&blob);

   free(out);
   free(in);
   fixture_fini(f);
}

static nir_shader *
build_compact_rq_shader(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "agx3b_compact_rq_layout_test");
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *qd = nir_build_deref_var(&b, q);

   nir_rq_initialize(&b, &qd->def, nir_imm_int64(&b, 0x100000000ull),
                     nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                     nir_imm_float(&b, 0.001f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                     nir_imm_float(&b, 100.0f));
   nir_push_loop(&b);
   nir_def *more = nir_rq_proceed(&b, 1, &qd->def);
   nir_push_if(&b, nir_inot(&b, more));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *t = nir_rq_load(&b, 1, 32, &qd->def, .committed = true,
                            .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(&b, t, nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4, .write_mask = 1);
   return b.shader;
}

static void
test_agx3b_rq_compact_layout_all_agx3b_chips(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);
   glsl_type_singleton_init_or_ref();

   nir_shader *cs = build_compact_rq_shader(MESA_SHADER_COMPUTE);
   nir_shader *fs = build_compact_rq_shader(MESA_SHADER_FRAGMENT);
   nir_shader *vs = build_compact_rq_shader(MESA_SHADER_VERTEX);

   /* Every native AGX3B chip (M3/M3 Pro/M3 Max/M4/M4 Pro/Max/A18 Pro) uses
    * the compact 88 B/thread Profile 1 layout for eligible compute queries. */
   const enum agx_chip agx3b_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3b_chips); ++i) {
      f->dev.dev.chip = agx3b_chips[i];
      f->pdev.dev.chip = agx3b_chips[i];

      const struct agx_gen1_ray_query_layout cs_layout =
         hk_gen1_ray_query_layout(&f->dev, cs, 0);
      assert(cs_layout.instance_traversal);
      assert(!cs_layout.candidates);
      assert(cs_layout.launch_header == 0x110000);
      assert(cs_layout.payload_uniform == 124);
      assert(cs_layout.status_uniform == 130);

      /* Graphics stages stay on the 304 B/thread candidate layout. */
      const struct agx_gen1_ray_query_layout fs_layout =
         hk_gen1_ray_query_layout(&f->dev, fs, 0);
      assert(fs_layout.candidates);
      assert(fs_layout.launch_header == 0x210000);

      const struct agx_gen1_ray_query_layout vs_layout =
         hk_gen1_ray_query_layout(&f->dev, vs, VK_SHADER_STAGE_FRAGMENT_BIT);
      assert(vs_layout.candidates);
      assert(vs_layout.launch_header == 0x210000);
   }

   /* Non-AGX3B chips do not select the AGX3B compact SCS layout. */
   const enum agx_chip non_agx3b_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_agx3b_chips); ++i) {
      f->dev.dev.chip = non_agx3b_chips[i];
      f->pdev.dev.chip = non_agx3b_chips[i];

      const struct agx_gen1_ray_query_layout cs_layout =
         hk_gen1_ray_query_layout(&f->dev, cs, 0);
      assert(cs_layout.candidates);
      assert(cs_layout.launch_header == 0x210000);
   }

   /* Without instance traversal enabled, compact SCS is not selected. */
   f->dev.dev.chip = AGX_CHIP_G15G;
   f->dev.gen1_rq_instances = false;
   f->dev.gen1_rq_candidates = false;
   const struct agx_gen1_ray_query_layout no_inst =
      hk_gen1_ray_query_layout(&f->dev, cs, 0);
   assert(!no_inst.instance_traversal);
   assert(!no_inst.candidates);
   assert(no_inst.status_uniform == 128);

   ralloc_free(vs);
   ralloc_free(fs);
   ralloc_free(cs);
   glsl_type_singleton_decref();
   fixture_fini(f);
}

static struct hk_api_shader *
alloc_test_api_shader(mesa_shader_stage stage, unsigned sample_variants)
{
   struct hk_api_shader *api = calloc(1, hk_api_shader_size(stage, sample_variants));
   assert(api != NULL);
   api->vk.stage = stage;
   api->g17p_sample_variants = sample_variants;
   return api;
}

static void
test_agx3b_rt_pipeline_rq_profile(void)
{
   struct hk_api_shader *no_rq = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_api_shader *compact = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_api_shader *candidate = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_api_shader *mixed_var = alloc_test_api_shader(MESA_SHADER_COMPUTE, 2);

   compact->variants[0].b.info.uses_ray_traversal = true;
   compact->variants[0].info.agx3b_gen1_rq_compact = true;

   candidate->variants[0].b.info.uses_ray_traversal = true;
   candidate->variants[0].info.agx3b_gen1_rq_compact = false;

   mixed_var->variants[0].b.info.uses_ray_traversal = true;
   mixed_var->variants[0].info.agx3b_gen1_rq_compact = true;
   mixed_var->variants[1].b.info.uses_ray_traversal = true;
   mixed_var->variants[1].info.agx3b_gen1_rq_compact = false;

   struct hk_rt_kernel kernels[2] = {0};
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = 2,
      .kernels = kernels,
   };

   /* 1. No traversal across kernels. */
   kernels[0].shader = no_rq;
   kernels[1].shader = no_rq;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_NONE);

   /* 2. Uniform compact (including when one kernel doesn't traverse). */
   kernels[0].shader = no_rq;
   kernels[1].shader = compact;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_COMPACT);

   /* 3. gen1_rq_instances == false collapses compact to candidate. */
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, false) ==
          HK_RT_RQ_PROFILE_CANDIDATE);

   /* 4. Uniform candidate (including with non-traversing kernel). */
   kernels[0].shader = candidate;
   kernels[1].shader = no_rq;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_CANDIDATE);

   /* 5. Mixed compact + candidate across kernels. */
   kernels[0].shader = compact;
   kernels[1].shader = candidate;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_MIXED);
   /* With gen1_rq_instances == false both collapse to candidate. */
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, false) ==
          HK_RT_RQ_PROFILE_CANDIDATE);

   /* 6. Mixed variants within one kernel. */
   kernels[0].shader = mixed_var;
   kernels[1].shader = no_rq;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_MIXED);

   /* 7. NULL kernel entry is ignored safely. */
   kernels[0].shader = NULL;
   kernels[1].shader = compact;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_COMPACT);

   free(mixed_var);
   free(candidate);
   free(compact);
   free(no_rq);
}

/*
 * vkCmdTraceRays* with a pipeline of several raygen kernels.
 *
 * The entry points and hk_cmd_trace_rays.c are the driver's. The wrappers below
 * stand in for the launches they record, taking streams as the driver does, and
 * rt_replay() then executes the streams in order the way the GPU would: the
 * selections run on a host model of libagx/draws.cl, and Stream Links are
 * followed to the slot the selection wrote.
 */
#define RT_MAX_KERNELS 8
#define RT_MAX_EVENTS  64
/* The words of a kernel's launch template that name the kernel here. */
#define RT_LAUNCH_TAG  0x20000000u
#define RT_RETURN      0x80000000u

enum rt_event_kind {
   RT_SELECT_SETUP,
   RT_SELECT_LAUNCH,
   RT_DISPATCH,
};

struct rt_event {
   enum rt_event_kind kind;
   struct hk_cs *cs;
   union {
      struct libagx_trace_rays_select_setup_args setup;
      struct libagx_trace_rays_select_launch_args launch;
      struct {
         unsigned kernel;
         uint64_t groups;
      } dispatch;
   };
   /* What the driver recorded after the selection. */
   const uint8_t *after;
};

static struct {
   bool active;
   struct fixture *f;
   struct hk_ray_tracing_pipeline pipeline;
   struct hk_rt_kernel kernels[RT_MAX_KERNELS];
   struct rt_event events[RT_MAX_EVENTS];
   unsigned event_count;
   /* Kernels (bit set) that cannot be templated. */
   uint32_t no_template;

   /* Application memory. */
   struct agx_ptr sbt, indirect;
   /* When set, a raygen kernel leaves this handle and launch size behind for
    * the next trace. */
   uint32_t next_handle;

   unsigned launches;
   unsigned launched_kernel;
   struct hk_cs *launched_cs;
   VkDispatchIndirectCommand launched_groups;
} rt;

static void *
rt_cpu(uint64_t gpu)
{
   assert(gpu >= MAIN_BASE && gpu < MAIN_BASE + sizeof(rt.f->main_buf));
   return rt.f->main_buf + (gpu - MAIN_BASE);
}

static struct rt_event *
rt_event(enum rt_event_kind kind, struct hk_cs *cs)
{
   assert(rt.event_count < RT_MAX_EVENTS);
   struct rt_event *e = &rt.events[rt.event_count++];
   *e = (struct rt_event){.kind = kind, .cs = cs};
   return e;
}

static unsigned
rt_kernel_index(const struct hk_api_shader *shader)
{
   for (unsigned k = 0; k < rt.pipeline.kernel_count; ++k) {
      if (rt.kernels[k].shader == shader)
         return k;
   }
   UNREACHABLE("not a kernel of the pipeline");
}

/* Whether the driver launches the kernel with the compact layout. */
static bool
rt_kernel_compact(const struct hk_shader *s)
{
   return s->info.agx3b_gen1_rq_compact && rt.f->dev.gen1_rq_instances;
}

/* Take the space of one launch in the stream. */
static void
rt_append_launch(struct hk_cs *cs)
{
   memset(cs->current, 0, AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   cs->current =
      (uint8_t *)cs->current + AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   cs->stats.cmds++;
}

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   if (!rt.active) {
      __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
      return;
   }

   /* A selection is one invocation whose writes its consumers can read. */
   assert(!agx_is_indirect(grid) && grid.count[0] == 1 && grid.count[1] == 1 &&
          grid.count[2] == 1);
   assert(barrier == AGX_BARRIER_ALL);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   assert(cs != NULL);

   struct rt_event *e;
   if (idx == LIBAGX_TRACE_RAYS_SELECT_LAUNCH) {
      e = rt_event(RT_SELECT_LAUNCH, cs);
      assert(data_size == sizeof(e->launch));
      memcpy(&e->launch, data, data_size);
   } else {
      assert(idx == LIBAGX_TRACE_RAYS_SELECT_SETUP);
      e = rt_event(RT_SELECT_SETUP, cs);
      assert(data_size == sizeof(e->setup));
      memcpy(&e->setup, data, data_size);
   }
   rt_append_launch(cs);
   hk_cdm_note_g17p_inline_strong_tail(cmd, cs);
   e->after = cs->current;
}

void __wrap_hk_cmd_dispatch_rays(struct hk_cmd_buffer *cmd,
                                 struct hk_api_shader *shader,
                                 uint64_t record_addr, uint64_t rt_stack_addr,
                                 uint64_t group_count_addr,
                                 struct agx_grid grid);

void
__wrap_hk_cmd_dispatch_rays(struct hk_cmd_buffer *cmd,
                            struct hk_api_shader *shader, uint64_t record_addr,
                            uint64_t rt_stack_addr, uint64_t group_count_addr,
                            struct agx_grid grid)
{
   assert(rt.active);
   const unsigned kernel = rt_kernel_index(shader);
   const struct hk_shader *s = &shader->variants[0];
   const bool rq = s->b.info.uses_ray_traversal;
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   assert(cs != NULL);
   struct hk_cs *const before = cs;
   cs = hk_cmd_buffer_agx3b_rq_profile_cs(cmd, &cmd->current_cs.cs, cs, rq,
                                          s->info.agx3b_gen1_rq_compact);
   assert(cs != NULL);
   if (rq) {
      cs->gen1_native_rq = true;
      cs->gen1_native_rq_compact = rt_kernel_compact(s);
   }

   if (cmd->m5_rt_capture) {
      /* Every kernel of a kick is templated for the stream of the kick. */
      assert(cs == before);
      assert(!agx_is_indirect(grid));
      if (rt.no_template & BITFIELD_BIT(kernel))
         return;
      uint32_t template[11] = {RT_LAUNCH_TAG, kernel};
      memcpy(cmd->m5_rt_capture, template, sizeof(template));
      cmd->m5_rt_captured = true;
      return;
   }

   assert(agx_is_indirect(grid) && grid.ptr == group_count_addr);
   struct rt_event *e = rt_event(RT_DISPATCH, cs);
   e->dispatch.kernel = kernel;
   e->dispatch.groups = group_count_addr;
   rt_append_launch(cs);
}

/* What both selections of libagx/draws.cl read. */
static uint32_t
rt_model_select(uint64_t record, uint64_t in_dims, uint64_t out_record_dims,
                uint32_t dims[3], VkDispatchIndirectCommand *groups)
{
   memcpy(dims, rt_cpu(in_dims), 3 * sizeof(uint32_t));
   if (out_record_dims)
      memcpy(rt_cpu(out_record_dims), dims, 3 * sizeof(uint32_t));

   uint32_t count[3];
   hk_rt_launch_group_count(dims[0], dims[1], dims[2], count);
   *groups = (VkDispatchIndirectCommand){count[0], count[1], count[2]};

   uint64_t raygen;
   memcpy(&raygen, rt_cpu(record), sizeof(raygen));
   return count[0] && count[1] && count[2] && raygen
             ? *(const uint32_t *)rt_cpu(raygen) : 0;
}

static void
rt_model_select_setup(const struct libagx_trace_rays_select_setup_args *a)
{
   uint32_t dims[3];
   VkDispatchIndirectCommand groups;
   const uint32_t selected =
      rt_model_select(a->record, a->in_dims, a->out_record_dims, dims, &groups);
   const uint32_t *handles = rt_cpu(a->handles);
   VkDispatchIndirectCommand *out = rt_cpu(a->out_groups);
   for (uint32_t k = 0; k < a->kernel_count; ++k)
      out[k] = handles[k] == selected ? groups : (VkDispatchIndirectCommand){0};
}

static void
rt_model_select_launch(const struct libagx_trace_rays_select_launch_args *a)
{
   uint32_t dims[3];
   VkDispatchIndirectCommand groups;
   const uint32_t selected =
      rt_model_select(a->record, a->in_dims, a->out_record_dims, dims, &groups);
   const uint32_t *handles = rt_cpu(a->handles);
   uint32_t chosen = a->kernel_count;
   for (uint32_t k = a->kernel_count; k-- > 0;) {
      if (handles[k] == selected)
         chosen = k;
   }

   const bool run =
      chosen < a->kernel_count && groups.x && groups.y && groups.z;
   if (a->out_selection) {
      struct libagx_trace_rays_selection *out = rt_cpu(a->out_selection);
      out->raygen_record =
         a->out_selection +
         offsetof(struct libagx_trace_rays_selection, raygen_handle);
      out->raygen_handle = run ? 0 : selected;
      memcpy(out->dims, dims, sizeof(dims));
   }
   *(VkDispatchIndirectCommand *)rt_cpu(a->out_groups) =
      run ? groups : (VkDispatchIndirectCommand){0};

   uint32_t *slot = rt_cpu(a->slot);
   if (!run) {
      slot[1] = RT_RETURN;
      return;
   }
   memcpy(slot + 1, (const uint32_t *)rt_cpu(a->templates) + 11 * chosen,
          11 * sizeof(uint32_t));
   slot[5] = groups.x << 5;
   slot[6] = groups.y;
   slot[7] = groups.z;
}

static void
rt_launch(unsigned kernel, struct hk_cs *cs, VkDispatchIndirectCommand groups)
{
   assert(kernel < rt.pipeline.kernel_count);
   rt.launches++;
   rt.launched_kernel = kernel;
   rt.launched_cs = cs;
   rt.launched_groups = groups;

   if (rt.next_handle) {
      const uint32_t dims[3] = {640, 480, 2};
      memcpy(rt.sbt.cpu, &rt.next_handle, sizeof(rt.next_handle));
      memcpy((uint8_t *)rt.indirect.cpu + HK_RT_CMD_WIDTH, dims, sizeof(dims));
   }
}

/* Execute the recorded streams in order. */
static void
rt_replay(void)
{
   list_for_each_entry(struct hk_cs, cs, &rt.f->cmd.control_streams, node) {
      unsigned launches = 0;
      for (unsigned i = 0; i < rt.event_count; ++i) {
         const struct rt_event *e = &rt.events[i];
         if (e->cs != cs)
            continue;

         launches++;
         if (e->kind == RT_SELECT_SETUP) {
            rt_model_select_setup(&e->setup);
         } else if (e->kind == RT_DISPATCH) {
            const VkDispatchIndirectCommand *groups =
               rt_cpu(e->dispatch.groups);
            if (groups->x && groups->y && groups->z)
               rt_launch(e->dispatch.kernel, cs, *groups);
         } else {
            rt_model_select_launch(&e->launch);

            /* The strong tail of the selection orders the link after it. */
            struct agx3_cdm_stream_link_info link;
            assert(agx3_cdm_stream_link_unpack(rt.f->dev.dev.chip, e->after,
                                               AGX3_CDM_STREAM_LINK_SIZE,
                                               &link));
            assert(link.with_return && link.target == e->launch.slot);
            const uint32_t *slot = rt_cpu(link.target);
            assert(slot[0] == 0x60000000u && slot[12] == RT_RETURN);
            if (slot[1] != RT_RETURN) {
               assert(slot[1] == RT_LAUNCH_TAG);
               rt_launch(slot[2], cs,
                         (VkDispatchIndirectCommand){slot[5] >> 5, slot[6],
                                                     slot[7]});
            }
         }
      }

      /* G15 and G16G never complete a stream without a launch, whichever
       * kernel the selection finds. */
      assert(launches > 0);
   }
}

static struct hk_api_shader *
rt_alloc_kernel(enum hk_rt_rq_profile profile)
{
   struct hk_api_shader *api = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_shader *s = &api->variants[0];
   s->info.stage = MESA_SHADER_COMPUTE;
   s->b.info.uses_ray_traversal = profile != HK_RT_RQ_PROFILE_NONE;
   s->info.agx3b_gen1_rq_compact = profile == HK_RT_RQ_PROFILE_COMPACT;
   return api;
}

static void
rt_free_kernels(void)
{
   for (unsigned k = 0; k < rt.pipeline.kernel_count; ++k)
      free(rt.kernels[k].shader);
}

#define RT_HANDLE(k) (101u + 7u * (k))

/* Build a pipeline with one kernel per letter: c(ompact), k (candidate) or
 * n(o ray query). */
static void
rt_build_pipeline(const char *profiles)
{
   memset(&rt, 0, sizeof(rt));
   rt.pipeline.kernel_count = strlen(profiles);
   rt.pipeline.kernels = rt.kernels;
   assert(rt.pipeline.kernel_count <= RT_MAX_KERNELS);
   for (unsigned k = 0; k < rt.pipeline.kernel_count; ++k) {
      rt.kernels[k].raygen_handle_index = RT_HANDLE(k);
      rt.kernels[k].shader =
         rt_alloc_kernel(profiles[k] == 'c'   ? HK_RT_RQ_PROFILE_COMPACT
                         : profiles[k] == 'k' ? HK_RT_RQ_PROFILE_CANDIDATE
                                              : HK_RT_RQ_PROFILE_NONE);
   }
}

struct rt_chip {
   enum agx_chip chip;
   unsigned generation;
   uint64_t features;
   bool single_kick;
};

static const struct rt_chip rt_chips[] = {
   {AGX_CHIP_G15G, 15, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true},
   {AGX_CHIP_G15S, 15, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true},
   {AGX_CHIP_G15C, 15, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true},
   {AGX_CHIP_G16G, 16, 0, true},
   {AGX_CHIP_G17P, 17, 0, true},
   /* Without the spill launch the trace is a set of indirect dispatches. */
   {AGX_CHIP_G15G, 15, 0, false},
   {AGX_CHIP_G15S, 15, 0, false},
   {AGX_CHIP_G15C, 15, 0, false},
};

enum rt_form {
   RT_DIRECT,
   RT_INDIRECT,
   RT_INDIRECT2,
   RT_FORM_COUNT,
};

/* Begin a command buffer. `open` is the profile of the compute stream that is
 * already open, or none. */
static void
rt_begin(struct fixture *f, const struct rt_chip *chip,
         enum hk_rt_rq_profile open)
{
   fixture_init(f);
   f->dev.dev.chip = f->pdev.dev.chip = chip->chip;
   f->dev.dev.params.gpu_generation = chip->generation;
   f->pdev.dev.params.gpu_generation = chip->generation;
   f->dev.dev.params.features = f->pdev.dev.params.features = chip->features;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.rt.pipeline = &rt.pipeline;

   rt.active = true;
   rt.f = f;
   rt.event_count = 0;
   rt.launches = 0;
   rt.sbt = hk_pool_alloc(&f->cmd, 32, 64);
   rt.indirect = hk_pool_alloc(&f->cmd, sizeof(VkTraceRaysIndirectCommand2KHR), 8);

   if (open != HK_RT_RQ_PROFILE_NONE) {
      struct hk_cs *cs = hk_cmd_buffer_get_cs(&f->cmd, true);
      assert(cs != NULL);
      cs->gen1_native_rq = true;
      cs->gen1_native_rq_compact = open == HK_RT_RQ_PROFILE_COMPACT;
      struct rt_event *e = rt_event(RT_DISPATCH, cs);
      static const VkDispatchIndirectCommand empty = {0};
      e->dispatch.groups = hk_pool_upload(&f->cmd, &empty, sizeof(empty), 8);
      rt_append_launch(cs);
   }
}

static void
rt_trace(enum rt_form form, uint32_t handle)
{
   const uint32_t dims[3] = {65, 33, 3};
   VkCommandBuffer cmd = hk_cmd_buffer_to_handle(&rt.f->cmd);
   const VkStridedDeviceAddressRegionKHR raygen = {rt.sbt.gpu, 32, 32};
   const VkStridedDeviceAddressRegionKHR none = {0};

   memcpy(rt.sbt.cpu, &handle, sizeof(handle));
   VkTraceRaysIndirectCommand2KHR *record = rt.indirect.cpu;
   *record = (VkTraceRaysIndirectCommand2KHR){
      .raygenShaderRecordAddress = rt.sbt.gpu,
      .raygenShaderRecordSize = 32,
      .width = dims[0],
      .height = dims[1],
      .depth = dims[2],
   };

   if (form == RT_DIRECT)
      hk_CmdTraceRaysKHR(cmd, &raygen, &none, &none, &none, dims[0], dims[1],
                         dims[2]);
   else if (form == RT_INDIRECT)
      hk_CmdTraceRaysIndirectKHR(cmd, &raygen, &none, &none, &none,
                                 rt.indirect.gpu + HK_RT_CMD_WIDTH);
   else
      hk_CmdTraceRaysIndirect2KHR(cmd, rt.indirect.gpu);
   assert(!vk_command_buffer_has_error(&rt.f->cmd.vk));
   assert(rt.f->cmd.m5_rt_capture == NULL);
}

static void
rt_end(struct fixture *f)
{
   rt.active = false;
   fixture_fini(f);
}

static unsigned
rt_count_events(enum rt_event_kind kind)
{
   unsigned n = 0;
   for (unsigned i = 0; i < rt.event_count; ++i)
      n += rt.events[i].kind == kind;
   return n;
}

/* The kernel of `handle`, and no other, ran once with the launch size. */
static void
rt_check_launched(uint32_t handle)
{
   unsigned expected = rt.pipeline.kernel_count;
   for (unsigned k = rt.pipeline.kernel_count; k-- > 0;) {
      if (rt.kernels[k].raygen_handle_index == handle)
         expected = k;
   }
   if (expected == rt.pipeline.kernel_count) {
      assert(rt.launches == 0);
      return;
   }

   uint32_t groups[3];
   hk_rt_launch_group_count(65, 33, 3, groups);
   assert(rt.launches == 1);
   assert(rt.launched_kernel == expected);
   assert(rt.launched_groups.x == groups[0] &&
          rt.launched_groups.y == groups[1] &&
          rt.launched_groups.z == groups[2]);

   /* Compact kernels never run in a 304 B/thread stream, nor the reverse. */
   const struct hk_shader *s = &rt.kernels[expected].shader->variants[0];
   if (s->b.info.uses_ray_traversal) {
      assert(rt.launched_cs->gen1_native_rq);
      assert(rt.launched_cs->gen1_native_rq_compact == rt_kernel_compact(s));
   }
}

/* Kernels that alternate between the profiles cost one stream change. The trace
 * launches exactly the kernel its raygen record names, also when that kernel
 * overwrites the launch size and the record, here with a handle of the other
 * group. */
static void
test_agx3b_rt_mixed_profile_trace(void)
{
   struct fixture *f = &g_fixture;
   static const char *const pipelines[] = {"ckckck", "kckc", "nkcnkc", "ck"};
   static const enum hk_rt_rq_profile opens[] = {
      HK_RT_RQ_PROFILE_NONE,
      HK_RT_RQ_PROFILE_COMPACT,
      HK_RT_RQ_PROFILE_CANDIDATE,
   };

   for (unsigned p = 0; p < ARRAY_SIZE(pipelines); ++p) {
      rt_build_pipeline(pipelines[p]);
      const unsigned count = rt.pipeline.kernel_count;

      for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
         for (unsigned o = 0; o < ARRAY_SIZE(opens); ++o) {
            for (unsigned form = 0; form < RT_FORM_COUNT; ++form) {
               /* The last handle is of no group in the pipeline. */
               for (unsigned k = 0; k <= count; ++k) {
                  /* Leave nothing, or a handle of either group. */
                  for (unsigned next = 0; next <= 2; ++next) {
                     rt.next_handle = next ? RT_HANDLE(count - next) : 0;
                     rt_begin(f, &rt_chips[c], opens[o]);
                     rt_trace(form, RT_HANDLE(k));

                     struct list_head *streams = &f->cmd.control_streams;
                     assert(list_length(streams) == 2);
                     struct hk_cs *a =
                        list_first_entry(streams, struct hk_cs, node);
                     struct hk_cs *b =
                        list_last_entry(streams, struct hk_cs, node);
                     assert(a->gen1_native_rq && b->gen1_native_rq);
                     assert(a->gen1_native_rq_compact ==
                            (opens[o] != HK_RT_RQ_PROFILE_CANDIDATE));
                     assert(b->gen1_native_rq_compact !=
                            a->gen1_native_rq_compact);
                     assert(b->sync.dep[hk_sync_sq(a)].cut == a);

                     if (rt_chips[c].single_kick) {
                        assert(rt_count_events(RT_SELECT_LAUNCH) == 2);
                        assert(rt_count_events(RT_SELECT_SETUP) == 0);
                        assert(a->calls_stream && b->calls_stream);
                     } else {
                        assert(rt_count_events(RT_SELECT_LAUNCH) == 0);
                        assert(rt_count_events(RT_SELECT_SETUP) == 1);
                     }

                     rt_replay();
                     rt_check_launched(RT_HANDLE(k));

                     hk_cmd_buffer_end_compute(&f->cmd);
                     hk_cmd_buffer_merge_control_streams(&f->cmd);
                     assert(list_length(streams) == 2);
                     rt_end(f);
                  }
               }
            }
         }
      }
      rt_free_kernels();
   }
}

/* The next trace starts with the profile the last one ended with. */
static void
test_agx3b_rt_mixed_profile_repeated(void)
{
   struct fixture *f = &g_fixture;
   rt_build_pipeline("ckck");
   for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
      rt_begin(f, &rt_chips[c], HK_RT_RQ_PROFILE_NONE);
      for (unsigned i = 0; i < 4; ++i) {
         rt_trace(RT_DIRECT, RT_HANDLE(i));
         assert(list_length(&f->cmd.control_streams) == i + 2);
      }

      bool compact = true;
      list_for_each_entry(struct hk_cs, cs, &f->cmd.control_streams, node) {
         assert(cs->gen1_native_rq && cs->gen1_native_rq_compact == compact);
         compact = !compact;
      }
      rt_end(f);
   }
   rt_free_kernels();
}

/* Kernels of one profile stay in one stream with one selection, whether or not
 * some of them have no ray query. */
static void
test_agx3b_rt_uniform_profile_trace(void)
{
   struct fixture *f = &g_fixture;
   static const struct {
      const char *profiles;
      enum hk_rt_rq_profile open;
      unsigned streams;
   } cases[] = {
      {"nkk", HK_RT_RQ_PROFILE_NONE, 1},
      {"nkk", HK_RT_RQ_PROFILE_CANDIDATE, 1},
      {"nkk", HK_RT_RQ_PROFILE_COMPACT, 2},
      {"cnc", HK_RT_RQ_PROFILE_NONE, 1},
      {"cnc", HK_RT_RQ_PROFILE_COMPACT, 1},
      {"cnc", HK_RT_RQ_PROFILE_CANDIDATE, 2},
      {"nn", HK_RT_RQ_PROFILE_NONE, 1},
      {"nn", HK_RT_RQ_PROFILE_COMPACT, 1},
      {"nn", HK_RT_RQ_PROFILE_CANDIDATE, 1},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      rt_build_pipeline(cases[i].profiles);
      for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
         for (unsigned k = 0; k <= rt.pipeline.kernel_count; ++k) {
            rt_begin(f, &rt_chips[c], cases[i].open);
            rt_trace(RT_INDIRECT, RT_HANDLE(k));
            assert(list_length(&f->cmd.control_streams) == cases[i].streams);
            assert(rt_count_events(RT_SELECT_LAUNCH) +
                      rt_count_events(RT_SELECT_SETUP) == 1);
            for (unsigned e = 0; e < rt.event_count; ++e) {
               if (rt.events[e].kind == RT_SELECT_LAUNCH)
                  assert(rt.events[e].launch.out_selection == 0);
            }
            rt_replay();
            rt_check_launched(RT_HANDLE(k));
            rt_end(f);
         }
      }
      rt_free_kernels();
   }
}

/* Without instance traversal every ray query has the candidate layout, so
 * nothing is mixed. */
static void
test_agx3b_rt_no_instances_trace(void)
{
   struct fixture *f = &g_fixture;
   rt_build_pipeline("ckck");
   for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
      rt_begin(f, &rt_chips[c], HK_RT_RQ_PROFILE_NONE);
      f->dev.gen1_rq_instances = false;
      rt_trace(RT_DIRECT, RT_HANDLE(1));
      assert(list_length(&f->cmd.control_streams) == 1);
      rt_replay();
      rt_check_launched(RT_HANDLE(1));
      rt_end(f);
   }
   rt_free_kernels();
}

/* A kernel that cannot be templated sends its own group to indirect dispatches
 * and, in the first group, the whole trace. */
static void
test_agx3b_rt_mixed_profile_untemplated(void)
{
   struct fixture *f = &g_fixture;
   rt_build_pipeline("ckck");
   for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
      if (!rt_chips[c].single_kick)
         continue;
      for (unsigned bad = 0; bad < 4; ++bad) {
         const bool first = bad % 2 == 0;
         for (unsigned k = 0; k <= 4; ++k) {
            for (unsigned next = 0; next <= 2; ++next) {
               rt.no_template = BITFIELD_BIT(bad);
               rt.next_handle = next ? RT_HANDLE(next - 1) : 0;
               rt_begin(f, &rt_chips[c], HK_RT_RQ_PROFILE_NONE);
               rt_trace(RT_INDIRECT2, RT_HANDLE(k));
               assert(list_length(&f->cmd.control_streams) == 2);
               assert(rt_count_events(RT_SELECT_LAUNCH) == (first ? 0 : 1));
               assert(rt_count_events(RT_SELECT_SETUP) == 1);
               assert(rt_count_events(RT_DISPATCH) == (first ? 4 : 2));
               rt_replay();
               rt_check_launched(RT_HANDLE(k));
               rt_end(f);
            }
         }
      }
   }
   rt_free_kernels();
}

/* Importing a library twice repeats a handle. One trace launches one kernel
 * even if the two kernels are in different groups. */
static void
test_agx3b_rt_mixed_profile_repeated_handle(void)
{
   struct fixture *f = &g_fixture;
   rt_build_pipeline("ck");
   rt.kernels[1].raygen_handle_index = rt.kernels[0].raygen_handle_index;
   for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
      if (!rt_chips[c].single_kick)
         continue;
      rt_begin(f, &rt_chips[c], HK_RT_RQ_PROFILE_NONE);
      rt_trace(RT_DIRECT, RT_HANDLE(0));
      rt_replay();
      rt_check_launched(RT_HANDLE(0));
      rt_end(f);
   }
   rt_free_kernels();
}

/* Only image writes of the group that ran in the open stream keep its later
 * barriers strong. */
static void
test_agx3b_rt_mixed_profile_image_writes(void)
{
   struct fixture *f = &g_fixture;
   for (unsigned writer = 0; writer < 2; ++writer) {
      rt_build_pipeline("ck");
      rt.kernels[writer].shader->variants[0].info.writes_images = true;
      for (unsigned c = 0; c < ARRAY_SIZE(rt_chips); ++c) {
         if (!rt_chips[c].single_kick)
            continue;
         rt_begin(f, &rt_chips[c], HK_RT_RQ_PROFILE_NONE);
         rt_trace(RT_DIRECT, RT_HANDLE(0));
         assert(f->cmd.state.cs.cdm_stream_has_images == (writer == 1));
         rt_end(f);
      }
      rt_free_kernels();
   }
}

static void
test_agx3b_rt_order_kernels(void)
{
   uint32_t order[RT_MAX_KERNELS];

   rt_build_pipeline("nkcnkc");
   assert(hk_rt_pipeline_order_kernels(&rt.pipeline, true,
                                       HK_RT_RQ_PROFILE_COMPACT, order) == 4);
   assert(!memcmp(order, (const uint32_t[]){0, 2, 3, 5, 1, 4},
                  6 * sizeof(uint32_t)));
   assert(hk_rt_pipeline_order_kernels(&rt.pipeline, true,
                                       HK_RT_RQ_PROFILE_CANDIDATE, order) == 4);
   assert(!memcmp(order, (const uint32_t[]){0, 1, 3, 4, 2, 5},
                  6 * sizeof(uint32_t)));
   assert(hk_rt_pipeline_order_kernels(&rt.pipeline, true,
                                       HK_RT_RQ_PROFILE_MIXED, order) == 6);
   assert(!memcmp(order, (const uint32_t[]){0, 1, 2, 3, 4, 5},
                  6 * sizeof(uint32_t)));
   /* Without instance traversal every ray query is a candidate one. */
   assert(hk_rt_pipeline_order_kernels(&rt.pipeline, false,
                                       HK_RT_RQ_PROFILE_CANDIDATE, order) == 6);
   rt_free_kernels();
}

int
main(void)
{
   test_agx3b_rq_stream_split_and_sync_cut();
   test_agx3b_rq_merge_control_streams_matrix();
   test_agx3b_rq_indirect_contract();
   test_agx3b_rq_deserialize_requires_compact_state();
   test_agx3b_rq_compact_layout_all_agx3b_chips();
   test_agx3b_rt_pipeline_rq_profile();
   test_agx3b_rt_order_kernels();
   test_agx3b_rt_mixed_profile_trace();
   test_agx3b_rt_mixed_profile_repeated();
   test_agx3b_rt_uniform_profile_trace();
   test_agx3b_rt_no_instances_trace();
   test_agx3b_rt_mixed_profile_untemplated();
   test_agx3b_rt_mixed_profile_repeated_handle();
   test_agx3b_rt_mixed_profile_image_writes();
   printf("PASS: test-hk-agx3b-rq-stream-split\n");
   return 0;
}
