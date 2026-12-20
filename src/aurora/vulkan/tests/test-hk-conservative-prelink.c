/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include "hk_prelink.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static void
test_prelink_options(void)
{
   unsetenv("BRL_PRELINK");
   CHECK(hk_prelink_flags() == 0);
   setenv("BRL_PRELINK", "fragment,unusedr8", 1);
   CHECK(hk_prelink_flags() == (HK_PERF_PRELINKFS | HK_PERF_PRELINKR8));
   setenv("BRL_PRELINK", "conservative_extra", 1);
   CHECK(hk_prelink_flags() == 0);
   setenv("BRL_PRELINK", "conservative", 1);
   CHECK(hk_prelink_flags() == HK_PERF_PRELINKGS);
   setenv("BRL_PRELINK", "fragment,conservative", 1);
   CHECK(hk_prelink_flags() == (HK_PERF_PRELINKFS | HK_PERF_PRELINKGS));
   setenv("BRL_PRELINK", "sparse", 1);
   CHECK(hk_prelink_flags() == HK_PERF_PRELINKSPARSE);
   CHECK(!(HK_PERF_PRELINKSPARSE &
           (HK_PERF_PRELINKFS | HK_PERF_PRELINKR8 | HK_PERF_PRELINKGS)));
   setenv("BRL_PRELINK", "conservative,sparse", 1);
   CHECK(hk_prelink_flags() == (HK_PERF_PRELINKGS | HK_PERF_PRELINKSPARSE));
   setenv("BRL_PRELINK", "fragment,sparse", 1);
   CHECK(hk_prelink_flags() == (HK_PERF_PRELINKFS | HK_PERF_PRELINKSPARSE));
   setenv("BRL_PRELINK", "sparse_extra,invalid", 1);
   CHECK(hk_prelink_flags() == 0);
   setenv("BRL_PRELINK", "0", 1);
   CHECK(hk_prelink_flags() == 0);
   unsetenv("BRL_PRELINK");
}

static struct hk_api_shader *
make_shader(mesa_shader_stage stage)
{
   struct hk_api_shader *api = calloc(1, hk_api_shader_size(stage, 0));
   CHECK(api);
   api->vk.stage = stage;
   return api;
}

static void
test_prelink_source(void)
{
   struct hk_api_shader *vs = make_shader(MESA_SHADER_VERTEX);
   struct hk_api_shader *mesh = make_shader(MESA_SHADER_MESH);
   struct hk_api_shader *task = make_shader(MESA_SHADER_TASK);
   VkPipelineShaderStageCreateInfo stages[] = {
      {.stage = VK_SHADER_STAGE_VERTEX_BIT},
      {.stage = VK_SHADER_STAGE_FRAGMENT_BIT},
      {.stage = VK_SHADER_STAGE_TASK_BIT_EXT},
   };
   VkPipelineRasterizationConservativeStateCreateInfoEXT cons = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .pNext = &cons,
      .polygonMode = VK_POLYGON_MODE_FILL,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkGraphicsPipelineCreateInfo info = {
      .pStages = stages,
      .stageCount = 2,
      .pRasterizationState = &rs,
      .pInputAssemblyState = &ia,
   };
#define SOURCE(v, m, t) hk_conservative_prelink_source(&info, v, m, t)
#define VS_SOURCE()     SOURCE(vs, NULL, NULL)
   struct hk_shader *sw = &vs->variants[HK_VS_VARIANT_SW];
   CHECK(!VS_SOURCE());
   sw->compiled = true;
   CHECK(VS_SOURCE() == sw);
   CHECK(!SOURCE(NULL, NULL, NULL));
   CHECK(!SOURCE(vs, mesh, NULL));
   CHECK(!SOURCE(vs, NULL, task));
   sw->info.xfb_info.output_count = 1;
   CHECK(!VS_SOURCE());
   sw->info.xfb_info.output_count = 0;
   ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   CHECK(!VS_SOURCE());
   ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   CHECK(VS_SOURCE() == sw);
   ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
   CHECK(VS_SOURCE() == sw);
   info.pInputAssemblyState = NULL;
   CHECK(!VS_SOURCE());
   info.pInputAssemblyState = &ia;
   info.stageCount = 1;
   CHECK(!VS_SOURCE());
   info.stageCount = 3;
   const VkShaderStageFlagBits extra[] = {
      VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(extra); ++i) {
      stages[2].stage = extra[i];
      CHECK(!VS_SOURCE());
   }
   info.stageCount = 2;
   info.pRasterizationState = NULL;
   CHECK(!VS_SOURCE());
   info.pRasterizationState = &rs;
   rs.pNext = NULL;
   CHECK(!VS_SOURCE());
   rs.pNext = &cons;
   rs.rasterizerDiscardEnable = true;
   CHECK(!VS_SOURCE());
   rs.rasterizerDiscardEnable = false;
   rs.polygonMode = VK_POLYGON_MODE_LINE;
   CHECK(!VS_SOURCE());
   rs.polygonMode = VK_POLYGON_MODE_FILL;
   cons.conservativeRasterizationMode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   CHECK(!VS_SOURCE());
   cons.conservativeRasterizationMode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;

   const VkDynamicState dynamic[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
      VK_DYNAMIC_STATE_RASTERIZATION_STREAM_EXT,
      VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT,
      VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
      VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
   };
   VkPipelineDynamicStateCreateInfo dyn = {.dynamicStateCount = 1};
   info.pDynamicState = &dyn;
   CHECK(!VS_SOURCE());
   for (unsigned i = 0; i < ARRAY_SIZE(dynamic); ++i) {
      dyn.pDynamicStates = &dynamic[i];
      CHECK(VS_SOURCE() == (i == 0 ? sw : NULL));
   }
   info.pDynamicState = NULL;

   VkPipelineRasterizationStateStreamCreateInfoEXT stream = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT,
      .rasterizationStream = 1,
   };
   cons.pNext = &stream;
   CHECK(!VS_SOURCE());
   cons.pNext = NULL;

   info.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
   CHECK(!VS_SOURCE());
   info.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   CHECK(!VS_SOURCE());
   info.flags = 0;
   VkPipelineCreateFlags2CreateInfoKHR flags = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
      .flags = VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR,
   };
   info.pNext = &flags;
   CHECK(!VS_SOURCE());
   flags.flags = VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR;
   CHECK(!VS_SOURCE());
   VkPipelineLibraryCreateInfoKHR lib = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
   };
   info.pNext = &lib;
   CHECK(!VS_SOURCE());
   VkGraphicsPipelineLibraryCreateInfoEXT gpl = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
   };
   info.pNext = &gpl;
   CHECK(!VS_SOURCE());
   info.pNext = NULL;

   stages[0].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
   info.pInputAssemblyState = NULL;
   CHECK(!SOURCE(NULL, mesh, NULL));
   sw = hk_sw_mesh_variant(mesh);
   sw->compiled = true;
   sw->info.mesh.prim = MESA_PRIM_LINES;
   CHECK(!SOURCE(NULL, mesh, NULL));
   sw->info.mesh.prim = MESA_PRIM_TRIANGLES;
   CHECK(SOURCE(NULL, mesh, NULL) == sw);
   stages[2].stage = VK_SHADER_STAGE_TASK_BIT_EXT;
   info.stageCount = 3;
   CHECK(!SOURCE(NULL, mesh, NULL));
   CHECK(!SOURCE(NULL, mesh, task));
   task->variants[HK_TASK_VARIANT_SW].compiled = true;
   CHECK(!SOURCE(NULL, mesh, task));
   hk_sw_task_variant(task)->b.info.stage = MESA_SHADER_COMPUTE;
   CHECK(SOURCE(NULL, mesh, task) == sw);
#undef VS_SOURCE
#undef SOURCE
   free(task);
   free(mesh);
   free(vs);
}

static void
test_conservative_key(void)
{
   struct poly_passthrough_gs_key gs = {
      .prim = MESA_PRIM_TRIANGLES,
      .outputs = VARYING_BIT_POS,
   };
   struct hk_conservative_gs_profile profile = {.binary_version = 1};
   uint8_t packed[1 + sizeof(gs)];
   size_t n = hk_meta_gs_pack_key(packed, HK_META_GS_CONSERVATIVE, &gs);
   CHECK(n <= sizeof(packed));
   blake3_hash base, next;
   hk_conservative_gs_hash(&profile, packed, n, base);
#define CHANGE(field)                                                          \
   do {                                                                        \
      struct hk_conservative_gs_profile p = profile;                           \
      p.field = !p.field;                                                      \
      hk_conservative_gs_hash(&p, packed, n, next);                            \
      CHECK(memcmp(base, next, sizeof(base)));                                 \
   } while (0)
   CHANGE(binary_version);
   CHANGE(clip_m1_1);
   CHANGE(per_vertex);
   CHANGE(native_rq);
   CHANGE(sparse_bda_guarded);
#undef CHANGE

   /* Every packed byte, including the generator, participates. */
   for (size_t i = 0; i < n; ++i) {
      packed[i] ^= 1;
      hk_conservative_gs_hash(&profile, packed, n, next);
      CHECK(memcmp(base, next, sizeof(base)));
      packed[i] ^= 1;
   }

#define CHANGE_GS(field)                                                       \
   do {                                                                        \
      struct poly_passthrough_gs_key changed = gs;                             \
      changed.field = !changed.field;                                          \
      CHECK(hk_meta_gs_pack_key(packed, HK_META_GS_CONSERVATIVE, &changed) ==  \
            n);                                                                \
      hk_conservative_gs_hash(&profile, packed, n, next);                      \
      CHECK(memcmp(base, next, sizeof(base)));                                 \
   } while (0)
   CHANGE_GS(outputs);
   CHANGE_GS(output_components[VARYING_SLOT_POS]);
   CHANGE_GS(output_types[VARYING_SLOT_POS]);
   CHANGE_GS(clip_distance_array_size);
   CHANGE_GS(cull_distance_array_size);
   CHANGE_GS(vertex_indices);
   CHANGE_GS(barycentrics);
#undef CHANGE_GS
}

int
main(void)
{
   test_prelink_options();
   test_prelink_source();
   test_conservative_key();
   return 0;
}
