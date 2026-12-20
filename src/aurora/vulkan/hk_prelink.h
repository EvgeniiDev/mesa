/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/u_debug.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_pipeline.h"

/* Replay selects extra entries to populate, never different code for an
 * existing cache key. Keep these options separate from BRL_PERFTEST.
 */
static inline uint32_t
hk_prelink_flags(void)
{
   static const struct debug_named_value options[] = {
      {"fragment", HK_PERF_PRELINKFS,
       "Prelink static fragment state on pipeline cache hits during replay"},
      {"unusedr8", HK_PERF_PRELINKR8,
       "Also prelink masked unused color slots with R8 UNORM during replay"},
      {"conservative", HK_PERF_PRELINKGS,
       "Precompile the conservative geometry shader for overestimate pipelines"},
      {"sparse", HK_PERF_PRELINKSPARSE,
       "Compile M5 sparse-buffer guards before the first residency buffer"},
      DEBUG_NAMED_VALUE_END};
   return debug_get_flags_option("BRL_PRELINK", options, 0);
}

/* A shader compiled without sparse residency has no source for a guarded
 * twin. Keep it separate from both lazy variants, even before any buffer
 * exists. Preserve the existing deferred and guarded key values.
 */
enum hk_sparse_bda_mode {
   HK_SPARSE_BDA_DEFERRED = 0,
   HK_SPARSE_BDA_GUARDED = 1,
   HK_SPARSE_BDA_DISABLED = 2,
};

static inline enum hk_sparse_bda_mode
hk_sparse_bda_mode_for_features(const struct hk_physical_device *pdev,
                                const struct vk_features *features)
{
   if (!features || !features->sparseResidencyBuffer)
      return HK_SPARSE_BDA_DISABLED;

   /* Only a successful sparse buffer creation can latch residency. Prelink
    * selects the same code on this logical device without changing siblings.
    */
   if (p_atomic_read(&pdev->sparse_bda_residency) ||
       ((pdev->prelink & HK_PERF_PRELINKSPARSE) && features->sparseBinding &&
        agx_chip_g17_m5(pdev->dev.chip)))
      return HK_SPARSE_BDA_GUARDED;

   return HK_SPARSE_BDA_DEFERRED;
}

/* Only inspect state owned by a complete, monolithic pipeline. In particular
 * a library may leave ignored state pointers undefined. Mesh pipelines have
 * no input assembly state and get their topology from the shader.
 */
static inline const struct hk_shader *
hk_conservative_prelink_source(const VkGraphicsPipelineCreateInfo *info,
                               struct hk_api_shader *vs,
                               struct hk_api_shader *mesh,
                               struct hk_api_shader *task)
{
   const VkPipelineCreateFlags2KHR flags =
      vk_graphics_pipeline_create_flags(info);
   if ((flags &
        (VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR |
         VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)) ||
       vk_find_struct_const(info->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR) ||
       vk_find_struct_const(info->pNext,
                            GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT) ||
       (vs == NULL) == (mesh == NULL) || (task && !mesh) || !info->pStages ||
       info->stageCount != (task ? 3 : 2))
      return NULL;

   VkShaderStageFlags stages = 0;
   for (unsigned i = 0; i < info->stageCount; ++i)
      stages |= info->pStages[i].stage;
   const VkShaderStageFlags expected =
      VK_SHADER_STAGE_FRAGMENT_BIT |
      (mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT) |
      (task ? VK_SHADER_STAGE_TASK_BIT_EXT : 0);
   if (stages != expected)
      return NULL;

   const VkPipelineRasterizationStateCreateInfo *rs = info->pRasterizationState;
   if (!rs)
      return NULL;

   const VkPipelineRasterizationConservativeStateCreateInfoEXT *cons =
      vk_find_struct_const(
         rs->pNext, PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT);
   if (!cons)
      return NULL;

   const VkPipelineDynamicStateCreateInfo *dyn = info->pDynamicState;
   if (dyn && dyn->dynamicStateCount && !dyn->pDynamicStates)
      return NULL;
   for (unsigned i = 0; dyn && i < dyn->dynamicStateCount; ++i) {
      switch (dyn->pDynamicStates[i]) {
      case VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT:
      case VK_DYNAMIC_STATE_POLYGON_MODE_EXT:
      case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:
      case VK_DYNAMIC_STATE_RASTERIZATION_STREAM_EXT:
      case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
         return NULL;
      default:
         break;
      }
   }

   const VkPipelineRasterizationStateStreamCreateInfoEXT *stream =
      vk_find_struct_const(rs->pNext,
                           PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT);
   if ((stream && stream->rasterizationStream) || rs->rasterizerDiscardEnable ||
       rs->polygonMode != VK_POLYGON_MODE_FILL ||
       cons->conservativeRasterizationMode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT)
      return NULL;

   const struct hk_shader *sw;
   if (mesh) {
      if (task) {
         const struct hk_shader *kernel = hk_sw_task_variant(task);
         if (!kernel->compiled || kernel->b.info.stage != MESA_SHADER_COMPUTE)
            return NULL;
      }
      sw = hk_sw_mesh_variant(mesh);
      if (!sw->compiled || sw->info.mesh.prim != MESA_PRIM_TRIANGLES)
         return NULL;
   } else {
      const VkPipelineInputAssemblyStateCreateInfo *ia =
         info->pInputAssemblyState;
      if (!ia || (ia->topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
                  ia->topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP &&
                  ia->topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN))
         return NULL;
      /* Never force or inspect a lazy twin during pipeline creation. */
      sw = &vs->variants[HK_VS_VARIANT_SW];
   }

   return sw->compiled && !sw->info.xfb_info.output_count ? sw : NULL;
}
