/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Draws with sample shading and many colour targets. AGX3 repeats the body of
 * such a fragment shader for each sample. If the colours of all samples do not
 * fit in the registers between the shader and its colour epilog, the driver has
 * to compile the two as one program (hk_shader_info::fs::inline_sample_shading),
 * and there is no other program to fall back to. A shape that the inline path
 * does not take makes vkEndCommandBuffer() fail.
 *
 * Creates a pipeline and records a draw for each case. Submits nothing: this
 * checks that the driver accepts the draws, not what they render.
 *
 * Usage: vulkan-sample-shading-targets SAMPLES [CASE]
 * With CASE, only runs the cases whose names contain it.
 * Exit status 0 = pass.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "vulkan_sample_shading_targets_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#define SIZE          64
#define MAX_TARGETS   8

enum {
   BLEND = 1 << 0,
   /* Target 3, which alone reads a varying, is not written. */
   MASKED = 1 << 1,
   /* The same, with no attachment. */
   UNBOUND = 1 << 2,
   PARTIAL_MASK = 1 << 3,
   KILL = 1 << 4,
   DEPTH = 1 << 5,
   SAMPLED = 1 << 6,
   /* Only target 3 reads the blend constants. */
   CONSTANTS = 1 << 7,
   /* The pipeline does not know the sample count. */
   DYNAMIC_COUNT = 1 << 8,
   LOGIC_OP = 1 << 9,
   /* These need a prolog ahead of the program. */
   SAMPLE_MASK = 1 << 10,
   CULL = 1 << 11,
   STATISTICS = 1 << 12,
   /* All write masks are empty, or there are no attachments. */
   NO_WRITES = 1 << 13,
   NO_TARGETS = 1 << 14,
   /* Each colour follows from the last, so all of them are live at the end. */
   CHAIN = 1 << 15,
   /* The last target gets one, two or three components, so the colours fill
    * the registers to every extent. */
   LAST_X = 1 << 16,
   LAST_XY = 1 << 17,
   LAST_XYZ = 1 << 18,
};

static const struct {
   const char *name;
   uint32_t flags;
} variants[] = {
   {"plain", 0},
   {"blend", BLEND},
   {"masked target", MASKED},
   {"masked target with blend constants", MASKED | CONSTANTS},
   {"dynamic sample count", DYNAMIC_COUNT},
   {"blend constants", BLEND | CONSTANTS},
   {"logic op", LOGIC_OP},
   {"sample mask", SAMPLE_MASK},
   {"sample mask, discard", SAMPLE_MASK | KILL},
   {"cull distance", CULL},
   {"cull distance, masked target", CULL | MASKED},
   {"statistics", STATISTICS},
   {"live colours", CHAIN},
   {"live colours, blend, discard", CHAIN | BLEND | KILL},
   {"no writes, discard", NO_WRITES | KILL},
   {"no targets, discard", NO_TARGETS | KILL},
   {"no targets, depth", NO_TARGETS | DEPTH},
   {"unbound target", UNBOUND},
   {"partial write mask", PARTIAL_MASK},
   {"discard", KILL},
   {"depth", DEPTH},
   {"discard, depth", KILL | DEPTH},
   {"texture", SAMPLED},
   {"texture, masked target", SAMPLED | MASKED},
   {"blend, discard, masked target", BLEND | KILL | MASKED},
   {"last one x", LAST_X},
   {"last one xy", LAST_XY},
   {"last one xyz", LAST_XYZ},
   {"last one x, blend, sample mask", LAST_X | BLEND | SAMPLE_MASK},
   {"last one x, blend, depth", LAST_X | BLEND | DEPTH},
   {"last one xy, blend, sample mask", LAST_XY | BLEND | SAMPLE_MASK},
   {"last one xyz, blend, sample mask", LAST_XYZ | BLEND | SAMPLE_MASK},
};

static const struct {
   const char *name;
   VkFormat format;
} formats[] = {
   {"RGBA32F", VK_FORMAT_R32G32B32A32_SFLOAT},
   {"RGBA16F", VK_FORMAT_R16G16B16A16_SFLOAT},
   {"RGBA8", VK_FORMAT_R8G8B8A8_UNORM},
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkShaderModule vs, vs_cull, fs, fs_depth;
static VkImageView depth_view;
static VkQueryPool queries;
static VkSampleCountFlagBits samples;
static PFN_vkCmdSetRasterizationSamplesEXT set_samples;

static uint32_t
memory_type(uint32_t bits)
{
   VkPhysicalDeviceMemoryProperties m;
   vkGetPhysicalDeviceMemoryProperties(pdev, &m);
   for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
      if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags &
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
         return i;
   }
   fprintf(stderr, "no memory type\n");
   exit(2);
}

static VkCommandBuffer
begin(void)
{
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cb));
   CHECK(vkBeginCommandBuffer(
      cb, &(VkCommandBufferBeginInfo){
             .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
          }));
   return cb;
}

/* An image, and a view of each of its layers. */
static void
create_image(VkFormat format, VkSampleCountFlagBits count, uint32_t layers,
             VkImageUsageFlags usage, VkImageAspectFlags aspect,
             VkImageView *views)
{
   VkImage image;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = format,
                          .extent = {SIZE, SIZE, 1},
                          .mipLevels = 1,
                          .arrayLayers = layers,
                          .samples = count,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = usage,
                       },
                       NULL, &image));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, image, &mr);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = mr.size,
                             .memoryTypeIndex = memory_type(mr.memoryTypeBits),
                          },
                          NULL, &mem));
   CHECK(vkBindImageMemory(dev, image, mem, 0));
   for (uint32_t i = 0; i < layers; i++) {
      CHECK(vkCreateImageView(
         dev,
         &(VkImageViewCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = {aspect, 0, 1, i, 1},
         },
         NULL, &views[i]));
   }
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule module;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &module));
   return module;
}

static void
create_device(void)
{
   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));
   uint32_t count = 1;
   vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if (!count) {
      fprintf(stderr, "no device\n");
      exit(2);
   }
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext =
            &(VkPhysicalDeviceVulkan13Features){
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
               .dynamicRendering = VK_TRUE,
               .pNext =
                  &(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT){
                     .sType =
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
                     .extendedDynamicState3RasterizationSamples = VK_TRUE,
                  },
            },
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .independentBlend = VK_TRUE,
               .sampleRateShading = VK_TRUE,
               .logicOp = VK_TRUE,
               .pipelineStatisticsQuery = VK_TRUE,
               .shaderCullDistance = VK_TRUE,
            },
         .enabledExtensionCount = 1,
         .ppEnabledExtensionNames =
            (const char *[]){VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME},
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = (float[]){1},
            },
      },
      NULL, &dev));
   set_samples = (PFN_vkCmdSetRasterizationSamplesEXT)vkGetDeviceProcAddr(
      dev, "vkCmdSetRasterizationSamplesEXT");
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      },
      NULL, &pool));
}

static void
create_objects(void)
{
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings =
            &(VkDescriptorSetLayoutBinding){
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            },
      },
      NULL, &set_layout));
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16},
      },
      NULL, &layout));

   VkDescriptorPool descriptors;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes =
            &(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    1},
      },
      NULL, &descriptors));
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = descriptors,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      },
      &set));
   VkSampler sampler;
   CHECK(vkCreateSampler(dev,
                         &(VkSamplerCreateInfo){
                            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                            .magFilter = VK_FILTER_LINEAR,
                            .minFilter = VK_FILTER_LINEAR,
                         },
                         NULL, &sampler));
   VkImageView view;
   create_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, 1,
                VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &view);
   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo =
            &(VkDescriptorImageInfo){sampler, view,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      },
      0, NULL);
   create_image(VK_FORMAT_D32_SFLOAT, samples, 1,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT, &depth_view);

   vs = create_module(sample_shading_targets_vert,
                      sizeof(sample_shading_targets_vert));
   vs_cull = create_module(sample_shading_targets_cull_vert,
                           sizeof(sample_shading_targets_cull_vert));
   fs = create_module(sample_shading_targets_frag,
                      sizeof(sample_shading_targets_frag));
   fs_depth = create_module(sample_shading_targets_depth_frag,
                            sizeof(sample_shading_targets_depth_frag));

   CHECK(vkCreateQueryPool(
      dev,
      &(VkQueryPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .queryCount = 1,
         .pipelineStatistics =
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
      },
      NULL, &queries));
}

static VkResult
create_pipeline(VkFormat format, uint32_t targets, uint32_t flags,
                VkPipeline *pipeline)
{
   VkFormat attachment_formats[MAX_TARGETS];
   VkPipelineColorBlendAttachmentState blend[MAX_TARGETS];
   for (uint32_t i = 0; i < targets; i++) {
      attachment_formats[i] =
         i == 3 && (flags & UNBOUND) ? VK_FORMAT_UNDEFINED : format;
      blend[i] = (VkPipelineColorBlendAttachmentState){
         .blendEnable = (flags & BLEND) != 0,
         .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
         .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
         .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
         .colorWriteMask = (i == 3 && (flags & MASKED)) || (flags & NO_WRITES)
                              ? 0
                           : flags & PARTIAL_MASK ? 0x5
                                                  : 0xf,
      };
      if (i == 3 && (flags & CONSTANTS)) {
         blend[i].blendEnable = VK_TRUE;
         blend[i].srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
      }
   }

   const bool dynamic = flags & DYNAMIC_COUNT;
   const uint32_t attachment_count = flags & NO_TARGETS ? 0 : targets;
   const struct {
      uint32_t targets;
      VkBool32 kill, sampled, chain;
      uint32_t last_comps;
   } constants = {targets,
                  (flags & KILL) != 0,
                  (flags & SAMPLED) != 0,
                  (flags & CHAIN) != 0,
                  flags & LAST_X     ? 1
                  : flags & LAST_XY  ? 2
                  : flags & LAST_XYZ ? 3
                                     : 4};
   const VkSpecializationInfo specialization = {
      .mapEntryCount = 5,
      .pMapEntries =
         (VkSpecializationMapEntry[]){
            {0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}},
      .dataSize = sizeof(constants),
      .pData = &constants,
   };
   return vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = attachment_count,
               .pColorAttachmentFormats = attachment_formats,
               .depthAttachmentFormat = flags & DEPTH ? VK_FORMAT_D32_SFLOAT
                                                      : VK_FORMAT_UNDEFINED,
            },
         .stageCount = 2,
         .pStages =
            (VkPipelineShaderStageCreateInfo[]){
               {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_VERTEX_BIT,
                  .module = flags & CULL ? vs_cull : vs,
                  .pName = "main",
               },
               {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                  .module = flags & DEPTH ? fs_depth : fs,
                  .pName = "main",
                  .pSpecializationInfo = &specialization,
               },
            },
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports = &(VkViewport){0, 0, SIZE, SIZE, 0, 1},
               .scissorCount = 1,
               .pScissors = &(VkRect2D){{0, 0}, {SIZE, SIZE}},
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .lineWidth = 1,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = dynamic ? VK_SAMPLE_COUNT_1_BIT
                                               : samples,
               .sampleShadingEnable = VK_TRUE,
               .minSampleShading = 1,
               .pSampleMask = flags & SAMPLE_MASK ? &(VkSampleMask){0x5} : NULL,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = (flags & DEPTH) != 0,
               .depthWriteEnable = (flags & DEPTH) != 0,
               .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .logicOpEnable = (flags & LOGIC_OP) != 0,
               .logicOp = VK_LOGIC_OP_XOR,
               .attachmentCount = attachment_count,
               .pAttachments = blend,
               .blendConstants = {0.25, 0.5, 0.75, 1},
            },
         .pDynamicState =
            &(VkPipelineDynamicStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = dynamic,
               .pDynamicStates =
                  (VkDynamicState[]){
                     VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT},
            },
         .layout = layout,
      },
      NULL, pipeline);
}

static VkResult
draw(VkPipeline pipeline, const VkImageView *views, uint32_t targets,
     uint32_t flags)
{
   VkRenderingAttachmentInfo attachments[MAX_TARGETS];
   for (uint32_t i = 0; i < targets; i++) {
      attachments[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = i == 3 && (flags & UNBOUND) ? VK_NULL_HANDLE : views[i],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }

   VkCommandBuffer cb = begin();
   if (flags & STATISTICS) {
      vkCmdResetQueryPool(cb, queries, 0, 1);
      vkCmdBeginQuery(cb, queries, 0, 0);
   }
   vkCmdBeginRendering(
      cb, &(VkRenderingInfo){
             .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
             .renderArea = {{0, 0}, {SIZE, SIZE}},
             .layerCount = 1,
             .colorAttachmentCount = flags & NO_TARGETS ? 0 : targets,
             .pColorAttachments = attachments,
             .pDepthAttachment =
                flags & DEPTH
                   ? &(VkRenderingAttachmentInfo){
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .imageView = depth_view,
                        .imageLayout =
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                        .clearValue.depthStencil.depth = 1,
                     }
                   : NULL,
          });
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (flags & DYNAMIC_COUNT)
      set_samples(cb, samples);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                           &set, 0, NULL);
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16,
                      (float[]){0.5, 0.25, 2, 1});
   vkCmdDraw(cb, 3, 1, 0, 0);
   vkCmdEndRendering(cb);
   if (flags & STATISTICS)
      vkCmdEndQuery(cb, queries, 0);
   const VkResult result = vkEndCommandBuffer(cb);
   vkFreeCommandBuffers(dev, pool, 1, &cb);
   return result;
}

int
main(int argc, char **argv)
{
   if (argc < 2) {
      fprintf(stderr, "usage: %s SAMPLES [CASE]\n", argv[0]);
      return 2;
   }
   samples = atoi(argv[1]);
   create_device();
   create_objects();

   unsigned failed = 0, passed = 0;
   for (unsigned f = 0; f < ARRAY_SIZE(formats); f++) {
      VkImageFormatProperties props;
      CHECK(vkGetPhysicalDeviceImageFormatProperties(
         pdev, formats[f].format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &props));
      if (!(props.sampleCounts & samples)) {
         fprintf(stderr, "no %s targets with %u samples\n", formats[f].name,
                 samples);
         return 2;
      }
      VkFormatProperties format_props;
      vkGetPhysicalDeviceFormatProperties(pdev, formats[f].format,
                                          &format_props);
      const bool blendable = format_props.optimalTilingFeatures &
                             VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;

      VkImageView views[MAX_TARGETS];
      create_image(formats[f].format, samples, MAX_TARGETS,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, views);

      for (uint32_t targets = 5; targets <= MAX_TARGETS; targets++) {
         for (unsigned v = 0; v < ARRAY_SIZE(variants); v++) {
            const uint32_t flags = variants[v].flags;
            if (((flags & (BLEND | CONSTANTS)) && !blendable) ||
                /* Smaller targets than RGBA32F need all variants only once. */
                ((flags & ~DYNAMIC_COUNT) && targets != MAX_TARGETS && f > 0))
               continue;

            char name[96];
            snprintf(name, sizeof(name), "%u %s targets, %s", targets,
                     formats[f].name, variants[v].name);
            if (argc > 2 && !strstr(name, argv[2]))
               continue;
            /* Names the case if the driver aborts. */
            fprintf(stderr, "%s\n", name);

            VkPipeline pipeline = VK_NULL_HANDLE;
            const char *call = "vkCreateGraphicsPipelines";
            VkResult result =
               create_pipeline(formats[f].format, targets, flags, &pipeline);
            if (result == VK_SUCCESS) {
               call = "vkEndCommandBuffer";
               result = draw(pipeline, views, targets, flags);
            }
            if (result == VK_SUCCESS) {
               passed++;
            } else {
               printf("FAIL: %u samples, %s: %s returned %d\n", samples, name,
                      call, result);
               failed++;
            }
            vkDestroyPipeline(dev, pipeline, NULL);
         }
      }
   }
   printf("%u samples: %u draws recorded, %u refused\n", samples, passed,
          failed);
   return failed ? 1 : 0;
}
