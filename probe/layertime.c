/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * How long does a Vulkan render pass with several layers take if nearly all of
 * its tiles are empty?
 *
 * Each pass loads and stores an RGBA8 colour, clears depth and doesn't store it,
 * and draws 1000 triangles into the first 64x64 pixels of some of its layers.
 * That is far too little geometry for the hardware to split the pass. All passes
 * have the same number of pixels.
 *
 * The passes are timed in turns, each in a submission of its own that is waited
 * for. The first rounds warm up. Then the picture is checked: every pixel
 * outside the corner and every layer without triangles keeps the loaded colour.
 *
 * Usage: layertime [ROUNDS (60)]
 * Exit code: 0 all pictures right, 1 a picture is wrong, 2 can't run
 *
 * Build: glslangValidator --target-env vulkan1.2 -V --vn vert_spv -o vert.h layertime.vert
 *        glslangValidator --target-env vulkan1.2 -V --vn frag_spv -o frag.h layertime.frag
 *        cc -O2 -Wall -o layertime layertime.c -lvulkan
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "frag.h"
#include "vert.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define DIE(...)                                                               \
   do {                                                                        \
      fprintf(stdout, "layertime: STOPPED: " __VA_ARGS__);                     \
      fputc('\n', stdout);                                                     \
      exit(2);                                                                 \
   } while (0)
#define OK(call)                                                               \
   do {                                                                        \
      const VkResult r_ = (call);                                              \
      if (r_ != VK_SUCCESS)                                                    \
         DIE("%s: %d", #call, r_);                                             \
   } while (0)

#define TRIANGLES 1000
#define WARM_UP   5
#define COLOR     VK_FORMAT_R8G8B8A8_UNORM
#define DEPTH     VK_FORMAT_D32_SFLOAT

static const struct shape {
   uint32_t layers, width, height, drawn; /* triangles go into the first ones */
} shapes[] = {
   {1, 4096, 2048, 1}, {4, 2048, 1024, 4}, {4, 2048, 1024, 3},
   {4, 2048, 1024, 1}, {64, 512, 256, 64}, {64, 512, 256, 1},
};
static const uint32_t samples[] = {1, 4};

struct pass {
   const struct shape *shape;
   uint32_t samples;
   VkImage color, depth;
   VkImageView views[2];
   VkFramebuffer fb;
   VkCommandBuffer cb;
   double *us;
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkFence fence;
static VkQueryPool times;
static VkPhysicalDeviceMemoryProperties memory;

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i)) ||
          (memory.memoryTypes[i].propertyFlags & flags) != flags)
         continue;
      VkDeviceMemory mem;
      OK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = req.size,
                             .memoryTypeIndex = i,
                          },
                          NULL, &mem));
      return mem;
   }
   DIE("no memory type for %#x", flags);
}

static VkImage
create_image(VkFormat format, const struct shape *s, uint32_t n,
             VkImageUsageFlags usage)
{
   VkImage image;
   OK(vkCreateImage(dev,
                    &(VkImageCreateInfo){
                       VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                       .imageType = VK_IMAGE_TYPE_2D,
                       .format = format,
                       .extent = {s->width, s->height, 1},
                       .mipLevels = 1,
                       .arrayLayers = s->layers,
                       .samples = n,
                       .usage = usage,
                    },
                    NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   OK(vkBindImageMemory(
      dev, image, allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0));
   return image;
}

static VkImageView
create_view(VkImage image, VkFormat format, VkImageAspectFlags aspect,
            uint32_t layers)
{
   VkImageView view;
   OK(vkCreateImageView(dev,
                        &(VkImageViewCreateInfo){
                           VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                           .image = image,
                           .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                           .format = format,
                           .subresourceRange = {aspect, 0, 1, 0, layers},
                        },
                        NULL, &view));
   return view;
}

static VkCommandBuffer
begin(void)
{
   VkCommandBuffer cb;
   OK(vkAllocateCommandBuffers(dev,
                               &(VkCommandBufferAllocateInfo){
                                  VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                  .commandPool = pool,
                                  .commandBufferCount = 1,
                               },
                               &cb));
   OK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
                                  VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                               }));
   return cb;
}

static void
submit(VkCommandBuffer cb)
{
   OK(vkQueueSubmit(queue, 1,
                    &(VkSubmitInfo){
                       VK_STRUCTURE_TYPE_SUBMIT_INFO,
                       .commandBufferCount = 1,
                       .pCommandBuffers = &cb,
                    },
                    fence));
   if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull) != VK_SUCCESS)
      DIE("the GPU did not finish");
   OK(vkResetFences(dev, 1, &fence));
}

static void
barrier(VkCommandBuffer cb, VkImage image, VkImageAspectFlags aspect,
        VkImageLayout from, VkImageLayout to)
{
   vkCmdPipelineBarrier(
      cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      0, 0, NULL, 0, NULL, 1,
      &(VkImageMemoryBarrier){
         VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
         .oldLayout = from,
         .newLayout = to,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = image,
         .subresourceRange = {aspect, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
      });
}

static VkRenderPass
create_render_pass(uint32_t n)
{
   const VkAttachmentDescription attachments[] = {
      {
         .format = COLOR,
         .samples = n,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      {
         .format = DEPTH,
         .samples = n,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
   };
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments =
         &(VkAttachmentReference){0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
      .pDepthStencilAttachment =
         &(VkAttachmentReference){
            1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   };
   VkRenderPass pass;
   OK(vkCreateRenderPass(dev,
                         &(VkRenderPassCreateInfo){
                            VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                            .attachmentCount = ARRAY_SIZE(attachments),
                            .pAttachments = attachments,
                            .subpassCount = 1,
                            .pSubpasses = &subpass,
                         },
                         NULL, &pass));
   return pass;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule module;
   OK(vkCreateShaderModule(dev,
                           &(VkShaderModuleCreateInfo){
                              VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                              .codeSize = size,
                              .pCode = code,
                           },
                           NULL, &module));
   return module;
}

static VkPipeline
create_pipeline(VkRenderPass pass, VkPipelineLayout layout, uint32_t n)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = create_module(vert_spv, sizeof(vert_spv)),
         .pName = "main",
      },
      {
         VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = create_module(frag_spv, sizeof(frag_spv)),
         .pName = "main",
      },
   };
   VkPipeline pipeline;
   OK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = ARRAY_SIZE(stages),
         .pStages = stages,
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .scissorCount = 1,
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .lineWidth = 1,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = n,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = VK_TRUE,
               .depthWriteEnable = VK_TRUE,
               .depthCompareOp = VK_COMPARE_OP_LESS,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments =
                  &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 0xf},
            },
         .pDynamicState =
            &(VkPipelineDynamicStateCreateInfo){
               VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = 2,
               .pDynamicStates =
                  (const VkDynamicState[]){VK_DYNAMIC_STATE_VIEWPORT,
                                           VK_DYNAMIC_STATE_SCISSOR},
            },
         .layout = layout,
         .renderPass = pass,
      },
      NULL, &pipeline));
   return pipeline;
}

static void
prepare(struct pass *p, VkRenderPass rp, VkPipelineLayout layout,
        VkPipeline pipeline)
{
   const struct shape *s = p->shape;
   p->color = create_image(COLOR, s, p->samples,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   p->depth = create_image(DEPTH, s, p->samples,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   p->views[0] =
      create_view(p->color, COLOR, VK_IMAGE_ASPECT_COLOR_BIT, s->layers);
   p->views[1] =
      create_view(p->depth, DEPTH, VK_IMAGE_ASPECT_DEPTH_BIT, s->layers);
   OK(vkCreateFramebuffer(dev,
                          &(VkFramebufferCreateInfo){
                             VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                             .renderPass = rp,
                             .attachmentCount = 2,
                             .pAttachments = p->views,
                             .width = s->width,
                             .height = s->height,
                             .layers = s->layers,
                          },
                          NULL, &p->fb));

   /* The old contents: blue, and a depth that would hide every triangle. */
   VkCommandBuffer cb = begin();
   barrier(cb, p->color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   barrier(cb, p->depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   vkCmdClearColorImage(cb, p->color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        &(VkClearColorValue){.float32 = {0, 0, 1, 1}}, 1,
                        &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                                   1, 0, s->layers});
   vkCmdClearDepthStencilImage(
      cb, p->depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      &(VkClearDepthStencilValue){.depth = 0}, 1,
      &(VkImageSubresourceRange){VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, s->layers});
   barrier(cb, p->color, VK_IMAGE_ASPECT_COLOR_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   barrier(cb, p->depth, VK_IMAGE_ASPECT_DEPTH_BIT,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
   OK(vkEndCommandBuffer(cb));
   submit(cb);

   p->cb = cb = begin();
   vkCmdResetQueryPool(cb, times, 0, 2);
   vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, times, 0);
   const VkRect2D area = {.extent = {s->width, s->height}};
   const VkClearValue clear[2] = {[1] = {.depthStencil = {.depth = 1}}};
   vkCmdBeginRenderPass(cb,
                        &(VkRenderPassBeginInfo){
                           VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                           .renderPass = rp,
                           .framebuffer = p->fb,
                           .renderArea = area,
                           .clearValueCount = 2,
                           .pClearValues = clear,
                        },
                        VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdSetViewport(cb, 0, 1,
                    &(VkViewport){0, 0, s->width, s->height, 0, 1});
   vkCmdSetScissor(cb, 0, 1, &area);
   const float size[2] = {s->width, s->height};
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(size),
                      size);
   vkCmdDraw(cb, 3 * TRIANGLES, s->drawn, 0, 0);
   vkCmdEndRenderPass(cb);
   vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, 1);
   OK(vkEndCommandBuffer(cb));
}

/* The number of wrong pixels */
static uint32_t
check(const struct pass *p, VkBuffer buffer, const uint32_t *pixels)
{
   const struct shape *s = p->shape;
   VkImage image = p->color;
   VkCommandBuffer cb = begin();
   barrier(cb, p->color, VK_IMAGE_ASPECT_COLOR_BIT,
           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
   const VkImageSubresourceLayers all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
                                         s->layers};
   const VkExtent3D extent = {s->width, s->height, 1};
   if (p->samples > 1) {
      image = create_image(COLOR, s, 1,
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      barrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      vkCmdResolveImage(cb, p->color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                        &(VkImageResolve){.srcSubresource = all,
                                          .dstSubresource = all,
                                          .extent = extent});
      barrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
   }
   vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          buffer, 1,
                          &(VkBufferImageCopy){.imageSubresource = all,
                                               .imageExtent = extent});
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                        &(VkMemoryBarrier){
                           VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                        },
                        0, NULL, 0, NULL);
   OK(vkEndCommandBuffer(cb));
   submit(cb);

   const uint32_t blue = 0xffff0000, green = 0xff00ff00;
   uint32_t wrong = 0;
   for (uint32_t l = 0; l < s->layers; ++l) {
      for (uint32_t y = 0; y < s->height; ++y) {
         for (uint32_t x = 0; x < s->width; ++x) {
            const uint32_t is = *pixels++;
            if (l >= s->drawn || x >= 64 || y >= 64)
               wrong += is != blue;
            else if (x + y < 60)
               wrong += is != green;
         }
      }
   }
   return wrong;
}

static int
by_size(const void *a, const void *b)
{
   const double x = *(const double *)a, y = *(const double *)b;
   return (x > y) - (x < y);
}

int
main(int argc, char **argv)
{
   const int rounds = argc > 1 ? atoi(argv[1]) : 60;
   if (rounds < 1 || rounds > 10000)
      DIE("usage: layertime [ROUNDS]");

   VkInstance instance;
   OK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_2,
            },
      },
      NULL, &instance));
   uint32_t count = 1;
   if (vkEnumeratePhysicalDevices(instance, &count, &pdev) < 0 || !count)
      DIE("no Vulkan device");

   VkPhysicalDeviceDriverProperties driver = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &driver,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("%s, %s, %s\n", props.properties.deviceName, driver.driverInfo,
          driver.driverName);
   VkPhysicalDeviceVulkan12Features f12 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
   };
   vkGetPhysicalDeviceFeatures2(
      pdev, &(VkPhysicalDeviceFeatures2){
               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12});
   if (!f12.shaderOutputLayer)
      DIE("no shaderOutputLayer");
   const double period = props.properties.limits.timestampPeriod;

   uint32_t families = 0, family = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &families, NULL);
   VkQueueFamilyProperties *qf = calloc(families, sizeof(*qf));
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &families, qf);
   while (family < families && !(qf[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      ++family;
   if (family == families || !qf[family].timestampValidBits)
      DIE("no graphics queue with timestamps");
   free(qf);

   OK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext =
            &(VkPhysicalDeviceVulkan12Features){
               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
               .shaderOutputLayer = VK_TRUE,
            },
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = family,
               .queueCount = 1,
               .pQueuePriorities = &(float){1},
            },
      },
      NULL, &dev));
   vkGetDeviceQueue(dev, family, 0, &queue);
   vkGetPhysicalDeviceMemoryProperties(pdev, &memory);
   OK(vkCreateCommandPool(dev,
                          &(VkCommandPoolCreateInfo){
                             VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                             .queueFamilyIndex = family,
                          },
                          NULL, &pool));
   OK(vkCreateFence(
      dev, &(VkFenceCreateInfo){VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL,
      &fence));
   OK(vkCreateQueryPool(dev,
                        &(VkQueryPoolCreateInfo){
                           VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                           .queryType = VK_QUERY_TYPE_TIMESTAMP,
                           .queryCount = 2,
                        },
                        NULL, &times));
   VkPipelineLayout layout;
   OK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   2 * sizeof(float)},
      },
      NULL, &layout));

   /* Large enough for every shape */
   const VkDeviceSize bytes = 4096ull * 2048 * 4;
   VkBuffer buffer;
   OK(vkCreateBuffer(dev,
                     &(VkBufferCreateInfo){
                        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                        .size = bytes,
                        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     },
                     NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory mem = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   OK(vkBindBufferMemory(dev, buffer, mem, 0));
   void *pixels;
   OK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &pixels));

   struct pass passes[ARRAY_SIZE(samples) * ARRAY_SIZE(shapes)];
   for (unsigned i = 0; i < ARRAY_SIZE(samples); ++i) {
      const VkRenderPass rp = create_render_pass(samples[i]);
      const VkPipeline pipeline = create_pipeline(rp, layout, samples[i]);
      for (unsigned j = 0; j < ARRAY_SIZE(shapes); ++j) {
         struct pass *p = &passes[i * ARRAY_SIZE(shapes) + j];
         *p = (struct pass){
            .shape = &shapes[j],
            .samples = samples[i],
            .us = calloc(rounds, sizeof(double)),
         };
         prepare(p, rp, layout, pipeline);
      }
   }

   for (int r = -WARM_UP; r < rounds; ++r) {
      for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i) {
         submit(passes[i].cb);
         uint64_t at[2];
         OK(vkGetQueryPoolResults(dev, times, 0, 2, sizeof(at), at, 8,
                                  VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WAIT_BIT));
         if (r >= 0)
            passes[i].us[r] = (at[1] - at[0]) * period / 1000;
      }
   }

   unsigned wrong = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i) {
      struct pass *p = &passes[i];
      const struct shape *s = p->shape;
      qsort(p->us, rounds, sizeof(double), by_size);
      const uint32_t bad = check(p, buffer, pixels);
      wrong += !!bad;
      printf("time %ux, %2u layers of %4ux%4u, triangles in %2u: median %8.1f us "
             "(%.1f to %.1f); picture %s",
             p->samples, s->layers, s->width, s->height, s->drawn,
             (p->us[(rounds - 1) / 2] + p->us[rounds / 2]) / 2, p->us[0],
             p->us[rounds - 1], bad ? "WRONG" : "right");
      printf(bad ? ", %u pixels\n" : "\n", bad);
   }
   printf("%s\n", wrong ? "WRONG PICTURES" : "ALL RIGHT");
   return !!wrong;
}
