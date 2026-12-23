/* Points that read gl_PointCoord together with other inputs, in Vulkan 1.3. Each case checks every pixel.
 * ./mkshaders.sh && cc vk.c -lvulkan   ./a.out [case]   exit 0 right, 1 wrong */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "shaders.h"
#define SIZE 64
#define VK(call) do { VkResult r_ = (call); if (r_) { fprintf(stderr, "%s: %d\n", #call, r_); exit(2); } } while (0)

static VkPhysicalDevice pdev;
static VkDevice dev;

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(pdev, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits >> i & 1) || (props.memoryTypes[i].propertyFlags & flags) != flags)
         continue;
      VkDeviceMemory m;
      VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, i}, NULL, &m));
      return m;
   }
   exit(2);
}

static VkShaderModule
module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, size, code}, NULL, &m));
   return m;
}

int
main(int argc, char **argv)
{
   VkInstance inst;
   const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   VK(vkCreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app}, NULL, &inst));
   uint32_t one = 1;
   vkEnumeratePhysicalDevices(inst, &one, &pdev);
   if (!pdev) { fprintf(stderr, "no Vulkan device\n"); return 2; }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("Vulkan: %s\n", props.deviceName);
   const float prio = 1;
   const VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .dynamicRendering = 1, .synchronization2 = 1};
   const VkPhysicalDeviceFeatures features = {.largePoints = 1};
   VK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pEnabledFeatures = &features}, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   VkImage image;
   VK(vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = {SIZE, SIZE, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   VK(vkBindImageMemory(dev, image, allocate(req, 0), 0));
   VkImageView view;
   VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format, .subresourceRange = {1, 0, 1, 0, 1}}, NULL, &view));
   VkBuffer buffer;
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = SIZE * SIZE * 4, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buffer));
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory mem = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vkBindBufferMemory(dev, buffer, mem, 0));
   uint8_t (*got)[SIZE][4];
   VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&got));
   VkPipelineLayout layout;
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}, NULL, &layout));
   VkCommandPool pool;
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

   int failed = 0, count = 0;
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      if (argc > 1 && !strcmp(argv[1], "list"))
         count += puts(cases[i].name) >= 0;
      if (argc > 1 && strcmp(argv[1], cases[i].name))
         continue;
      const VkPipelineShaderStageCreateInfo stages[] = {
         {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = module(cases[i].vs, cases[i].vsize), .pName = "main"},
         {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = module(cases[i].fs, cases[i].fsize), .pName = "main"},
      };
      const VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
      const VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
      const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
      const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
      const VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &viewport, .scissorCount = 1, .pScissors = &scissor};
      const VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1};
      const VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1};
      const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
      const VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend};
      const VkPipelineRenderingCreateInfo rendering = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &format};
      const VkGraphicsPipelineCreateInfo pi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering, .stageCount = 2, .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cbs, .layout = layout};
      VkPipeline pipeline;
      VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pi, NULL, &pipeline));

      VkCommandBuffer cb;
      VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, 0, 1}, &cb));
      VK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      VkImageMemoryBarrier2 b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, 0, VK_IMAGE_LAYOUT_GENERAL, 0, 0, image, {1, 0, 1, 0, 1}};
      const VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
      vkCmdPipelineBarrier2(cb, &dep);
      const VkRenderingAttachmentInfo att = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue.color.float32 = {0, 0, 0, 1}};
      vkCmdBeginRendering(cb, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = scissor, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &att});
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(cb, 3, 1, 0, 0);
      vkCmdEndRendering(cb);
      b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      vkCmdPipelineBarrier2(cb, &dep);
      vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &(VkBufferImageCopy){.imageSubresource = {1, 0, 0, 1}, .imageExtent = {SIZE, SIZE, 1}});
      const VkMemoryBarrier2 host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
      vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &host});
      const VkResult end = vkEndCommandBuffer(cb);
      VkResult sub = VK_NOT_READY;
      memset(got, 0, SIZE * SIZE * 4);
      if (!end) {
         sub = vkQueueSubmit(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, VK_NULL_HANDLE);
         vkQueueWaitIdle(queue);
      }
      int wrong = 0;
      for (int y = 0; y < SIZE; ++y) {
         for (int x = 0; x < SIZE; ++x) {
            int p = (x - 8) / 16, sx = (x - 8) % 16, sy = y - 32;
            double want[3] = {0};
            if (x >= 8 && p < 3 && sy >= 0 && sy < 16) {
               want[0] = (sx + 0.5) / 16;
               want[1] = (sy + 0.5) / 16;
               want[2] = 0.25 * (p + 1);
            }
            int bad = 0;
            for (int k = 0; k < 3; ++k)
               bad |= abs(got[y][x][k] - (int)((cases[i].need >> k & 1) * want[k] * 255 + 0.5)) > 2;
            wrong += bad;
         }
      }
      printf("%s %s: %d pixels wrong, vkEndCommandBuffer %d, vkQueueSubmit %d\n", wrong ? "FAIL" : "PASS", cases[i].name, wrong, end, sub);
      fflush(stdout);
      failed += wrong > 0;
      ++count;
   }
   return failed || !count;
}
