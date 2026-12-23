/* The width of lines and of the edges of triangles in Vulkan (VK_POLYGON_MODE_LINE, lineWidth), for mesa#4142.
 * Draws three triangles as lines, and the same nine edges as lines (VK_PRIMITIVE_TOPOLOGY_LINE_LIST), with 1 and 4 samples. Both pictures must have
 * about the same number of pixels, and each pixel of one must have a pixel of the other there or next to it.
 *   ./wide-edges [case [directory]]     "list" prints the cases. Wrong pictures go into the directory.
 * Exit status: 0 right, 1 wrong, 2 error, 77 no wide lines or no edges
 *   glslangValidator -V --vn vs -o vs.h wide-edges.vert; glslangValidator -V --vn fs -o fs.h wide-edges.frag; cc wide-edges.c -lvulkan */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "fs.h"
#include "vs.h"
#define SIZE 256
#define VK(call) do { VkResult r_ = (call); if (r_) { fprintf(stderr, "%s: %d\n", #call, r_); exit(2); } } while (0)

/* The width of each of the three triangles. With more than one width, vkCmdSetLineWidth sets it between the draws. */
static const struct { const char *name; float width[3]; } cases[] = {
   {"1 pixel", {1, 1, 1}},
   {"2 pixels", {2, 2, 2}},
   {"3 pixels", {3, 3, 3}},
   {"5 pixels", {5, 5, 5}},
   {"8.5 pixels", {8.5, 8.5, 8.5}},
   {"3, 6 and 1 pixels", {3, 6, 1}},
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkShaderModule shaders[2];
static VkBuffer buffer;
static const uint8_t (*pixels)[SIZE][4];
static const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
typedef uint8_t picture[SIZE][SIZE];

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
   fprintf(stderr, "no memory type\n");
   exit(2);
}

static VkImage
create_image(unsigned samples, VkImageView *view)
{
   VkImage image;
   VK(vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = {SIZE, SIZE, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = samples, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (samples > 1 ? 0 : VK_IMAGE_USAGE_TRANSFER_SRC_BIT)}, NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   VK(vkBindImageMemory(dev, image, allocate(req, 0), 0));
   VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format, .subresourceRange = {1, 0, 1, 0, 1}}, NULL, view));
   return image;
}

/* Draws one case into images[0], or into images[1] with 4 samples, which is resolved into images[0]. */
static void
render(const float width[3], bool lines, unsigned samples, const VkImage images[2], const VkImageView views[2], picture out)
{
   const bool dynamic = width[0] != width[1];
   const VkPipelineShaderStageCreateInfo stages[] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = shaders[0], .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = shaders[1], .pName = "main"},
   };
   const VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   const VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &viewport, .scissorCount = 1, .pScissors = &scissor};
   const VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = lines ? VK_POLYGON_MODE_FILL : VK_POLYGON_MODE_LINE, .lineWidth = width[0]};
   const VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = samples};
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend};
   const VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = dynamic, .pDynamicStates = &(VkDynamicState){VK_DYNAMIC_STATE_LINE_WIDTH}};
   const VkPipelineRenderingCreateInfo rendering = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &format};
   const VkGraphicsPipelineCreateInfo pi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering, .stageCount = 2, .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cbs, .pDynamicState = &ds, .layout = layout};
   VkPipeline pipeline;
   VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pi, NULL, &pipeline));

   VkCommandBuffer cb;
   VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, 0, 1}, &cb));
   VK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
   VkImageMemoryBarrier2 b[2];
   for (unsigned i = 0; i < 2; ++i)
      b[i] = (VkImageMemoryBarrier2){VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, 0, VK_IMAGE_LAYOUT_GENERAL, 0, 0, images[i], {1, 0, 1, 0, 1}};
   VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = b};
   vkCmdPipelineBarrier2(cb, &dep);
   VkRenderingAttachmentInfo att = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = views[samples > 1], .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue.color.float32 = {0, 0, 0, 1}};
   if (samples > 1) {
      att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      att.resolveImageView = views[0];
      att.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }
   vkCmdBeginRendering(cb, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = scissor, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &att});
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   for (unsigned t = 0; t < 3; ++t) {
      if (dynamic)
         vkCmdSetLineWidth(cb, width[t]);
      vkCmdDraw(cb, lines ? 6 : 3, 1, lines ? 100 + 6 * t : 3 * t, 0);
   }
   vkCmdEndRendering(cb);
   b[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   dep.imageMemoryBarrierCount = 1;
   vkCmdPipelineBarrier2(cb, &dep);
   vkCmdCopyImageToBuffer(cb, images[0], VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &(VkBufferImageCopy){.imageSubresource = {1, 0, 0, 1}, .imageExtent = {SIZE, SIZE, 1}});
   const VkMemoryBarrier2 host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
   vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &host});
   VK(vkEndCommandBuffer(cb));
   VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, VK_NULL_HANDLE));
   VK(vkQueueWaitIdle(queue));
   for (unsigned y = 0; y < SIZE; ++y)
      for (unsigned x = 0; x < SIZE; ++x)
         out[y][x] = pixels[y][x][0];
   vkDestroyPipeline(dev, pipeline, NULL);
}

/* How many pixels of @a have none of @b there or next to them */
static unsigned
alone(picture a, picture b)
{
   unsigned n = 0;
   for (int y = 0; y < SIZE; ++y) {
      for (int x = 0; x < SIZE; ++x) {
         bool near = !a[y][x];
         for (int v = y - 1; v <= y + 1; ++v)
            for (int u = x - 1; u <= x + 1; ++u)
               near |= u >= 0 && v >= 0 && u < SIZE && v < SIZE && b[v][u];
         n += !near;
      }
   }
   return n;
}

static void
save(const char *dir, unsigned samples, const char *name, const char *what, picture p)
{
   char path[512];
   snprintf(path, sizeof(path), "%s/%ux-%s-%s.pgm", dir, samples, name, what);
   for (char *c = path + strlen(dir); *c; ++c)
      if (*c == ' ' || *c == ',')
         *c = '_';
   FILE *f = fopen(path, "wb");
   if (!f)
      return;
   fprintf(f, "P5 %u %u 255\n", SIZE, SIZE);
   fwrite(p, 1, sizeof(picture), f);
   fclose(f);
}

int
main(int argc, char **argv)
{
   const unsigned num_cases = sizeof(cases) / sizeof(cases[0]);
   const char *only = argc > 1 ? argv[1] : NULL;
   if (only && !strcmp(only, "list")) {
      for (unsigned i = 0; i < num_cases; ++i)
         puts(cases[i].name);
      return 0;
   }
   VkInstance inst;
   const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   VK(vkCreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app}, NULL, &inst));
   uint32_t one = 1;
   vkEnumeratePhysicalDevices(inst, &one, &pdev);
   if (!one || !pdev) { fprintf(stderr, "no Vulkan device\n"); return 2; }
   VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
   VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("Vulkan: %s, %s\n", props.properties.deviceName, driver.driverInfo);
   VkPhysicalDeviceFeatures has;
   vkGetPhysicalDeviceFeatures(pdev, &has);
   if (!has.wideLines || !has.fillModeNonSolid || props.properties.limits.lineWidthRange[1] < 8.5) {
      printf("SKIP: no wide lines, or no triangles as lines\n");
      return 77;
   }
   const float prio = 1;
   const VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .dynamicRendering = 1, .synchronization2 = 1};
   const VkPhysicalDeviceFeatures features = {.wideLines = 1, .fillModeNonSolid = 1};
   VK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pEnabledFeatures = &features}, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   VkImageView views[2];
   const VkImage images[2] = {create_image(1, &views[0]), create_image(4, &views[1])};
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = SIZE * SIZE * 4, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory mem = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vkBindBufferMemory(dev, buffer, mem, 0));
   VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&pixels));
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}, NULL, &layout));
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));
   VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(vs), vs}, NULL, &shaders[0]));
   VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(fs), fs}, NULL, &shaders[1]));

   unsigned failed = 0, count = 0;
   for (unsigned samples = 1; samples <= 4; samples += 3) {
      for (unsigned i = 0; i < num_cases; ++i) {
         if (only && strcmp(only, cases[i].name))
            continue;
         static picture edges, lines;
         render(cases[i].width, true, samples, images, views, lines);
         render(cases[i].width, false, samples, images, views, edges);
         unsigned ne = 0, nl = 0;
         for (unsigned p = 0; p < SIZE * SIZE; ++p) {
            ne += edges[p / SIZE][p % SIZE] != 0;
            nl += lines[p / SIZE][p % SIZE] != 0;
         }
         const unsigned wrong = alone(edges, lines) + alone(lines, edges);
         /* Without this, edges of 1 pixel would be right for lines of 3. */
         const bool ok = nl && !wrong && abs((int)ne - (int)nl) * 20 <= (int)nl;
         printf("%s %ux %-18s edges %5u pixels, lines %5u, %5u without a neighbour\n", ok ? "PASS" : "FAIL", samples, cases[i].name, ne, nl, wrong);
         fflush(stdout);
         if (!ok && argc > 2) {
            save(argv[2], samples, cases[i].name, "edges", edges);
            save(argv[2], samples, cases[i].name, "lines", lines);
         }
         failed += !ok;
         ++count;
      }
   }
   return failed || !count;
}
