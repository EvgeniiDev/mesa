/* Two faults of the Vulkan driver for Apple GPUs, seen by what is drawn:
 *
 *   mesa#4166  Triangles drawn as corners (VK_POLYGON_MODE_POINT) get corners as big as lineWidth. They must be 1 pixel.
 *              Repaired by mesa#4175.
 *   mesa#4183  M1 and M2 keep state of the draw before if only the geometry or tessellation shader changes. For example,
 *              triangles after lines lose their depth bias.
 *
 *   cc -O2 -o vk-draw-state vk-draw-state.c -ldl -lm
 *   ./vk-draw-state                    with the installed driver
 *   ./vk-draw-state FOLDER             with the driver in this folder: a build of Mesa, or where it was installed to
 *   ./vk-draw-state FOLDER PICTURES    also saves the pictures that are wrong. "-" as FOLDER is the installed driver
 *
 * It takes a few seconds, needs no window and changes nothing. All pictures are drawn in memory, 128 x 64 pixels.
 * The last two lines are the results. Exit status: 0 both right, 1 one is wrong, 2 error, 77 this driver can't be tested.
 *
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT */
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <vulkan/vulkan.h>

#define W 128
#define H 64
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

@SHADERS@

/* In the vertex shader: where the vertices of each thing are */
enum { TWO_TRIANGLES = 0, CORNERS = 6, UPPER_LINE = 9, LOWER_LINE = 11 };

#define INSTANCE_FUNCTIONS(X) \
   X(CreateDevice) X(DestroyInstance) X(EnumerateDeviceExtensionProperties) X(EnumeratePhysicalDevices) X(GetDeviceProcAddr) \
   X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceProperties2) X(GetPhysicalDeviceQueueFamilyProperties)
#define DEVICE_FUNCTIONS(X) \
   X(AllocateCommandBuffers) X(AllocateMemory) X(BeginCommandBuffer) X(BindBufferMemory) X(BindImageMemory) X(CmdBeginRendering) \
   X(CmdBindPipeline) X(CmdCopyImageToBuffer) X(CmdDraw) X(CmdEndRendering) X(CmdPipelineBarrier2) X(CmdPushConstants) \
   X(CmdSetPrimitiveTopology) X(CreateBuffer) X(CreateCommandPool) X(CreateFence) X(CreateGraphicsPipelines) X(CreateImage) \
   X(CreateImageView) X(CreatePipelineLayout) X(CreateShaderModule) X(DestroyBuffer) X(DestroyCommandPool) X(DestroyDevice) \
   X(DestroyFence) X(DestroyImage) X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout) X(DestroyShaderModule) \
   X(DeviceWaitIdle) X(EndCommandBuffer) X(FreeCommandBuffers) X(FreeMemory) X(GetBufferMemoryRequirements) X(GetDeviceQueue) \
   X(GetImageMemoryRequirements) X(MapMemory) X(QueueSubmit) X(ResetFences) X(WaitForFences)
#define DECLARE(name) static PFN_vk##name vk##name;
INSTANCE_FUNCTIONS(DECLARE)
DEVICE_FUNCTIONS(DECLARE)

static VkInstance instance;
static VkPhysicalDevice gpu;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkFence fence;
static VkPipelineLayout layout;
static struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
} color, depth;
static VkBuffer buffer;
static VkDeviceMemory buffer_memory;
static const uint8_t (*mapped)[W][4];
static VkPipeline pipelines[96];
static unsigned pipeline_count;
static const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM, depth_format = VK_FORMAT_D32_SFLOAT;
static const char *picture_folder;

typedef struct {
   uint8_t at[H][W][4];
} picture;

#define VK(call)                                                       \
   do {                                                                \
      VkResult r_ = (call);                                            \
      if (r_ != VK_SUCCESS) {                                          \
         printf("ERROR: %s: %d\n", #call, r_);                         \
         exit(2);                                                      \
      }                                                                \
   } while (0)

static void
fail(int status, const char *why)
{
   printf("%s: %s\n", status == 77 ? "NOT TESTED" : "ERROR", why);
   exit(status);
}

/* ---- the driver ---- */

static PFN_vkGetInstanceProcAddr
open_driver(const char *folder)
{
   if (!folder || !strcmp(folder, "-")) {
      void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
      if (!lib)
         fail(2, "libvulkan.so.1 (the Vulkan loader) isn't installed");
      printf("Driver: the installed one\n");
      return (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   }

   /* The driver itself, without the loader and without any settings */
   static const char *const places[] = {"", "/lib", "/lib64", "/usr/lib", "/usr/lib64", "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/src/aurora/vulkan"};
   char path[4096];
   for (unsigned i = 0; i < COUNT(places); ++i) {
      struct stat st;
      snprintf(path, sizeof(path), "%s%s/libvulkan_aurora.so", folder, places[i]);
      if (stat(path, &st))
         continue;
      char *full = realpath(path, NULL);
      void *lib = dlopen(full ? full : path, RTLD_NOW);
      if (!lib)
         fail(2, dlerror());
      printf("Driver: libvulkan_aurora.so from the folder\n");
      PFN_vkVoidFunction (*negotiate)(uint32_t *) = (void *)dlsym(lib, "vk_icdNegotiateLoaderICDInterfaceVersion");
      if (negotiate)
         negotiate(&(uint32_t){5});
      free(full);
      return (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
   }
   fail(2, "no libvulkan_aurora.so in this folder");
   return NULL;
}

static bool
has_extension(const char *name)
{
   uint32_t n = 0;
   VK(vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, NULL));
   VkExtensionProperties *p = calloc(n, sizeof(*p));
   VK(vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, p));
   bool found = false;
   for (uint32_t i = 0; i < n; ++i)
      found |= !strcmp(p[i].extensionName, name);
   free(p);
   return found;
}

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(gpu, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits >> i & 1) || (props.memoryTypes[i].propertyFlags & flags) != flags)
         continue;
      VkDeviceMemory m;
      VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, i}, NULL, &m));
      return m;
   }
   fail(2, "no memory for this");
   return VK_NULL_HANDLE;
}

static struct target
create_target(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
   struct target t;
   VK(vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .usage = usage}, NULL, &t.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, t.image, &req);
   t.memory = allocate(req, 0);
   VK(vkBindImageMemory(dev, t.image, t.memory, 0));
   VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t.image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format, .subresourceRange = {aspect, 0, 1, 0, 1}}, NULL, &t.view));
   return t;
}

static struct {
   bool corners, wide_lines, geometry, tessellation, libraries, any_topology, point_size_for_corners;
} can;

static void
open_device(const char *folder)
{
   PFN_vkGetInstanceProcAddr get = open_driver(folder);
   PFN_vkCreateInstance create = get ? (PFN_vkCreateInstance)get(NULL, "vkCreateInstance") : NULL;
   if (!create)
      fail(2, "this isn't a Vulkan driver");
   VK(create(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vk-draw-state", .apiVersion = VK_API_VERSION_1_3}}, NULL, &instance));
#define LOAD(name) if (!(vk##name = (PFN_vk##name)get(instance, "vk" #name))) fail(2, "no vk" #name);
   INSTANCE_FUNCTIONS(LOAD)

   /* The first real GPU. A software renderer only if there is nothing else */
   VkPhysicalDevice all[16];
   uint32_t n = COUNT(all);
   VkResult r = vkEnumeratePhysicalDevices(instance, &n, all);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !n)
      fail(2, "this driver finds no GPU");
   for (uint32_t i = 0; i < n; ++i) {
      VkPhysicalDeviceProperties2 p = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      vkGetPhysicalDeviceProperties2(all[i], &p);
      if (!gpu || p.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
         gpu = all[i];
         if (p.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)
            break;
      }
   }

   const bool maintenance5 = has_extension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
   const bool dynamic3 = has_extension(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
   can.libraries = has_extension(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) && has_extension(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);

   VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
   VkPhysicalDeviceMaintenance5PropertiesKHR m5 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR, &driver};
   VkPhysicalDeviceExtendedDynamicState3PropertiesEXT d3 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT, maintenance5 ? (void *)&m5 : &driver};
   VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, dynamic3 ? (void *)&d3 : d3.pNext};
   vkGetPhysicalDeviceProperties2(gpu, &props);
   printf("GPU: %s, %s %s\n", props.properties.deviceName, driver.driverName, driver.driverInfo);
   if (props.properties.apiVersion < VK_API_VERSION_1_3)
      fail(77, "this driver has no Vulkan 1.3");
   can.any_topology = dynamic3 && d3.dynamicPrimitiveTopologyUnrestricted;
   can.point_size_for_corners = maintenance5 && m5.polygonModePointSize;

   VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT libraries = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT};
   VkPhysicalDeviceVulkan13Features v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, can.libraries ? &libraries : NULL};
   VkPhysicalDeviceFeatures2 has = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v13};
   vkGetPhysicalDeviceFeatures2(gpu, &has);
   can.corners = has.features.fillModeNonSolid;
   can.wide_lines = has.features.wideLines && props.properties.limits.lineWidthRange[1] >= 16;
   const bool points = has.features.largePoints && has.features.shaderTessellationAndGeometryPointSize;
   can.geometry = has.features.geometryShader && points;
   can.tessellation = has.features.tessellationShader && points;
   if (can.libraries && !libraries.graphicsPipelineLibrary) {
      can.libraries = false;
      v13.pNext = NULL;
   }

   uint32_t family = 0, families = 16;
   VkQueueFamilyProperties family_props[16];
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, family_props);
   while (family < families && !(family_props[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      ++family;
   if (family == families)
      fail(77, "this GPU has no queue for graphics");

   VkPhysicalDeviceVulkan13Features want13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, v13.pNext, .dynamicRendering = VK_TRUE, .synchronization2 = VK_TRUE};
   const VkPhysicalDeviceFeatures2 want = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &want13, {
      .fillModeNonSolid = can.corners, .wideLines = can.wide_lines, .geometryShader = can.geometry, .tessellationShader = can.tessellation,
      .largePoints = can.geometry || can.tessellation, .shaderTessellationAndGeometryPointSize = can.geometry || can.tessellation}};
   const char *extensions[3];
   uint32_t extension_count = 0;
   if (can.libraries) {
      extensions[extension_count++] = VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME;
      extensions[extension_count++] = VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME;
   }
   /* Its property any_topology only counts if it is on. */
   if (dynamic3)
      extensions[extension_count++] = VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME;
   const float priority = 1;
   VK(vkCreateDevice(gpu, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &want, .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority}, .enabledExtensionCount = extension_count, .ppEnabledExtensionNames = extensions}, NULL, &dev));
#define LOAD_DEVICE(name) if (!(vk##name = (PFN_vk##name)vkGetDeviceProcAddr(dev, "vk" #name))) fail(2, "no vk" #name);
   DEVICE_FUNCTIONS(LOAD_DEVICE)

   vkGetDeviceQueue(dev, family, 0, &queue);
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family}, NULL, &pool));
   VK(vkCreateFence(dev, &(VkFenceCreateInfo){VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float)}}, NULL, &layout));
   color = create_target(color_format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
   depth = create_target(depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sizeof(picture), .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   buffer_memory = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vkBindBufferMemory(dev, buffer, buffer_memory, 0));
   VK(vkMapMemory(dev, buffer_memory, 0, VK_WHOLE_SIZE, 0, (void **)&mapped));
}

static void
close_device(void)
{
   vkDeviceWaitIdle(dev);
   while (pipeline_count)
      vkDestroyPipeline(dev, pipelines[--pipeline_count], NULL);
   const struct target *targets[] = {&color, &depth};
   for (unsigned i = 0; i < 2; ++i) {
      vkDestroyImageView(dev, targets[i]->view, NULL);
      vkDestroyImage(dev, targets[i]->image, NULL);
      vkFreeMemory(dev, targets[i]->memory, NULL);
   }
   vkDestroyBuffer(dev, buffer, NULL);
   vkFreeMemory(dev, buffer_memory, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyFence(dev, fence, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
}

/* ---- pipelines ---- */

struct shader {
   const uint32_t *code;
   size_t size;
};
#define SHADER(name) ((struct shader){name, sizeof(name)})

struct state {
   struct shader vertex, control, evaluation, geometry; /* .code is NULL for those that aren't used */
   VkPolygonMode mode;
   float line_width;
   bool bias;         /* depth bias, towards the viewer */
   bool any_topology; /* set for each draw */
};

/* A pipeline, or a library with some parts of one, or a pipeline made of two libraries */
static VkPipeline
create_pipeline(const struct state *s, VkGraphicsPipelineLibraryFlagsEXT parts, const VkPipeline *libraries)
{
   const VkGraphicsPipelineLibraryFlagsEXT before = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
   const VkGraphicsPipelineLibraryFlagsEXT after = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
   VkPipelineShaderStageCreateInfo stages[5];
   uint32_t stage_count = 0;
   const struct {
      struct shader shader;
      VkShaderStageFlagBits stage;
      VkGraphicsPipelineLibraryFlagsEXT part;
   } shaders[] = {
      {s->vertex, VK_SHADER_STAGE_VERTEX_BIT, before},
      {s->control, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, before},
      {s->evaluation, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, before},
      {s->geometry, VK_SHADER_STAGE_GEOMETRY_BIT, before},
      {SHADER(frag), VK_SHADER_STAGE_FRAGMENT_BIT, after},
   };
   for (unsigned i = 0; i < COUNT(shaders); ++i) {
      if (!shaders[i].shader.code || libraries || (parts && !(parts & shaders[i].part)))
         continue;
      stages[stage_count] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = shaders[i].stage, .pName = "main"};
      VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = shaders[i].shader.size, .pCode = shaders[i].shader.code}, NULL, &stages[stage_count++].module));
   }

   const VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   const VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = s->control.code ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   const VkPipelineTessellationStateCreateInfo ts = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, .patchControlPoints = 3};
   const VkViewport viewport = {0, 0, W, H, 0, 1};
   const VkRect2D scissor = {{0, 0}, {W, H}};
   const VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &viewport, .scissorCount = 1, .pScissors = &scissor};
   const VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = s->mode, .lineWidth = s->line_width, .depthBiasEnable = s->bias, .depthBiasConstantFactor = -65536};
   const VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   const VkPipelineDepthStencilStateCreateInfo zs = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS};
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend};
   const VkDynamicState topology = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
   const VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = s->any_topology, .pDynamicStates = &topology};
   const VkPipelineRenderingCreateInfo rendering = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &color_format, .depthAttachmentFormat = depth_format};
   const VkGraphicsPipelineLibraryCreateInfoEXT part = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &rendering, parts};
   const VkPipelineLibraryCreateInfoKHR link = {VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, .libraryCount = 2, .pLibraries = libraries};
   VkGraphicsPipelineCreateInfo info = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, libraries ? (const void *)&link : parts ? (const void *)&part : &rendering, .flags = parts ? VK_PIPELINE_CREATE_LIBRARY_BIT_KHR : 0, .layout = layout};
   if (!libraries) {
      info.stageCount = stage_count;
      info.pStages = stages;
      info.pDynamicState = &ds;
      info.pMultisampleState = &ms;
      if (!parts || parts & before) {
         info.pVertexInputState = &vi;
         info.pInputAssemblyState = &ia;
         info.pTessellationState = s->control.code ? &ts : NULL;
         info.pViewportState = &vp;
         info.pRasterizationState = &rs;
      }
      if (!parts || parts & after) {
         info.pDepthStencilState = &zs;
         info.pColorBlendState = &cb;
      }
   }
   if (pipeline_count == COUNT(pipelines))
      fail(2, "too many pipelines");
   VkPipeline p;
   VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, &p));
   for (uint32_t i = 0; i < stage_count; ++i)
      vkDestroyShaderModule(dev, stages[i].module, NULL);
   return pipelines[pipeline_count++] = p;
}

/* ---- pictures ---- */

struct draw {
   VkPipeline pipeline;
   unsigned first, count;
   float shift;                  /* in pixels to the right */
   VkPrimitiveTopology topology; /* only for pipelines that take any */
};

/* Red: 255 where something was drawn. Green: how fast the shader's input changes. Blue and alpha: the place in the point */
static void
render(const struct draw *draws, unsigned count, bool any_topology, picture *out)
{
   VkCommandBuffer cb;
   VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1}, &cb));
   VK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}));
   VkImageMemoryBarrier2 b[] = {
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, 0, color.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, 0, 0, depth.image, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}},
   };
   vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = b});
   const VkRenderingAttachmentInfo color_info = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = color.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
   const VkRenderingAttachmentInfo depth_info = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = depth.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .clearValue.depthStencil.depth = 0.5};
   vkCmdBeginRendering(cb, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea.extent = {W, H}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color_info, .pDepthAttachment = &depth_info});
   for (unsigned i = 0; i < count; ++i) {
      if (!i || draws[i].pipeline != draws[i - 1].pipeline)
         vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, draws[i].pipeline);
      if (any_topology)
         vkCmdSetPrimitiveTopology(cb, draws[i].topology);
      vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &draws[i].shift);
      vkCmdDraw(cb, draws[i].count, 1, draws[i].first, 0);
   }
   vkCmdEndRendering(cb);
   b[0].oldLayout = b[0].newLayout;
   b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = b});
   vkCmdCopyImageToBuffer(cb, color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &(VkBufferImageCopy){.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}});
   const VkMemoryBarrier2 host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
   vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &host});
   VK(vkEndCommandBuffer(cb));
   VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, fence));
   if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ull) != VK_SUCCESS)
      fail(2, "the GPU didn't finish a picture in 10 seconds. Please don't repeat this, and look at the kernel log");
   VK(vkResetFences(dev, 1, &fence));
   memcpy(out, mapped, sizeof(*out));
   vkFreeCommandBuffers(dev, pool, 1, &cb);
}

static void
save(const char *name, const picture *p)
{
   if (!picture_folder)
      return;
   char path[4096];
   const int start = snprintf(path, sizeof(path), "%s/", picture_folder);
   snprintf(path + start, sizeof(path) - start, "%s.pam", name);
   for (char *c = path + start; *c; ++c)
      if (*c == ' ' || *c == ',')
         *c = '-';
   FILE *f = fopen(path, "wb");
   if (!f || fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", W, H) < 0 || fwrite(p, sizeof(*p), 1, f) != 1)
      printf("can't write the picture \"%s\"\n", name);
   if (f)
      fclose(f);
}

/* How many pixels were drawn in a part of the picture */
static unsigned
drawn(const picture *p, unsigned x0, unsigned y0, unsigned x1, unsigned y1)
{
   unsigned n = 0;
   for (unsigned y = y0; y < y1; ++y)
      for (unsigned x = x0; x < x1; ++x)
         n += p->at[y][x][0] != 0;
   return n;
}

enum result { RIGHT, WRONG, UNKNOWN };

/* ---- mesa#4166 ---- */

static enum result
corner_size(char *summary, size_t size)
{
   if (!can.corners) {
      snprintf(summary, size, "this driver can't draw the corners of triangles");
      return UNKNOWN;
   }
   static const float widths[] = {1, 2, 5, 8, 16};
   const unsigned width_count = can.wide_lines ? COUNT(widths) : 1;
   char sizes[2][64] = {"", ""};
   bool wrong = false, nothing = false;
   for (unsigned with_size = 0; with_size < 2; ++with_size) {
      /* Three corners. The second shader also writes gl_PointSize = 9, which counts only with polygonModePointSize. */
      const float want = with_size && can.point_size_for_corners ? 9 : 1;
      for (unsigned i = 0; i < width_count; ++i) {
         const struct state s = {with_size ? SHADER(vert_size) : SHADER(vert), .mode = VK_POLYGON_MODE_POINT, .line_width = widths[i]};
         picture p;
         render(&(struct draw){create_pipeline(&s, 0, NULL), CORNERS, 3}, 1, false, &p);
         const unsigned n = drawn(&p, 0, 0, W, H);
         const float got = sqrtf(n / 3.0f);
         const bool ok = n == 3 * want * want;
         printf("%s  line width %2g%s: corners of %.3g x %.3g pixels%s\n", ok ? "ok   " : "WRONG", widths[i], with_size ? ", gl_PointSize 9" : "", got, got, ok ? "" : want == 1 ? ", should be 1 x 1" : ", should be 9 x 9");
         char number[16];
         snprintf(number, sizeof(number), "%s%.3g", i ? ", " : "", got);
         strncat(sizes[with_size], number, sizeof(sizes[0]) - strlen(sizes[with_size]) - 1);
         wrong |= !ok;
         nothing |= !n;
         if (!ok) {
            char name[64];
            snprintf(name, sizeof(name), "corners, line width %g%s", widths[i], with_size ? ", point size 9" : "");
            save(name, &p);
         }
      }
   }

   /* A line, corners and a line again, and only the topology changes between them */
   if (can.any_topology && can.wide_lines) {
      const struct state s = {SHADER(vert), .mode = VK_POLYGON_MODE_POINT, .line_width = 5, .any_topology = true};
      const VkPipeline pipeline = create_pipeline(&s, 0, NULL);
      const struct draw draws[] = {
         {pipeline, UPPER_LINE, 2, 0, VK_PRIMITIVE_TOPOLOGY_LINE_LIST},
         {pipeline, CORNERS, 3, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
         {pipeline, LOWER_LINE, 2, 0, VK_PRIMITIVE_TOPOLOGY_LINE_LIST},
      };
      picture p;
      render(draws, COUNT(draws), true, &p);
      const unsigned upper = drawn(&p, 96, 0, 97, H / 2), lower = drawn(&p, 96, H / 2, 97, H), corners = drawn(&p, 0, 0, W / 2, H);
      const bool ok = upper == 5 && lower == 5 && corners == 3;
      printf("%s  line, corners, line, all with line width 5: the lines are %u and %u pixels wide, the corners %.3g%s\n", ok ? "ok   " : "WRONG", upper, lower, sqrtf(corners / 3.0f), ok ? "" : ", should be 5, 5 and 1");
      wrong |= !ok;
      nothing |= !upper || !lower || !corners;
      if (!ok)
         save("line, corners, line", &p);
   }
   if (nothing)
      snprintf(summary, size, "nothing was drawn, so this says nothing about the size");
   else
      snprintf(summary, size, "corners are %s pixels at line width %s; with gl_PointSize 9 they are %s", sizes[0], can.wide_lines ? "1, 2, 5, 8, 16" : "1", sizes[1]);
   return nothing ? UNKNOWN : wrong ? WRONG : RIGHT;
}

/* ---- mesa#4183 ---- */

/* Each of them draws the same two triangles, and the shaders between vertex and fragment shader make lines or points of
 * them. The first triangle is a little behind the depth buffer. Only the depth bias brings it to the front, and that is for
 * triangles only. */
enum { TRIANGLES, LINES, POINTS, KINDS };
static const char *const kinds[] = {"triangles", "lines", "points"};
enum { GEOMETRY, TESSELLATION, GROUPS };
static const char *const groups[] = {"geometry shader", "tessellation"};

static struct {
   unsigned pairs, wrong; /* pairs of draws */
   unsigned lost, all;    /* pixels of triangles after something else */
   bool unusable;
} state_result;

/* In a render of their own the draws can't be wrong. */
static void
draw_alone(unsigned group, unsigned k, const char *how, VkPipeline pipeline, picture *alone)
{
   render(&(struct draw){pipeline, TWO_TRIANGLES, 6}, 1, false, alone);
   const unsigned behind = drawn(alone, 0, 0, 32, 32), front = drawn(alone, 32, 32, 64, 64);
   /* 22 x 22 / 2 pixels, two edges of 22 pixels (one with tessellation), three points of 4 x 4 pixels. Not all GPUs draw the
    * same number, and a diagonal line can cover two pixels in each row. */
   static const unsigned least[GROUPS][KINDS] = {{200, 35, 40}, {200, 17, 40}}, most[GROUPS][KINDS] = {{280, 80, 60}, {280, 30, 60}};
   const bool ok = front >= least[group][k] && front <= most[group][k] && (k == TRIANGLES ? behind == front : !behind);
   printf("%s  %s, %s alone, %s: %u pixels, and %u with the help of the depth bias%s\n", ok ? "ok   " : "WRONG", groups[group], kinds[k], how, front, behind, ok ? "" : ". So the rest can't be judged");
   if (ok)
      return;
   state_result.unusable = true;
   char name[96];
   snprintf(name, sizeof(name), "%s, %s alone, %s", groups[group], kinds[k], how);
   save(name, alone);
}

/* The first one goes to the right half, the second one to the left half. There it must look like alone. */
static void
draw_pair(unsigned group, unsigned first, unsigned second, const char *how, const VkPipeline *pipeline, const picture *alone)
{
   const struct draw draws[] = {{pipeline[first], TWO_TRIANGLES, 6, 64}, {pipeline[second], TWO_TRIANGLES, 6, 0}};
   picture p;
   render(draws, 2, false, &p);
   unsigned missing = 0, extra = 0, values = 0;
   for (unsigned y = 0; y < H; ++y) {
      for (unsigned x = 0; x < W / 2; ++x) {
         const uint8_t *a = alone[second].at[y][x], *b = p.at[y][x];
         missing += a[0] && !b[0];
         extra += !a[0] && b[0];
         /* gl_PointCoord has a value only in points. */
         for (unsigned c = 1; a[0] && b[0] && c < (second == POINTS ? 4 : 2); ++c) {
            if (abs(a[c] - b[c]) > 2) {
               ++values;
               break;
            }
         }
      }
   }
   const bool ok = !missing && !extra && !values;
   const unsigned should = drawn(&alone[second], 0, 0, W / 2, H);
   printf("%s  %s, %s after %s, %s", ok ? "ok   " : "WRONG", groups[group], kinds[second], kinds[first], how);
   if (ok)
      printf(": the same %u pixels as alone\n", should);
   else
      printf(": of %u pixels, %u are missing and %u have another value, and %u are too many\n", should, missing, values, extra);
   ++state_result.pairs;
   state_result.wrong += !ok;
   if (second == TRIANGLES) {
      state_result.lost += missing;
      state_result.all += should;
   }
   state_result.unusable |= !drawn(&p, W / 2, 0, W, H);
   if (!ok) {
      char name[96];
      snprintf(name, sizeof(name), "%s, %s after %s, %s", groups[group], kinds[second], kinds[first], how);
      save(name, &p);
   }
}

static enum result
shaders_between(char *summary, size_t size)
{
   if (!can.geometry && !can.tessellation) {
      snprintf(summary, size, "this driver has no geometry and no tessellation shaders");
      return UNKNOWN;
   }
#define KIND(...) {SHADER(vert), .line_width = 1, .bias = true, __VA_ARGS__}
   const struct state states[GROUPS][KINDS] = {
      [GEOMETRY] = {
         [TRIANGLES] = KIND(.geometry = {NULL, 0}),
         [LINES] = KIND(.geometry = SHADER(to_lines)),
         [POINTS] = KIND(.geometry = SHADER(to_points)),
      },
      [TESSELLATION] = {
         [TRIANGLES] = KIND(.control = SHADER(tesc), .evaluation = SHADER(tese_triangles)),
         [LINES] = KIND(.control = SHADER(tesc), .evaluation = SHADER(tese_isolines)),
         [POINTS] = KIND(.control = SHADER(tesc), .evaluation = SHADER(tese_points)),
      },
   };
   for (unsigned group = 0; group < GROUPS; ++group) {
      if (group == GEOMETRY ? !can.geometry : !can.tessellation) {
         printf("skip   %s: the driver has none\n", groups[group]);
         continue;
      }
      for (unsigned shared = 0; shared <= can.libraries; ++shared) {
         /* With libraries, all three have the very same fragment shader. */
         const char *how = shared ? "one fragment shader for both" : "separate pipelines";
         VkPipeline pipeline[KINDS], libraries[2];
         if (shared)
            libraries[1] = create_pipeline(&states[group][0], VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, NULL);
         static picture alone[KINDS];
         for (unsigned k = 0; k < KINDS; ++k) {
            if (shared) {
               libraries[0] = create_pipeline(&states[group][k], VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT | VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, NULL);
               pipeline[k] = create_pipeline(&states[group][k], 0, libraries);
            } else {
               pipeline[k] = create_pipeline(&states[group][k], 0, NULL);
            }
            draw_alone(group, k, how, pipeline[k], &alone[k]);
         }
         for (unsigned first = 0; first < KINDS; ++first) {
            for (unsigned second = 0; second < KINDS; ++second) {
               if (first != second)
                  draw_pair(group, first, second, how, pipeline, alone);
            }
         }
      }
   }
   if (state_result.unusable)
      snprintf(summary, size, "a draw alone is wrong already, so this says nothing about the draw after it");
   else
      snprintf(summary, size, "%u of %u pairs of draws are wrong; triangles after others lost %u of %u pixels", state_result.wrong, state_result.pairs, state_result.lost, state_result.all);
   return state_result.unusable ? UNKNOWN : state_result.wrong ? WRONG : RIGHT;
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   if (argc > 3 || (argc > 1 && argv[1][0] == '-' && argv[1][1])) {
      printf("usage: %s [FOLDER with a driver, or - [FOLDER for pictures]]\n", argv[0]);
      return 2;
   }
   picture_folder = argc > 2 ? argv[2] : NULL;
   open_device(argc > 1 ? argv[1] : NULL);

   char summary[2][256];
   const enum result results[] = {corner_size(summary[0], sizeof(summary[0])), shaders_between(summary[1], sizeof(summary[1]))};
   close_device();
   static const char *const words[] = {"RIGHT", "WRONG", "NOT TESTED"};
   printf("\nmesa#4166 size of corners:      %s: %s\n", words[results[0]], summary[0]);
   printf("mesa#4183 state after a change: %s: %s\n", words[results[1]], summary[1]);
   return results[0] == WRONG || results[1] == WRONG ? 1 : results[0] == UNKNOWN || results[1] == UNKNOWN ? 77 : 0;
}
