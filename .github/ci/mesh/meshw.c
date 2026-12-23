/* Create the vertex and the mesh pipeline of aurora-viewport-range, so that the
 * driver prints what it compiles. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include "aurora_viewport_range_shaders.h"
#define VK(c) do { VkResult r_ = (c); if (r_) { fprintf(stderr, "%s: %d\n", #c, r_); exit(2); } } while (0)
static VkDevice dev;
static VkShaderModule mod(const uint32_t *code, size_t size) {
   VkShaderModuleCreateInfo i = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
   VkShaderModule m; VK(vkCreateShaderModule(dev, &i, NULL, &m)); return m;
}
int main(int argc, char **argv) {
   int mesh = !strncmp(argv[1], "mesh", 4);
   static uint32_t code[sizeof(viewport_range_mesh) / 4];
   memcpy(code, viewport_range_mesh, sizeof(code));
   if (!strcmp(argv[1], "mesh80")) /* 80 instead of 40 vertices */
      for (size_t i = 5, n = 0; i < sizeof(code) / 4; i += code[i] >> 16) {
         if ((code[i] == 0x00040010 && code[i + 2] == 26 && code[i + 3] == 40) || (code[i] == 0x0004002b && code[i + 3] == 40)) { code[i + 3] = 80; fprintf(stderr, "PATCHED %zu\n", ++n); }
      }
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
   VkInstance inst; VK(vkCreateInstance(&ii, NULL, &inst));
   uint32_t n = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &n, &pd); if (!n) { puts("no device"); return 2; }
   VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pd, &p); fprintf(stderr, "DEVICE %s\n", p.deviceName);
   VkPhysicalDeviceMeshShaderFeaturesEXT mf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT, .meshShader = 1};
   VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &mf, .dynamicRendering = 1, .maintenance4 = 1};
   const char *ext[] = {"VK_EXT_mesh_shader"}; float prio = 1;
   VkDeviceQueueCreateInfo q = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
   VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f13, .queueCreateInfoCount = 1, .pQueueCreateInfos = &q, .enabledExtensionCount = 1, .ppEnabledExtensionNames = ext};
   VK(vkCreateDevice(pd, &di, NULL, &dev));
   VkShaderStageFlagBits st = mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT;
   VkPushConstantRange pr = {st, 0, 68};
   VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
   VkPipelineLayout layout; VK(vkCreatePipelineLayout(dev, &li, NULL, &layout));
   VkPipelineShaderStageCreateInfo s[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = st, .pName = "main",
       .module = mesh ? mod(code, sizeof(code)) : mod(viewport_range_vert, sizeof(viewport_range_vert))},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .pName = "main",
       .module = mod(viewport_range_frag, sizeof(viewport_range_frag))}};
   VkFormat fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
   VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkPipelineViewportStateCreateInfo vs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
   VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1};
   VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1};
   VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 15};
   VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ba};
   VkDynamicState ds[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = ds};
   VkGraphicsPipelineCreateInfo gi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri, .stageCount = 2, .pStages = s,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vs, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb, .pDynamicState = &dy, .layout = layout};
   VkPipeline pipe; VK(vkCreateGraphicsPipelines(dev, NULL, 1, &gi, NULL, &pipe));
   fprintf(stderr, "PIPELINE DONE %s\n", argv[1]);
   _exit(0);
}
