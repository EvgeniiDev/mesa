/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * iSim's ABI: Metal tile dispatch (dispatchThreadsPerTile:) inside a
 * render pass.
 *
 * Apple compiles a tile function to a fragment-stage program (GPU_LD_MD
 * stage "tile") that reads its thread position in the tile and the tile's
 * position as special registers and orders its tile accesses with pixel
 * classes. The dispatch is a draw that covers every tile whole: the program
 * runs for each pixel of a tile, also where an edge tile reaches past the
 * pass, so the scissor and viewport are the pass's area rounded up to whole
 * tiles. An attachment can be larger than that area. ISR2 record DISPATCH
 * marks such a pipeline: the worker pairs the tile program with a vertex
 * program that covers the viewport with a triangle (v1) or a strip (v2). In a
 * multisampled pass, which takes the triangle alone, in a larger viewport
 * (form TM1, hk_isim_tile_size.h), the function still runs once for each pixel
 * and names the samples it reads and writes. In a layered pass it runs in every
 * layer: the draw has an instance for each, which the vertex program puts there
 * (DISPATCH flag 4), and the function reads its layer from special register
 * 12, as the driver's own background programs do. The driver draws it with
 * every depth, stencil and culling test off, then restores the application's
 * dynamic state. The thread grid must be the pass's tile (one fragment per
 * pixel); a tile function with threadgroup memory or barriers runs as a
 * compute kernel between two passes instead (form TC, hk_isim_render.h).
 */
#pragma once

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define ISIM_TILE_DISPATCH_VERSION 1

/* Private R32Uint imageblock word, cleared alongside colour 0. */
void isim_cmd_begin_imageblock_word(VkCommandBuffer commandBuffer,
                                    const VkRenderingInfo *info,
                                    uint32_t side);

/* A pass with explicit tile properties: square tiles of `side` pixels and an
 * explicit imageblock of `imageblock_B` bytes per pixel, or 0. The
 * imageblock's private attachments (hk_isim_tile_size.h) follow the pass's
 * colours; each starts as zero, or loads what a pass that this one resumes has
 * stored. In version 1 the third field is a flag, 1 for the word above. A
 * render reserves no threadgroup memory: `threadgroup_B` is 0. */
#define ISIM_TILE_PASS_VERSION 1
#define ISIM_TILE_PASS_BLOCK_VERSION 2
struct isim_tile_pass {
   uint32_t version; /* ISIM_TILE_PASS_VERSION or _BLOCK_VERSION */
   uint32_t side, imageblock_B, threadgroup_B;
};

/* Begins the pass, or records nothing, logs the reason and sets the command
 * buffer's error. */
void isim_cmd_begin_tile_pass(VkCommandBuffer commandBuffer,
                              const VkRenderingInfo *info,
                              const struct isim_tile_pass *pass);

/* Version 2 has the encoder's threadgroup memory arguments behind it. No tile
 * function drawn here reads one, so they are ignored. Neither version names an
 * area: the dispatch covers the tiles of the largest attachment. */
#define ISIM_TILE_DISPATCH_ARGUMENTS_VERSION 2
struct isim_tile_dispatch {
   uint32_t version; /* ISIM_TILE_DISPATCH_*VERSION */
   uint32_t width, height; /* threadsPerTile */
};

/* Version 3 (form TDA) names the pass's area from its corner, as the
 * application set it (renderTargetWidth and renderTargetHeight). The dispatch
 * covers the tiles of that area. Vulkan's render area can't stand in for it:
 * the runtime rounds that one up to 32 pixels, which is a tile too many where
 * a side of the tile is 16. */
#define ISIM_TILE_DISPATCH_AREA_VERSION 3
struct isim_tile_dispatch_area {
   struct isim_tile_dispatch base;
   uint32_t area_width, area_height;
};

/* Records one tile dispatch with the bound native isim tile pipeline inside
 * the current render pass. `dispatch` is the start of the struct its version
 * names. A refusal returns VK_ERROR_FEATURE_NOT_PRESENT and logs the reason;
 * nothing is recorded. */
VkResult isim_cmd_dispatch_tile(VkCommandBuffer commandBuffer,
                                const struct isim_tile_dispatch *dispatch);

/* Why isim_cmd_dispatch_tile() refuses `dispatch` in the render pass as it
 * stands, or NULL where it does not. A refusal changes nothing, so the answer
 * after one is its reason. The text lives as long as the driver. */
const char *isim_tile_dispatch_refusal(VkCommandBuffer commandBuffer,
                                       const struct isim_tile_dispatch *dispatch);

/* The bytes of tile memory that a pass with several samples a pixel has here,
 * on this GPU and kernel. Its tile is the largest of 32x32, 32x16 and 16x16
 * pixels with at most 2048 samples whose colours fit, or 16x16. A sample's
 * colours take a multiple of 8 bytes, at least 8. The runtime works out from
 * this what size to tell an application, before the pass begins. */
uint32_t isim_tile_memory(VkDevice device);
