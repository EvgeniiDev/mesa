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
 * framebuffer, so the scissor and viewport are the framebuffer rounded up to
 * whole tiles. ISR2 record DISPATCH marks such a pipeline: the worker pairs
 * the tile program with a vertex program that covers the viewport with a
 * triangle (v1) or a strip (v2). In a multisampled pass, which takes the
 * triangle alone, the function still runs once for each pixel and names the
 * samples it reads and writes. In a layered pass it runs in every layer: the
 * draw has an instance for each, which the vertex program puts there (DISPATCH
 * flag 4), and the function reads its layer from special register 12, as the
 * driver's own background programs do. The driver draws it with every depth,
 * stencil and culling test off, then restores the application's dynamic state. The
 * thread grid must be the pass's tile (one fragment per pixel); a tile
 * function with threadgroup memory or barriers runs as a compute kernel
 * between two passes instead (form TC, hk_isim_render.h).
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
 * function drawn here reads one, so they are ignored. */
#define ISIM_TILE_DISPATCH_ARGUMENTS_VERSION 2
struct isim_tile_dispatch {
   uint32_t version; /* ISIM_TILE_DISPATCH_VERSION or _ARGUMENTS_VERSION */
   uint32_t width, height; /* threadsPerTile */
};

/* Records one tile dispatch with the bound native isim tile pipeline inside
 * the current render pass. A refusal returns VK_ERROR_FEATURE_NOT_PRESENT and
 * logs the reason; nothing is recorded. */
VkResult isim_cmd_dispatch_tile(VkCommandBuffer commandBuffer,
                                const struct isim_tile_dispatch *dispatch);
