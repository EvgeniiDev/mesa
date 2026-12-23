/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"
#include "util/macros.h"

/* A Metal explicit imageblock's struct lies in private integer attachments
 * behind the pass's colours: one for each 16 bytes, the last one of 4, 8
 * or 16 (tests/metal/native/tiles.py block_slots()). Its size here is what
 * they hold together. */
#define ISIM_MAX_BLOCK_B 64

/* How many attachments hold `bytes`; 0 for a size they never add up to. */
static inline unsigned
isim_block_slots(unsigned bytes)
{
   const unsigned tail = bytes % 16;
   if (bytes > ISIM_MAX_BLOCK_B || (tail && tail != 4 && tail != 8))
      return 0;
   return bytes / 16 + !!tail;
}

static inline unsigned
isim_block_slot_B(unsigned bytes, unsigned slot)
{
   return bytes - 16 * slot < 16 ? bytes - 16 * slot : 16;
}

/* Whether a pipeline with pipeline_B bytes of explicit imageblock may draw in
 * a pass with pass_B bytes and `attachments` colour attachments, the
 * struct's included. A pipeline that names no imageblock leaves the pass's
 * alone, as long as none of its rt_count colours lies in the struct's slots:
 * every imported fragment is a translucent one, which hides nothing earlier. */
static inline bool
isim_block_fits(unsigned pipeline_B, unsigned rt_count, unsigned pass_B,
                unsigned attachments)
{
   return pipeline_B == pass_B ||
          (!pipeline_B && rt_count + isim_block_slots(pass_B) <= attachments);
}

/* The largest side of the viewport below. The GPU moves a triangle's corner
 * beyond 20480 pixels to 20480, and from 28672 on it drops the whole triangle.
 * That was measured on G17P only. Clipped at 1.25 times this viewport, the
 * triangle has all its corners between 0 and 20480. */
#define ISIM_TILE_VIEWPORT_MAX 16384

/* The viewport, from the corner, in which one triangle covers a multisampled
 * tile dispatch of w x h pixels and gives each of them one fragment; false if
 * there is none.
 *
 * The GPU clips the triangle to 1.25 times the viewport and draws the rest as a
 * fan from its bottom left corner (measured on G15S, G17P and G17S). The cuts
 * of the fan lie along x/vw + y/vh = 1.25 and 0.4 x/vw + y/vh = 1.25, and a
 * pixel with samples on both sides of a cut gets two fragments. So the pixel
 * furthest from the corner has to lie before the first cut, which comes before
 * the second. With both sides at their maximum the first is x + y = 20480. */
static inline bool
isim_tile_viewport(uint64_t w, uint64_t h, uint32_t *vw, uint32_t *vh)
{
   /* Twice the size will do. Where a side is too long for that, the other one
    * makes up for it. */
   const unsigned scale = MAX2(w, h) <= ISIM_TILE_VIEWPORT_MAX / 2 ? 2 : 4;
   *vw = MIN2(w * scale, ISIM_TILE_VIEWPORT_MAX);
   *vh = MIN2(h * scale, ISIM_TILE_VIEWPORT_MAX);
   return 4 * (w * *vh + h * *vw) <= 5ull * *vw * *vh;
}

static inline enum pipe_format
isim_block_format(unsigned slot_B)
{
   return slot_B == 4 ? PIPE_FORMAT_R32_UINT
        : slot_B == 8 ? PIPE_FORMAT_R32G32_UINT
                      : PIPE_FORMAT_R32G32B32A32_UINT;
}
