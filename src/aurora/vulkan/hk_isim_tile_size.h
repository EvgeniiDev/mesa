/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"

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

static inline enum pipe_format
isim_block_format(unsigned slot_B)
{
   return slot_B == 4 ? PIPE_FORMAT_R32_UINT
        : slot_B == 8 ? PIPE_FORMAT_R32G32_UINT
                      : PIPE_FORMAT_R32G32B32A32_UINT;
}
