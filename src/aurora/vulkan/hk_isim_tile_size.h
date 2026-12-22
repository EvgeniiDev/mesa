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

static inline enum pipe_format
isim_block_format(unsigned slot_B)
{
   return slot_B == 4 ? PIPE_FORMAT_R32_UINT
        : slot_B == 8 ? PIPE_FORMAT_R32G32_UINT
                      : PIPE_FORMAT_R32G32B32A32_UINT;
}
