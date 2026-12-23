/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Which target of Apple's compiler makes the code of a GPU. An imported
 * shader names its target, and a device takes only the shaders of its own.
 */
#pragma once

#include "aurora/lib/agx_chip.h"

/* The name in four letters, as the ISR1 and ISC1 blobs carry it, or NULL.
 * Apple's compiler has no target for the Max parts; the Max chips use the
 * Pro's, so G15C and G17C run the code of G15S and G17S. What does depend on
 * the size of the chip (clusters, cores, the helper tables) is not in that
 * code; the driver takes it from the kernel. */
static inline const char *
isim_target(enum agx_chip chip)
{
   switch (chip) {
   case AGX_CHIP_G15G: return "g15g";
   case AGX_CHIP_G15S:
   case AGX_CHIP_G15C: return "g15s";
   case AGX_CHIP_G16G: return "g16g";
   case AGX_CHIP_G17P: return "g17p";
   case AGX_CHIP_G17G: return "g17g";
   case AGX_CHIP_G17S:
   case AGX_CHIP_G17C: return "g17s";
   default: return NULL;
   }
}
