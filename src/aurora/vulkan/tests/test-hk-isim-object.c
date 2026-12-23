/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of isim_object_payload_max(): the answer the runtime refuses an
 * object pipeline by when the app makes it. */

#include <stdio.h>
#include <stdlib.h>

#include "hk_isim_object.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

int
main(void)
{
   const uint64_t all = ~UINT64_C(0);
   const uint64_t storage = DRM_ASAHI_FEATURE_TASK_MESH_STORAGE;

   /* M5: the storage alone, and Metal's own limit. */
   static const enum agx_chip m5[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(m5); ++i) {
      CHECK(isim_object_payload_max(m5[i], storage) == 16384);
      CHECK(isim_object_payload_max(m5[i], all & ~storage) ==
            ISIM_OBJECT_NO_KERNEL_STORAGE);
      CHECK(isim_object_payload_max(m5[i], 0) ==
            ISIM_OBJECT_NO_KERNEL_STORAGE);
   }

   /* Gen1: as a kernel, whatever the kernel driver has. */
   static const enum agx_chip gen1[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gen1); ++i) {
      CHECK(isim_object_payload_max(gen1[i], all) == ISIM_OBJECT_PAYLOAD_MAX);
      CHECK(isim_object_payload_max(gen1[i], 0) == ISIM_OBJECT_PAYLOAD_MAX);
   }

   /* No other chip, also not one whose kernel has the storage. */
   static const enum agx_chip none[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(none); ++i) {
      CHECK(isim_object_payload_max(none[i], all) == ISIM_OBJECT_UNSUPPORTED);
      CHECK(isim_object_payload_max(none[i], 0) == ISIM_OBJECT_UNSUPPORTED);
   }
   return 0;
}
