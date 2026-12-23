/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What agx_fast_link() makes of a fragment part that reads the barycentric
 * coordinates: it keeps the flag, for which the coefficient setup names slots,
 * and asks for them in OUTPUT_SELECT. Without that bit the rasterizer numbers
 * the corners of the triangles the clipper makes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_device.h"
#include "agx_linker.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static struct agx_va va;
static struct agx_bo bo;
static uint8_t image[1 << 16];

static struct agx_bo *
code_alloc(struct agx_device *dev, size_t size, uint32_t *offset)
{
   CHECK(size <= sizeof(image));
   va.addr = 0x10000;
   bo.dev = dev;
   bo.va = &va;
   bo.size = size;
   bo._map = image;
   *offset = 0;
   return &bo;
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   static uint8_t code[64];

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      for (unsigned reads = 0; reads < 4; ++reads) {
         const bool bary = reads & 1, z = reads & 2;
         struct agx_device *dev = calloc(1, sizeof(*dev));
         struct agx_shader_part *part = calloc(1, sizeof(*part));
         struct agx_linked_shader *linked = calloc(1, sizeof(*linked));

         CHECK(dev && part && linked);
         dev->chip = chips[i];
         dev->params.num_clusters_total = 1;
         dev->params.num_cores_per_cluster = 1;
         dev->code_alloc = code_alloc;

         part->binary = code;
         part->info.stage = MESA_SHADER_FRAGMENT;
         part->info.main_size = sizeof(code);
         part->info.varyings.fs.nr_cf = 3;
         part->info.varyings.fs.nr_bindings = 2;
         part->info.varyings.fs.reads_z = z;
         part->info.varyings.fs.reads_barycentrics = bary;

         CHECK(agx_fast_link(linked, dev, true, part, NULL, NULL, 0, NULL));
         CHECK(linked->cf.reads_barycentrics == bary);
         CHECK(linked->cf.reads_z == z);
         CHECK(linked->osel.opaque[0] == (0x10000u | (z ? 0x200000u : 0) |
                                          (bary ? 0x400000u : 0)));
         free(linked);
         free(part);
         free(dev);
      }
   }

   printf("agx_fast_link: %u chips\n", (unsigned)ARRAY_SIZE(chips));
   return 0;
}
