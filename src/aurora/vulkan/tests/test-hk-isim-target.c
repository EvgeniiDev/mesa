/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A device takes the shaders of one target of Apple's compiler. The chips of
 * a target share its instruction encoding, or its code could not run on them.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/macros.h"
#include "hk_isim_target.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

int
main(void)
{
   static const struct {
      const char *name;
      enum agx_isa_encoding encoding;
      enum agx_chip chips[2];
      unsigned count;
   } targets[] = {
      {"g15g", AGX_ISA_ENCODING_AGX3B, {AGX_CHIP_G15G}, 1},
      {"g15s", AGX_ISA_ENCODING_AGX3B, {AGX_CHIP_G15S, AGX_CHIP_G15C}, 2},
      {"g16g", AGX_ISA_ENCODING_AGX3B, {AGX_CHIP_G16G}, 1},
      {"g17p", AGX_ISA_ENCODING_AGX3B, {AGX_CHIP_G17P}, 1},
      {"g17g", AGX_ISA_ENCODING_AGX3C, {AGX_CHIP_G17G}, 1},
      {"g17s", AGX_ISA_ENCODING_AGX3C, {AGX_CHIP_G17S, AGX_CHIP_G17C}, 2},
   };
   unsigned named = 0;

   for (unsigned t = 0; t < ARRAY_SIZE(targets); t++) {
      for (unsigned c = 0; c < targets[t].count; c++) {
         const enum agx_chip chip = targets[t].chips[c];

         CHECK(isim_target(chip) && !strcmp(isim_target(chip), targets[t].name));
         CHECK(agx_chip_isa_encoding(chip) == targets[t].encoding);
         named++;
      }
   }

   /* No other chip takes a shader. */
   for (unsigned chip = 0; chip <= AGX_CHIP_UNKNOWN; chip++)
      named -= isim_target(chip) != NULL;
   CHECK(!named);

   printf("hk_isim_target: %u targets\n", (unsigned)ARRAY_SIZE(targets));
   return 0;
}
