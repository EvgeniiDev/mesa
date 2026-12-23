/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "../poly_heap_math.h"

int
main(void)
{
   assert(poly_heap_allocation_fits(0, 64, 64));
   assert(poly_heap_allocation_fits(48, 16, 64));
   assert(!poly_heap_allocation_fits(49, 16, 64));
   assert(!poly_heap_allocation_fits(0, 65, 64));

   /* Validate each atomic allocation from its returned offset. A later
    * allocation may advance the shared bottom without invalidating an
    * earlier exact-fit result. */
   assert(poly_heap_allocation_fits(0, 32, 64));
   assert(poly_heap_allocation_fits(32, 32, 64));

   uint32_t units;
   assert(poly_heap_size_units(0, 0, &units) && units == 0);
   assert(poly_heap_size_units(47, 3, &units) && units == 3);
   assert(!poly_heap_size_units(49, 3, &units));
   assert(!poly_heap_size_units(UINT64_MAX, 4, &units));

   uint32_t max_units = UINT32_MAX / POLY_HEAP_UNIT_B;
   assert(!poly_heap_size_units(UINT32_MAX, max_units, &units));
   assert(poly_heap_size_units(UINT32_MAX - 15, max_units, &units));
   assert(units == max_units);

   assert(poly_heap_allocation_fits(max_units, 0, max_units));
   assert(!poly_heap_allocation_fits(max_units + 1, 0, max_units));
   assert(!poly_heap_allocation_fits(max_units, 1, max_units));

   /* An optional allocation leaves a quarter of the heap free, and the size it
    * asks for is the smallest that has room for it. */
   assert(poly_heap_optional_fits(0, 48 * POLY_HEAP_UNIT_B, 64));
   assert(!poly_heap_optional_fits(0, 48 * POLY_HEAP_UNIT_B + 1, 64));
   assert(poly_heap_optional_fits(47, 1, 64));
   assert(!poly_heap_optional_fits(48, 1, 64));
   assert(!poly_heap_optional_fits(65, 0, 64));
   assert(!poly_heap_optional_fits(0, UINT64_MAX, max_units));

   const uint32_t MiB_units = (1u << 20) / POLY_HEAP_UNIT_B;
   const uint32_t offsets[] = {0, 1, 48, 5000, 98304 * 48, 98304 * 64 + 1};
   const uint64_t sizes[] = {1, 16, 17, 786432, 786433, 5000 * 272,
                             8192ull * 16400, 1ull << 30};
   for (unsigned o = 0; o < sizeof(offsets) / sizeof(offsets[0]); ++o) {
      for (unsigned s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
         const uint32_t MiB = poly_heap_optional_MiB(offsets[o], sizes[s]);
         assert(MiB >= 1 && MiB < 2048);
         assert(poly_heap_optional_fits(offsets[o], sizes[s], MiB * MiB_units));
         assert(!poly_heap_optional_fits(offsets[o], sizes[s],
                                         (MiB - 1) * MiB_units));
      }
   }
   /* 8,192 workgroups with 16 KiB of payload each, on an empty heap. */
   assert(poly_heap_optional_MiB(0, 8192ull * 16400) == 171);
   /* No size wraps: the largest task grid with the largest entry, and more. */
   assert(poly_heap_optional_MiB(0, (uint64_t)(1u << 22) * 16400) == 87467);
   assert(poly_heap_optional_MiB(UINT32_MAX, UINT64_MAX) == UINT32_MAX);

   puts("poly_heap_math_tests: PASS");
   return 0;
}
