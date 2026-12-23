/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

static inline bool
poly_heap_allocation_fits(uint32_t offset, uint32_t size,
                          uint32_t heap_size)
{
   return size <= heap_size && offset <= heap_size - size;
}

/* The cursor counts aligned units to leave room for in-flight reservations
 * after the first overflow. Only allocations at or above the large quantum
 * enter the admission counter, which counts their rounded-down demand.
 */
#define POLY_HEAP_UNIT_B 16u
#define POLY_HEAP_LARGE_QUANTUM (256u * 1024u / POLY_HEAP_UNIT_B)

static inline bool
poly_heap_size_units(uint64_t bytes, uint32_t capacity, uint32_t *units)
{
   if (bytes > UINT32_MAX)
      return false;

   *units = (bytes + POLY_HEAP_UNIT_B - 1) / POLY_HEAP_UNIT_B;
   return *units <= capacity;
}

/* Whether an allocation whose caller can do without it may take its place in
 * a heap of `capacity` units used up to `offset`. A quarter of the heap stays
 * free for the callers that can't (poly_heap_try_alloc_optional()).
 */
static inline bool
poly_heap_optional_fits(uint32_t offset, uint64_t bytes, uint32_t capacity)
{
   uint32_t units;
   return poly_heap_size_units(bytes, capacity, &units) &&
          poly_heap_allocation_fits(offset, units, capacity - capacity / 4);
}

/* The MiB of the smallest heap that has room for it. */
static inline uint32_t
poly_heap_optional_MiB(uint32_t offset, uint64_t bytes)
{
   const uint64_t units =
      offset + bytes / POLY_HEAP_UNIT_B + (bytes % POLY_HEAP_UNIT_B != 0);
   const uint64_t units_per_MiB = (1u << 20) / POLY_HEAP_UNIT_B / 4 * 3;
   const uint64_t MiB = units / units_per_MiB + (units % units_per_MiB != 0);
   return MiB < UINT32_MAX ? (uint32_t)MiB : UINT32_MAX;
}
