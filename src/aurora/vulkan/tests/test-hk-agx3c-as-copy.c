/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the copy of an AGX3C acceleration structure on the CPU.
 *
 * A launch does not grow with the memory of the structure past a limit, so each
 * thread copies a share of what the GPU finds there. Check that the shares of
 * all threads together copy all of a structure and write nothing else, from a
 * single thread to a launch in which most have nothing to do.
 */
#include "aurora/libagx/agx3c_as_metadata.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OBJECT_MAX  (512u * 1024u)
#define IMAGE_ALIGN LIBAGX_M5_AS_IMAGE_ALIGN
#define UNTOUCHED   0xa5
#define DEST_ID     0x1234u

/* What a structure keeps of itself, which a copy has to change. */
#define ADDRESS_WORD 18
#define ID_WORD      22

static uint32_t rng = 1;

static uint32_t
rnd(uint32_t bound)
{
   rng ^= rng << 13;
   rng ^= rng >> 17;
   rng ^= rng << 5;
   return rng % bound;
}

/* An object of size bytes at base, whose image starts padding bytes later. */
struct object {
   uint8_t *memory, *base;
   uint64_t size, padding;
};

static uint64_t *
image(const struct object *o)
{
   return (uint64_t *)(o->base + o->padding);
}

/* Place an object at some multiple of 256 bytes, as an application may. */
static void
place(struct object *o)
{
   const uint32_t start = 256 * rnd(IMAGE_ALIGN / 256);
   o->base = o->memory + start;
   o->padding = (IMAGE_ALIGN - start) % IMAGE_ALIGN;
   o->size = OBJECT_MAX - IMAGE_ALIGN - 16 * rnd(1024);
}

static void
check(const struct object *src, const struct object *dst, uint8_t *expected,
      uint64_t max_bytes, uint32_t max_threads)
{
   const uint64_t *words = image(src);
   const uint64_t bytes = agx3_as_bytes(image(src));
   const struct libagx_m5_as_metadata metadata =
      agx3_as_metadata(image(src), bytes);
   const uint64_t at = image(dst) - (uint64_t *)dst->memory;

   memset(expected, UNTOUCHED, OBJECT_MAX);
   memcpy(expected + at * 8, words, bytes + LIBAGX_M5_AS_METADATA_BYTES);
   memcpy(expected + (dst->base - dst->memory) + metadata.retained_offset,
          src->base + metadata.retained_offset, metadata.retained_bytes);
   if (words[9]) {
      uint64_t *copy = (uint64_t *)expected + at;
      copy[ADDRESS_WORD] = (uintptr_t)image(dst);
      ((uint32_t *)&copy[ID_WORD])[0] = DEST_ID;
   }

   memset(dst->memory, UNTOUCHED, OBJECT_MAX);
   const uint32_t threads = MIN2(DIV_ROUND_UP(max_bytes, 16), max_threads);
   const uint32_t first = rnd(threads);
   for (uint32_t t = 0; t < threads; ++t) {
      agx3_as_copy_share(image(dst), image(src), (uint64_t *)dst->base,
                         (uint64_t *)src->base, max_bytes, DEST_ID,
                         (first + t) % threads, threads);
   }
   assert(!memcmp(dst->memory, expected, OBJECT_MAX));
}

int
main(void)
{
   static const uint32_t max_threads[] = {1, 3, 128, 1000, 16384};
   struct object src = {0}, dst = {0};
   uint8_t *expected = aligned_alloc(IMAGE_ALIGN, OBJECT_MAX);
   unsigned checks = 0;

   src.memory = aligned_alloc(IMAGE_ALIGN, OBJECT_MAX);
   dst.memory = aligned_alloc(IMAGE_ALIGN, OBJECT_MAX);
   assert(expected && src.memory && dst.memory);

   for (unsigned i = 0; i < 128; ++i) {
      const bool empty = i % 16 == 0, retained = i & 1;
      for (uint32_t w = 0; w < OBJECT_MAX / 4; ++w)
         ((uint32_t *)src.memory)[w] = rnd(UINT32_MAX);
      place(&src);
      place(&dst);

      /* Often so small that the retained data is longer than the image. */
      uint64_t bytes = LIBAGX_M5_AS_EMPTY_IMAGE_BYTES;
      if (!empty)
         bytes += 64 * rnd(rnd(3) ? 3000 : 8);
      image(&src)[9] = empty ? 0 : bytes;
      struct libagx_m5_as_metadata metadata = {0};
      uint64_t end = src.padding + bytes + LIBAGX_M5_AS_METADATA_BYTES;
      if (retained) {
         metadata.retained_offset =
            ALIGN_POT(end + IMAGE_ALIGN, 8) + 8 * rnd(99);
         metadata.retained_bytes = 8 * (1 + rnd(20000));
         end = metadata.retained_offset + metadata.retained_bytes;
      }
      memcpy(image(&src) + bytes / 8, &metadata, sizeof(metadata));
      assert(end <= src.size && end <= dst.size);

      /* Launch for the smaller object, which may hold no more than this. */
      const uint64_t least = MAX2(end - src.padding,
                                  bytes + LIBAGX_M5_AS_METADATA_BYTES);
      const uint64_t bounds[] = {
         MAX2(least, metadata.retained_bytes),
         MIN2(src.size - src.padding, dst.size),
      };
      for (unsigned t = 0; t < ARRAY_SIZE(max_threads); ++t) {
         for (unsigned b = 0; b < ARRAY_SIZE(bounds); ++b) {
            check(&src, &dst, expected, bounds[b], max_threads[t]);
            checks++;
         }
      }
   }

   /* A structure that was never built says anything about its size. The launch
    * still ends, and stays below the bound. */
   place(&src);
   place(&dst);
   image(&src)[9] = OBJECT_MAX / 2;
   const struct libagx_m5_as_metadata none = {0};
   memcpy(image(&src) + OBJECT_MAX / 16, &none, sizeof(none));
   memset(dst.memory, UNTOUCHED, OBJECT_MAX);
   for (uint32_t t = 0; t < 7; ++t) {
      agx3_as_copy_share(image(&dst), image(&src), (uint64_t *)dst.base,
                         (uint64_t *)src.base, 4096, DEST_ID, t, 7);
   }
   for (const uint8_t *p = (uint8_t *)image(&dst) + 4096;
        p < dst.memory + OBJECT_MAX; ++p)
      assert(*p == UNTOUCHED);

   free(src.memory);
   free(dst.memory);
   free(expected);
   printf("hk_agx3c_as_copy: ok (%u copies)\n", checks);
   return 0;
}
