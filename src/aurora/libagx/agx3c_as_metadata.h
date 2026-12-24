/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef LIBAGX_AGX3C_AS_METADATA_H
#define LIBAGX_AGX3C_AS_METADATA_H

#ifndef VULKAN
#include "compiler/libcl/libcl.h"
#endif

#define LIBAGX_M5_AS_EMPTY_IMAGE_BYTES 192u
#define LIBAGX_M5_AS_METADATA_BYTES    16u

/* Driver metadata immediately after the native image. The retained span
 * starts after the reserved native image and metadata, at an 8-byte-aligned
 * offset from the Vulkan AS base. A zero length means no retained IR/plan.
 */
struct libagx_m5_as_metadata {
   uint64_t retained_offset;
   uint64_t retained_bytes;
};

/* An image starts at its structure's Vulkan address rounded up to this
 * alignment. Applications reference a bottom-level structure by the Vulkan
 * address, which may be only 256-byte aligned.
 */
#define LIBAGX_M5_AS_IMAGE_ALIGN 1024u
/* The mask must be 64-bit: `ul` is only 32-bit in a 32-bit C build (the FEX
 * guest driver), where it would clear the top half of the address. GLSL and
 * OpenCL C have a 64-bit `ul` and no 32-bit long.
 */
#if defined(__SIZEOF_LONG__) && __SIZEOF_LONG__ < 8
#define LIBAGX_M5_AS_IMAGE_MASK (LIBAGX_M5_AS_IMAGE_ALIGN - 1ull)
#else
#define LIBAGX_M5_AS_IMAGE_MASK (LIBAGX_M5_AS_IMAGE_ALIGN - 1ul)
#endif
#define LIBAGX_M5_AS_IMAGE_ADDRESS(reference)                                  \
   (((reference) + LIBAGX_M5_AS_IMAGE_MASK) & ~LIBAGX_M5_AS_IMAGE_MASK)

/* Word 11 of an instance record is the bottom-level image that traversal
 * enters. Word 13 is the byte offset from the record to its 64-byte transform
 * entry: the object-to-world matrix, the SBT word at 48 and, at 56, the
 * application's reference, which serialization reports as the instance's
 * bottom-level handle.
 */
#define LIBAGX_M5_AS_INSTANCE_IMAGE_WORD     11u
#define LIBAGX_M5_AS_INSTANCE_TRANSFORM_WORD 13u
#define LIBAGX_M5_AS_TRANSFORM_REFERENCE_B   56u

/* A native node starts with eight 64-bit words, one per child. This reads back
 * what root_word() in bvh/agx3c_legacy_leaf.comp packs. The low halves hold
 * the grid that child bounds are quantized to: power-of-two step exponents in
 * words 0 and 4 and the upper half of each binary32 base in words 1 to 3. Word
 * 7 holds the child count, whose place depends on the kind of node. GEN1 nodes
 * (root_word() in bvh/agx3_node.h) hold all of these in the same places.
 */
#define LIBAGX_M5_NODE_EXPONENT_X(word0) (((word0) >> 8) & 255u)
#define LIBAGX_M5_NODE_EXPONENT_Y(word4) (((word4) >> 8) & 255u)
#define LIBAGX_M5_NODE_EXPONENT_Z(word4) ((word4) & 255u)
#define LIBAGX_M5_NODE_CHILD_COUNT(word7)                                      \
   (((word7) & 0x1f00u) == 0x1f00u                                             \
       ? (((word7) & 255u) == 0u ? 8u : (word7) & 255u)                        \
       : (((word7) & 0x3fu) == 0x3fu ? 8u : ((word7) & 0x3fu) >> 3))
#define LIBAGX_M5_NODE_LO_X(hi)     (((hi) >> 25) & 127u)
#define LIBAGX_M5_NODE_LO_Y(hi)     (((hi) >> 18) & 127u)
#define LIBAGX_M5_NODE_LO_Z(hi)     (((hi) >> 11) & 127u)
#define LIBAGX_M5_NODE_HI_X(hi)     (((hi) >> 4) & 127u)
#define LIBAGX_M5_NODE_HI_Y(lo, hi) ((((hi) & 15u) << 3) | ((lo) >> 29))
#define LIBAGX_M5_NODE_HI_Z(lo)     (((lo) >> 22) & 127u)

#ifndef VULKAN
static inline GLOBAL uint64_t *
libagx_m5_as_instance_reference(GLOBAL uint64_t *record)
{
   return (GLOBAL uint64_t *)((GLOBAL uint8_t *)record +
                              record[LIBAGX_M5_AS_INSTANCE_TRANSFORM_WORD] +
                              LIBAGX_M5_AS_TRANSFORM_REFERENCE_B);
}

/* Points an instance at the bottom-level structure the application
 * references. Returns its image address, which keys the structure's ID.
 */
static inline uint64_t
libagx_m5_as_relink_instance(GLOBAL uint64_t *record, uint64_t reference)
{
   uint64_t image = LIBAGX_M5_AS_IMAGE_ADDRESS(reference);
   *libagx_m5_as_instance_reference(record) = reference;
   record[LIBAGX_M5_AS_INSTANCE_IMAGE_WORD] = image;
   return image;
}

static inline uint64_t
agx3_as_bytes(GLOBAL uint64_t *image)
{
   return image[9] ? image[9] : LIBAGX_M5_AS_EMPTY_IMAGE_BYTES;
}

static inline struct libagx_m5_as_metadata
agx3_as_metadata(GLOBAL uint64_t *image, uint64_t image_bytes)
{
   return *(GLOBAL struct libagx_m5_as_metadata *)(image + image_bytes / 8);
}

static inline void
agx3_as_copy_words(GLOBAL uint64_t *dst, GLOBAL uint64_t *src, uint32_t chunk,
                   uint64_t bytes, uint32_t dst_id, bool relocate)
{
   uint64_t first = (uint64_t)chunk * 2;
   for (uint64_t w = first; w < first + 2; ++w) {
      if (w * 8 >= bytes)
         return;
      uint64_t value = src[w];
      if (relocate && w == 18)
         value = (uint64_t)(uintptr_t)dst;
      else if (relocate && w == 22)
         value = (value & ~(uint64_t)UINT32_MAX) | dst_id;
      dst[w] = value;
   }
}

/* Copies every threads-th 16-byte chunk of a structure, starting with chunk
 * thread. Only the GPU knows how much of its memory a structure takes up, up to
 * max_bytes. With the shares of a launch that does not depend on it, a copy
 * needs no launch before it to find the size, and no wait for one.
 */
static inline void
agx3_as_copy_share(GLOBAL uint64_t *dst, GLOBAL uint64_t *src,
                   GLOBAL uint64_t *dst_base, GLOBAL uint64_t *src_base,
                   uint64_t max_bytes, uint32_t dst_id, uint32_t thread,
                   uint32_t threads)
{
   uint64_t bytes = agx3_as_bytes(src);
   struct libagx_m5_as_metadata metadata = agx3_as_metadata(src, bytes);
   uint64_t offset = metadata.retained_offset / 8;
   bool relocate = src[9] != 0;
   bytes += LIBAGX_M5_AS_METADATA_BYTES;
   uint64_t span = MIN2(MAX2(bytes, metadata.retained_bytes), max_bytes);

   for (uint64_t i = thread; i * 16 < span; i += threads) {
      agx3_as_copy_words(dst, src, i, bytes, dst_id, relocate);
      agx3_as_copy_words(dst_base + offset, src_base + offset, i,
                         metadata.retained_bytes, 0, false);
   }
}
#endif

#endif
