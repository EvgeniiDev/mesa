/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "aurora/compiler/agx3_rt_gen1_entry.h"
#include "hk_isim_compute_abi.h"
#include "util/macros.h"
#include <string.h>

/* Apple's intersection table: 128-byte blocks of eight 16-byte entries
 * {program address, control}. GEN1 and RIA3 both launch a triangle leaf from
 * blocks 1..8 and a bounding-box leaf from blocks 65..72
 * (tests/metal/native/rt_layout.md "Linked intersection functions"). */
#define HK_ISIM_IFT_BYTES 0x4000u
#define HK_ISIM_IFT_CLASS_ENTRIES 64u

/* Launch `program` from every entry of the class that launches one. The
 * controls stay: they are the runtime's own for that class. Returns how many
 * entries it replaced. */
static inline unsigned
hk_isim_ift_launch(uint8_t table[HK_ISIM_IFT_BYTES], bool triangles, uint64_t program)
{
   uint8_t *entry = table + (triangles ? 1 : 65) * 128;
   unsigned count = 0;
   for (unsigned i = 0; i < HK_ISIM_IFT_CLASS_ENTRIES; i++, entry += 16) {
      uint64_t old;
      memcpy(&old, entry, sizeof(old));
      if (old) {
         memcpy(entry, &program, sizeof(program));
         count++;
      }
   }
   return count;
}

/* A linked leaf's GEN1 program: the entry, then the 64-byte constant program
 * it branches to, as the runtime pairs its own (agx3_rt_gen1_entry.h). */
#define HK_ISIM_GEN1_LEAF_BYTES (AGX3_RT_GEN1_ENTRY_MAX_SIZE + 128u)

/* The leaf's uniforms from u0: the SCS address of the per-ray state, which
 * the entry reads where Apple's kernel left it (0x6050) as the runtime's
 * entries do, the leaf's buffer addresses, read from `buffers` (the bound
 * table's 31 buffer words), and its literals at `literals`. */
static inline bool
hk_isim_gen1_leaf_program(const struct isim_intersection_leaf *leaf, uint64_t program,
                          uint64_t shader, uint64_t buffers, uint64_t literals,
                          uint8_t out[HK_ISIM_GEN1_LEAF_BYTES], size_t *length)
{
   const unsigned dwords = leaf->literal_bytes / 4;
   const unsigned first = 24 + 8 * DIV_ROUND_UP(dwords, 4);
   struct agx3_rt_gen1_uniform uniforms[AGX3_RT_GEN1_ENTRY_MAX_UNIFORMS];
   struct agx3_rt_gen1_pointer pointers[AGX3_RT_GEN1_ENTRY_MAX_POINTERS];
   if (leaf->nbuf > ARRAY_SIZE(pointers) || !dwords ||
       2 + 2 * leaf->nbuf + dwords > ARRAY_SIZE(uniforms) || (program & 63) || !buffers)
      return false;

   unsigned n = 0;
   for (unsigned i = 0; i < 2; i++, n++)
      uniforms[n] = (struct agx3_rt_gen1_uniform){2 * n, 20 + 2 * i};
   for (unsigned i = 0; i < 2 * leaf->nbuf; i++, n++)
      uniforms[n] = (struct agx3_rt_gen1_uniform){2 * n, first + 2 * i};
   for (unsigned i = 0; i < dwords; i++, n++)
      uniforms[n] = (struct agx3_rt_gen1_uniform){2 * n, 24 + 2 * i};
   for (unsigned i = 0; i < leaf->nbuf; i++) {
      pointers[i] = (struct agx3_rt_gen1_pointer){
         .va = buffers + 8 * leaf->buffers[i], .register_half = first + 4 * i,
      };
   }
   struct agx3_rt_gen1_entry_desc desc = {
      .constants_va = literals, .shader_va = shader,
      .uniforms = uniforms, .uniform_count = n, .constant_dwords = dwords,
      .fetch_span = 3, .leaf = true, .pointers = pointers, .pointer_count = leaf->nbuf,
   };
   /* The entry's size does not depend on the branch target. */
   size_t used;
   desc.branch_va = program + 64;
   if (!agx3_rt_gen1_entry_generate(&desc, out, &used))
      return false;
   const size_t at = ALIGN_POT(used, 64);
   desc.branch_va = program + at;
   size_t again;
   if (at + 64 > HK_ISIM_GEN1_LEAF_BYTES ||
       !agx3_rt_gen1_entry_generate(&desc, out, &again) || again != used)
      return false;
   memset(out + used, 0, at - used);
   static const uint8_t end[4] = {0x0e, 0, 0, 0};
   memcpy(out + at, end, sizeof(end));
   for (unsigned i = 2; i < 32; i++) {
      out[at + 2 * i] = 0x06;
      out[at + 2 * i + 1] = 0;
   }
   *length = at + 64;
   return true;
}
