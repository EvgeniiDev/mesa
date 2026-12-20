/* SPDX-License-Identifier: MIT */
#pragma once

#include "aurora/compiler/agx3_graphics_program.h"
#include "hk_agx3b_patch.h"

/* Diagnostic only. No entry owns a published program address, borrowed
 * pointer, or reference to a command buffer, device or shader. */
enum hk_m5_shadow_role {
   HK_M5_SHADOW_MESH,
   HK_M5_SHADOW_OBJECT,
   HK_M5_SHADOW_TASK,
   HK_M5_SHADOW_ROLES,
};

struct hk_m5_shadow_entry {
   enum agx_chip chip;
   unsigned clusters;
   uint64_t shader_va;
   uint32_t binary_size, scratch_size, compiler_d, shared_size;
   uint16_t nr_gprs;
   uint16_t start[HK_G17P_PATCH_MAX_RANGES];
   uint16_t size[HK_G17P_PATCH_MAX_RANGES];
   struct hk_g17p_patch_plan plan;
   struct agx3_g17p_graphics_program program; /* Zero length means empty. */
};

struct hk_m5_shadow_stats {
   uint64_t calls, misses, exact, moved, rejected, bad_length, bad_bytes;
   uint64_t chunks, hit_chunks, bytes, hit_bytes;
};

struct hk_m5_mesh_shadow {
   struct {
      struct hk_m5_shadow_entry entries[4];
      unsigned next;
      struct hk_m5_shadow_stats stats;
   } role[HK_M5_SHADOW_ROLES];
   struct agx3_g17p_graphics_program_template scratch;
   unsigned worker;
};

static inline bool
hk_m5_shadow_matches(const struct hk_m5_shadow_entry *e, enum agx_chip chip,
                     const struct agx3_g17p_graphics_program_desc *d)
{
   if (!e->program.length || e->chip != chip || e->clusters != d->usc_clusters ||
       e->shader_va != d->shader_va || e->binary_size != d->shader_binary_size ||
       e->scratch_size != d->scratch_size || e->nr_gprs != d->nr_gprs ||
       e->compiler_d != d->compiler_d ||
       e->shared_size != d->threadgroup_memory_size_B ||
       e->plan.range_count != d->uniform_range_count)
      return false;

   for (unsigned i = 0; i < d->uniform_range_count; ++i) {
      if (e->start[i] != d->uniform_ranges[i].start_halfs ||
          e->size[i] != d->uniform_ranges[i].size_halfs)
         return false;
   }

   return hk_g17p_patch_plan_fits(&e->plan, d->uniform_ranges);
}

/* Called only after successful stock generation. All writes are confined to
 * the diagnostic cache. Compare against the real VA and ordinary encoding,
 * including the original scheduler's sharing and short LDIMMs. */
static inline void
hk_m5_shadow_compare(struct hk_m5_mesh_shadow *cache, enum hk_m5_shadow_role role,
                     enum agx_chip chip,
                     const struct agx3_g17p_graphics_program_desc *d, size_t bound,
                     const struct agx3_g17p_graphics_program *stock)
{
   struct hk_m5_shadow_stats *stats = &cache->role[role].stats;
   const struct agx3_ioto_uniform_range *ranges = d->uniform_ranges;
   const size_t count = d->uniform_range_count;
   stats->calls++;
   if (count > HK_G17P_PATCH_MAX_RANGES || (count && !ranges) ||
       !d->compiler_d_valid || d->fragment ||
       d->writes_sample_mask || d->colour_classes || d->preloaded_root ||
       d->patchable || d->constant_program.code_size || d->cprog_inputs ||
       d->preshader || !stock->length || stock->length > bound ||
       stock->length > sizeof(stock->bytes)) {
      stats->rejected++;
      return;
   }

   unsigned chunks = 0;
   for (unsigned i = 0; i < count; ++i)
      chunks += DIV_ROUND_UP(ranges[i].size_halfs, 8);

   stats->bytes += stock->length;
   stats->chunks += chunks;

   struct hk_m5_shadow_entry *entries = cache->role[role].entries;
   const unsigned capacity = ARRAY_SIZE(cache->role[role].entries);
   struct hk_m5_shadow_entry *entry = NULL;
   for (unsigned i = 0; i < capacity; ++i) {
      if (hk_m5_shadow_matches(&entries[i], chip, d)) {
         entry = &entries[i];
         break;
      }
   }

   struct agx3_g17p_graphics_program_template *tmp = &cache->scratch;
   struct agx3_g17p_graphics_program *candidate = &tmp->program;
   if (!entry) {
      if (!agx3_g17g_mesh_program_template_generate(
             chip, d, role != HK_M5_SHADOW_MESH, tmp)) {
         stats->rejected++;
         return;
      }
   } else {
      candidate->length = entry->program.length;
      if (candidate->length == stock->length) {
         memcpy(candidate->bytes, entry->program.bytes, candidate->length);
         hk_g17p_patch_plan_apply(&entry->plan, ranges, candidate->bytes);
      }
   }

   if (candidate->length != stock->length ||
       memcmp(candidate->bytes, stock->bytes, stock->length)) {
      if (candidate->length != stock->length)
         stats->bad_length++;
      else
         stats->bad_bytes++;
      if (entry)
         entry->program.length = 0;
      return;
   }

   if (entry) {
      bool moved = false;
      for (unsigned i = 0; i < count; ++i)
         moved |= entry->plan.address[i] != ranges[i].address;
      if (moved)
         stats->moved++;
      else
         stats->exact++;
      stats->hit_chunks += chunks;
      stats->hit_bytes += stock->length;
      return;
   }

   entry = &entries[cache->role[role].next % capacity];
   entry->program.length = 0;
   if (!hk_g17p_patch_plan_init(&entry->plan, ranges, count, tmp->relocations,
                                tmp->relocation_count, candidate->length, false)) {
      stats->rejected++;
      return;
   }

   entry->chip = chip;
   entry->clusters = d->usc_clusters;
   entry->shader_va = d->shader_va;
   entry->binary_size = d->shader_binary_size;
   entry->scratch_size = d->scratch_size;
   entry->nr_gprs = d->nr_gprs;
   entry->compiler_d = d->compiler_d;
   entry->shared_size = d->threadgroup_memory_size_B;
   for (unsigned i = 0; i < count; ++i) {
      entry->start[i] = ranges[i].start_halfs;
      entry->size[i] = ranges[i].size_halfs;
   }
   memcpy(entry->program.bytes, candidate->bytes, candidate->length);
   entry->program.length = candidate->length;
   cache->role[role].next++;
   stats->misses++;
}
