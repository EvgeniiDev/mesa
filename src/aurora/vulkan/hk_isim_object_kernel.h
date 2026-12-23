/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * An Apple object function that runs as a compute kernel: the gen1 form of an
 * object pipeline's OBJ1 section (hk_isim_mesh.h, iSim's
 * tests/metal/native/meshobject.py).
 *
 * Borealis runs a gen1 task stage as a kernel ahead of the render
 * (hk_draw_mesh_sw_task()): each task workgroup writes its mesh grid and its
 * payload to its entry of a task record (struct libagx_task_record), and the
 * mesh shader's own object launches the children of every entry
 * (hk_build_task_mesh_object()). The worker rewrites the object function to
 * be such a kernel, and the mesh function to find its entry from the launch
 * as hk_g17p_mesh_task_record() does. So the kernel is a MESA_SHADER_TASK
 * stage whose program is a compute one, as Borealis' own, with an ISC1 recipe
 * whose buffers are the draw's: vertex bindings, and the task record.
 *
 * The recipe region of the section is ISIM_OBJECT_KERNEL_MAGIC, the u32 bytes
 * of the ISC1 recipe, the recipe, a byte per buffer of it (a vertex binding,
 * or ISIM_OBJECT_RECORD) and a u32 offset per threadgroup memory argument,
 * which the runtime writes. The section's payload word is the entry's size.
 *
 * Textures and samplers come from argument buffers alone: the kernel reads the
 * Metal heaps of the draw's set 1, as any kernel does those of its dispatch's
 * (hk_isim_compute_ranges()). A draw pushes nothing for it, so it has none
 * bound to a slot.
 */
#pragma once

#include "aurora/lib/agx_nir_lower_vbo.h"
#include "hk_isim_compute.h"

#define ISIM_OBJECT_KERNEL_MAGIC "OBS1"

static bool
isim_object_is_kernel(const uint8_t *recipe, uint32_t size)
{
   return size >= 8 && !memcmp(recipe, ISIM_OBJECT_KERNEL_MAGIC, 4);
}

/* Whether c needs only what a draw gives an object function's kernel: its
 * buffers, threadgroup memory of total bytes, literals, grid words and the
 * Metal heaps, which it doesn't write. The heap of samplers holds its constant
 * ones too. */
static bool
isim_object_kernel_takes(const struct isim_compute *c, uint32_t total)
{
   unsigned records = 0;
   for (unsigned i = 0; i < c->nbuf; i++) {
      records += c->binding[i] == ISIM_OBJECT_RECORD;
      if ((c->binding[i] != ISIM_OBJECT_RECORD && c->binding[i] >= AGX_MAX_VBUFS) ||
          c->buffers[i].access & (ISIM_CS_ACCESS_TENSOR | ISIM_CS_ACCESS_STRIDE))
         return false;
   }
   if (records != 1 || c->ntex || c->nsmp || c->nfunc || c->ntables ||
       c->flags & ~(ISIM_CS_FLAG_WRITES | ISIM_CS_FLAG_READS_IMAGES))
      return false;
   bool samplers = false;
   for (unsigned i = 0; i < c->nptr; i++) {
      const uint8_t source = c->pointers[i].source;
      samplers |= source == ISIM_CS_HEAP_SAMPLERS;
      if (!isim_cs_buffer(c, source) && source != ISIM_CS_GRID_A &&
          source != ISIM_CS_GRID_B && source != ISIM_CS_DIVIDE &&
          source != ISIM_CS_HEAP_TEXTURES && source != ISIM_CS_HEAP_INFO &&
          source != ISIM_CS_HEAP_SAMPLERS)
         return false;
   }
   if (c->nword && !samplers)
      return false;
   for (unsigned i = 0; i < c->nrange; i++) {
      if (c->ranges[i].kind == ISIM_CS_RANGE_LOAD &&
          !isim_cs_buffer(c, c->ranges[i].source) &&
          c->ranges[i].source != ISIM_CS_GRID_A &&
          c->ranges[i].source != ISIM_CS_GRID_B)
         return false;
   }
   const uint32_t own = ALIGN_POT(c->shared, 16);
   for (unsigned i = 0; i < c->ntg; i++) {
      const uint32_t offset = c->tg_offset[c->threadgroups[i]];
      if (offset & 15 || offset < own || offset > total)
         return false;
   }
   return own <= total;
}

/* The recipe region of a section with total bytes of threadgroup memory. The
 * caller frees c->literals, also on failure. */
static bool
isim_object_kernel_decode(enum agx_chip chip, const uint8_t *recipe, uint32_t size,
                          uint32_t total, struct isim_compute *c)
{
   uint32_t n;
   if (!isim_object_is_kernel(recipe, size))
      return false;
   memcpy(&n, recipe + 4, 4);
   if (n > size - 8 || !isim_decode_compute(chip, recipe + 8, n, c) ||
       size - 8 - n != c->nbuf + 4u * c->ntg)
      return false;
   const uint8_t *tail = recipe + 8 + n;
   c->object = true;
   memcpy(c->binding, tail, c->nbuf);
   for (unsigned i = 0; i < c->ntg; i++)
      memcpy(&c->tg_offset[c->threadgroups[i]], tail + c->nbuf + 4 * i, 4);
   c->shared_total = total;
   return isim_object_kernel_takes(c, total);
}

#ifndef HK_ISIM_COMPUTE_DECODE_ONLY /* tests/test-hk-isim-object-kernel.c */
/* The task stage of a gen1 object pipeline. threads is the draw's
 * threadsPerObjectThreadgroup, digest the image's own hash and key the
 * stage's identity. */
static VkResult
isim_object_kernel_stage(struct hk_device *dev, struct hk_api_shader *obj,
                         const uint8_t *recipe, const struct isim_object *o,
                         const uint32_t threads[3], const void *text,
                         const uint8_t *digest, const uint8_t *key)
{
   const enum agx_chip chip = dev->dev.chip;
   struct hk_shader *s = &obj->variants[0];
   const uint64_t total = (uint64_t)threads[0] * threads[1] * threads[2];
   VkResult result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   struct isim_compute *c = calloc(1, sizeof(*c));
   if (!c)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!isim_object_kernel_decode(chip, recipe, o->recipe, o->shared, c) ||
       c->size != o->image || memcmp(digest, c->digest, sizeof(c->digest)) ||
       o->payload % 16) {
      mesa_loge("isim: object kernel refused: its recipe does not decode, or asks for "
                "what a draw does not give it");
      goto out;
   }
   if (!total || total > MIN2(o->threads, c->max_threads) || threads[0] > 1024 ||
       threads[1] > 1024 || threads[2] > 1024) {
      mesa_loge("isim: object kernel refused: %ux%ux%u threads per threadgroup, of the "
                "%u it takes", threads[0], threads[1], threads[2],
                MIN2(o->threads, (unsigned)c->max_threads));
      goto out;
   }
   s->b.binary = malloc(c->size);
   if (!s->b.binary) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto out;
   }
   memcpy(s->b.binary, text, c->size);
   s->code_ptr = s->b.binary;
   s->code_size = c->size;
   isim_compute_info(c, threads, o->shared, &s->b.info);
   s->info.stage = MESA_SHADER_TASK;
   s->info.isim_monolithic = true;
   s->info.reads_external_memory = true;
   s->info.writes_external_memory = true;
   for (unsigned i = 0; i < c->nptr; i++) {
      s->info.reads_images |= c->pointers[i].source == ISIM_CS_HEAP_TEXTURES;
      s->info.reads_texel_buffers |= c->pointers[i].source == ISIM_CS_HEAP_INFO;
   }
   s->info.agx3_root_reads = HK_ROOT_READS_ADDRESS;
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->info.mesh.payload_size_B = o->payload;
   for (unsigned k = 0; k < 3; ++k)
      s->info.mesh.local_size[k] = threads[k];
   result = isim_compute_preamble(dev, c, s);
   if (result != VK_SUCCESS)
      goto out;
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, key, sizeof(blake3_hash));
   s->info.isim_compute = isim_register_compute(c);
   if (!s->info.isim_compute) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto out;
   }
   result = hk_init_link_ht(s, MESA_SHADER_TASK);
   if (result == VK_SUCCESS)
      result = hk_upload_shader(dev, s);
   s->compiled = result == VK_SUCCESS && s->only_linked;
   if (result == VK_SUCCESS && !s->compiled)
      result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
out:
   free(c->literals);
   free(c);
   return result;
}
#endif
