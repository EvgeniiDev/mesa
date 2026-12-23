/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Native Metal mesh stage interface (version 2 link blobs). Keep in sync with
 * iSim's tests/metal/native/mesh.py mesh_varyings().
 */
#pragma once

#include "hk_shader.h"

#define ISIM_MESH_LINK_POINT_SIZE  1u
#define ISIM_MESH_LINK_LAYER       4u
#define ISIM_MESH_LINK_CLIP        16u
#define ISIM_MESH_LINK_BARY        0xfeu
#define ISIM_MESH_LINK_BARY_LINEAR 0xfdu
#define ISIM_MESH_LINK_COORD       0xfcu

/* Version 2 link blob (mesh.py mesh_varyings()): version, flags (1 point
 * size, 2 W, 4 layer/viewport word, 8 Z, 16 clip distances), UVS words, CF
 * registers, binding count, then bindings in CF order after W and Z as (physical slot or 0xFF for the rasterizer-generated primitive
 * coefficient, mode * 4 + width - 1). With the PPP mesh primitive address
 * that coefficient is the primitive's record word offset in its storage page
 * (agx_nir_gen1_mesh.c load_primitive_record()). The primitive address word
 * is an ordinary flat user word at its Apple UVS offset. Slots 0xFE and 0xFD
 * are the barycentric weights of vertices 0 and 1, over w and linear, and
 * 0xFC the point coordinate of a mesh function that writes a point size. The
 * size is the word after the user words, as in a vertex program
 * (isim_dynamic_link_v2()). With flag 16 a last byte counts the clip
 * distances, which are the last words. The layer/viewport word of flag 4
 * stands before them: the layer in the low half, the viewport in the high half,
 * either one zero without its output (iSim's meshlayer.py makes it of the
 * primitives' indices). */
static bool
isim_mesh_link(struct hk_shader *s, bool fs, const uint8_t *blob, size_t size)
{
   if (!s || !blob || size < 5 || blob[0] != 2 ||
       (blob[1] & ~(10u | ISIM_MESH_LINK_POINT_SIZE | ISIM_MESH_LINK_LAYER |
                    ISIM_MESH_LINK_CLIP)))
      return false;
   const bool w = blob[1] & 2, z = blob[1] & 8;
   const bool point = blob[1] & ISIM_MESH_LINK_POINT_SIZE;
   const bool layer = blob[1] & ISIM_MESH_LINK_LAYER;
   const bool clips = blob[1] & ISIM_MESH_LINK_CLIP;
   const unsigned words = blob[2], nr_cf = blob[3], count = blob[4];
   if (count > 36 || size != 5 + 2 * count + clips || words > 128 ||
       count + w + z > AGX_MAX_CF_BINDINGS)
      return false;
   const uint8_t *bindings = blob + 5;
   const unsigned clip = clips ? blob[size - 1] : 0;
   if (clips && (!clip || clip > 8))
      return false;
   uint64_t seen = 0;
   unsigned user = 0, slots = 0, primitive = 0, coord = 0, bary[2] = {0};
   for (unsigned i = 0; i < count; ++i) {
      const unsigned slot = bindings[2 * i], spec = bindings[2 * i + 1];
      if (slot == 0xff) {
         if (spec != 4 || primitive++)
            return false;
         continue;
      }
      if (slot == ISIM_MESH_LINK_BARY || slot == ISIM_MESH_LINK_BARY_LINEAR) {
         const bool linear = slot == ISIM_MESH_LINK_BARY_LINEAR;
         if (spec != (linear ? 9 : 1) || bary[linear]++)
            return false;
         continue;
      }
      if (slot == ISIM_MESH_LINK_COORD) {
         if (spec != 1 || !point || coord++)
            return false;
         continue;
      }
      if (slot >= 32 || (seen & BITFIELD64_BIT(slot)) || spec >= 12 ||
          (spec < 4 && !w))
         return false;
      seen |= BITFIELD64_BIT(slot);
      user += (spec & 3) + 1;
      ++slots;
   }
   if (seen != BITFIELD64_MASK(slots) || words != 4 + user + point + layer + clip ||
       nr_cf != w + z + primitive + 2 * (bary[0] + bary[1] + coord) + user)
      return false;

   if (fs) {
      struct agx_varyings_fs *cf = &s->b.info.varyings.fs;
      *cf = (struct agx_varyings_fs){0};
      unsigned n = 0, base = 0;
      if (w) {
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = VARYING_SLOT_POS, .offset = 3, .count = 1, .smooth = true,
         };
         base++;
      }
      if (z) {
         cf->reads_z = true;
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = VARYING_SLOT_POS, .cf_base = base, .offset = 2,
            .count = 1, .smooth = true,
         };
         base++;
      }
      uint64_t flat = 0, linear = 0;
      for (unsigned i = 0; i < count; ++i) {
         const unsigned spec = bindings[2 * i + 1];
         const unsigned mode = spec >> 2, width = (spec & 3) + 1;
         if (bindings[2 * i] == 0xff) {
            cf->bindings[n++] = (struct agx_cf_binding){
               .slot = VARYING_SLOT_PRIMITIVE_ID, .cf_base = base, .count = 1,
            };
            base++;
            continue;
         }
         if (bindings[2 * i] == ISIM_MESH_LINK_COORD) {
            cf->bindings[n++] = (struct agx_cf_binding){
               .slot = VARYING_SLOT_PNTC, .cf_base = base, .count = 2,
               .smooth = true,
            };
            base += 2;
            continue;
         }
         if (bindings[2 * i] >= ISIM_MESH_LINK_BARY_LINEAR) {
            const bool persp = bindings[2 * i] == ISIM_MESH_LINK_BARY;
            cf->bindings[n++] = (struct agx_cf_binding){
               .slot = persp ? AGX_BARYCENTRIC_PERSP_SLOT
                             : AGX_BARYCENTRIC_LINEAR_SLOT,
               .cf_base = base, .count = 2, .smooth = true,
               .perspective = persp, .barycentric = 1,
            };
            cf->reads_barycentrics = true;
            base += 2;
            continue;
         }
         const unsigned slot = VARYING_SLOT_VAR0 + bindings[2 * i];
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = slot, .cf_base = base, .count = width,
            .smooth = mode != 1, .perspective = mode == 0,
         };
         if (mode == 1)
            flat |= BITFIELD64_BIT(slot);
         else if (mode == 2)
            linear |= BITFIELD64_BIT(slot);
         base += width;
      }
      cf->nr_cf = nr_cf;
      cf->nr_bindings = n;
      s->info.fs.interp.flat = flat;
      s->info.fs.interp.linear = linear;
   } else {
      struct agx_unlinked_uvs_layout *uvs = &s->info.uvs;
      *uvs = (struct agx_unlinked_uvs_layout){0};
      uvs->components[VARYING_SLOT_POS] = 4;
      uvs->components[VARYING_SLOT_PSIZ] = point;
      for (unsigned i = 0; i < count; ++i) {
         if (bindings[2 * i] >= ISIM_MESH_LINK_COORD)
            continue;
         const unsigned slot = VARYING_SLOT_VAR0 + bindings[2 * i];
         uvs->components[slot] = (bindings[2 * i + 1] & 3) + 1;
         uvs->written |= BITFIELD64_BIT(slot);
      }
      s->b.info.outputs = VARYING_BIT_POS | uvs->written |
                          (point ? VARYING_BIT_PSIZ : 0) |
                          (layer ? VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT : 0) |
                          (clip ? VARYING_BIT_CLIP_DIST0 : 0) |
                          (clip > 4 ? VARYING_BIT_CLIP_DIST1 : 0);
      s->info.clip_distance_array_size = clip;
      uvs->size = words;
      uvs->user_size = user;
      uvs->group_offs[UVS_VARYINGS] = 4;
      uvs->group_offs[UVS_PSIZ] = 4 + user;
      uvs->group_offs[UVS_LAYER_VIEWPORT] = words - clip - layer;
      uvs->group_offs[UVS_CLIP_DIST] = words - clip;
      agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {
         cfg.point_size = point;
         cfg.viewport_target = cfg.render_target = layer;
      }
      uvs->osel.opaque[0] |= BITFIELD_MASK(clip);
      agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
         cfg.output_count_1 = cfg.output_count_2 = words;
      }
   }
   return true;
}
