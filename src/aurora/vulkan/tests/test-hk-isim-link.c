/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of the coefficient bindings of imported fragments: the linkage
 * blobs of vertex and fragment pairs (hk_isim_dynamic_link.h) and of mesh
 * pairs (hk_isim_mesh_link.h) with the rasterizer's barycentric weights, which
 * Apple's compiler reads as two coefficients over w or linear, and with the
 * depth behind the varyings that a fragment reads before it discards. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_isim_dynamic_link.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

static struct hk_shader s;

#define LINK(link, fs, ...) \
   (memset(&s, 0, sizeof(s)), \
    link(&s, fs, (const uint8_t[]){__VA_ARGS__}, \
         sizeof((const uint8_t[]){__VA_ARGS__})))

static void
check_weights(unsigned i, unsigned base, bool perspective)
{
   const struct agx_varyings_fs *cf = &s.b.info.varyings.fs;
   const struct agx_cf_binding *b = &cf->bindings[i];

   CHECK(i < cf->nr_bindings && cf->reads_barycentrics);
   CHECK(b->barycentric && b->smooth && !b->explicit_vertex);
   CHECK(b->perspective == perspective);
   CHECK(b->slot == (perspective ? AGX_BARYCENTRIC_PERSP_SLOT
                                 : AGX_BARYCENTRIC_LINEAR_SLOT));
   CHECK(b->cf_base == base && b->count == 2 && b->offset == 0);
}

int
main(void)
{
   const struct agx_varyings_fs *cf = &s.b.info.varyings.fs;

   /* No varyings, the weights over w alone: Apple's code reads no 1/W. */
   CHECK(LINK(isim_dynamic_link, true, 2, 0, 4, 2, 0, 0, 1, 0xf4, 1));
   CHECK(cf->nr_bindings == 1 && cf->nr_cf == 2);
   check_weights(0, 0, true);
   CHECK(LINK(isim_dynamic_link, true, 2, 0, 4, 2, 0, 0, 1, 0xf5, 9));
   check_weights(0, 0, false);

   /* 1/W, Z, a perspective varying of 3 words, both kinds, the primitive ID. */
   CHECK(LINK(isim_dynamic_link, true, 2, 0, 7, 10, 1, 0, 6,
              0xf0, 0, 0xf1, 0, 0, 2, 0xf4, 1, 0xf5, 9, 0xf3, 4));
   CHECK(cf->nr_bindings == 6 && cf->nr_cf == 10 && cf->reads_z);
   check_weights(3, 5, true);
   check_weights(4, 7, false);
   CHECK(cf->bindings[5].cf_base == 9 && !cf->bindings[5].barycentric);
   CHECK(s.info.fs.interp.linear == 0 && s.info.fs.interp.flat == 0);

   /* 1/W, a varying of 2 words, Z, one of 3: what is read before a discard
    * comes first. Every binding keeps its own register. */
   CHECK(LINK(isim_dynamic_link, true, 2, 0, 9, 7, 2, 0, 4,
              0xf0, 0, 1, 1, 0xf1, 0, 0, 2));
   CHECK(cf->nr_bindings == 4 && cf->nr_cf == 7 && cf->reads_z);
   CHECK(cf->bindings[1].slot == VARYING_SLOT_VAR1 &&
         cf->bindings[1].cf_base == 1 && cf->bindings[1].count == 2);
   CHECK(cf->bindings[2].slot == VARYING_SLOT_POS &&
         cf->bindings[2].offset == 2 && cf->bindings[2].cf_base == 3 &&
         cf->bindings[2].count == 1 && cf->bindings[2].smooth &&
         !cf->bindings[2].perspective);
   CHECK(cf->bindings[3].slot == VARYING_SLOT_VAR0 &&
         cf->bindings[3].cf_base == 4 && cf->bindings[3].count == 3);
   /* Without 1/W, behind a flat varying. */
   CHECK(LINK(isim_dynamic_link, true, 2, 0, 5, 2, 1, 0, 2, 0, 4, 0xf1, 0));
   CHECK(cf->bindings[1].offset == 2 && cf->bindings[1].cf_base == 1 &&
         cf->reads_z);
   /* Z twice or wider than a word, 1/W behind a binding. */
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 6, 5, 1, 0, 4,
               0xf0, 0, 0xf1, 0, 0, 1, 0xf1, 0));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 6, 5, 1, 0, 3,
               0xf0, 0, 0, 1, 0xf1, 1));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 5, 2, 1, 0, 2, 0, 4, 0xf0, 0));

   /* They are no output of the vertex stage. */
   CHECK(LINK(isim_dynamic_link, false, 2, 0, 7, 6, 1, 0, 3,
              0xf0, 0, 0, 2, 0xf4, 1));
   CHECK(s.info.uvs.written == BITFIELD64_BIT(VARYING_SLOT_VAR0));
   CHECK(s.info.uvs.size == 7 && s.info.uvs.user_size == 3);

   /* A pair without them reads none. */
   CHECK(LINK(isim_dynamic_link, true, 2, 0, 7, 4, 1, 0, 2, 0xf0, 0, 0, 2));
   CHECK(!cf->reads_barycentrics);

   /* Twice, the other's spec, three weights, a register count without them. */
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 4, 4, 0, 0, 2, 0xf4, 1, 0xf4, 1));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 4, 2, 0, 0, 1, 0xf4, 9));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 4, 2, 0, 0, 1, 0xf5, 1));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 4, 3, 0, 0, 1, 0xf4, 2));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 4, 0, 0, 0, 1, 0xf4, 1));
   CHECK(!LINK(isim_dynamic_link, true, 2, 0, 4, 2, 0, 0, 1, 0xf6, 1));

   /* Mesh pairs: 1/W, one varying of 3 words, both kinds. */
   CHECK(LINK(isim_mesh_link, true, 2, 2, 7, 8, 3,
              0, 2, 0xfe, 1, 0xfd, 9));
   CHECK(cf->nr_bindings == 4 && cf->nr_cf == 8);
   check_weights(2, 4, true);
   check_weights(3, 6, false);
   CHECK(LINK(isim_mesh_link, true, 2, 0, 4, 2, 1, 0xfe, 1));
   check_weights(0, 0, true);
   CHECK(LINK(isim_mesh_link, false, 2, 2, 7, 8, 3,
              0, 2, 0xfe, 1, 0xfd, 9));
   CHECK(s.info.uvs.written == BITFIELD64_BIT(VARYING_SLOT_VAR0));
   CHECK(!LINK(isim_mesh_link, true, 2, 0, 4, 4, 2, 0xfe, 1, 0xfe, 1));
   CHECK(!LINK(isim_mesh_link, true, 2, 0, 4, 2, 1, 0xfe, 9));
   CHECK(!LINK(isim_mesh_link, true, 2, 0, 4, 2, 1, 0xfd, 1));
   CHECK(!LINK(isim_mesh_link, true, 2, 0, 4, 0, 1, 0xfd, 9));

   /* Mesh points: the size is the word after the user words. */
   CHECK(LINK(isim_mesh_link, false, 2, 3, 8, 6, 2, 0, 2, 0xfc, 1));
   CHECK(s.info.uvs.size == 8 && s.info.uvs.user_size == 3);
   CHECK(s.info.uvs.components[VARYING_SLOT_PSIZ] == 1);
   CHECK(s.info.uvs.group_offs[UVS_PSIZ] == 7);
   CHECK(s.info.uvs.group_offs[UVS_LAYER_VIEWPORT] == 8);
   CHECK(s.info.uvs.group_offs[UVS_CLIP_DIST] == 8);
   CHECK(s.info.uvs.osel.opaque[0] == 0x40000);
   CHECK(s.info.uvs.written == BITFIELD64_BIT(VARYING_SLOT_VAR0));
   CHECK(s.b.info.outputs == (VARYING_BIT_POS | VARYING_BIT_PSIZ |
                              BITFIELD64_BIT(VARYING_SLOT_VAR0)));
   CHECK(LINK(isim_mesh_link, true, 2, 3, 8, 6, 2, 0, 2, 0xfc, 1));
   CHECK(cf->nr_bindings == 3 && cf->nr_cf == 6);
   CHECK(cf->bindings[2].slot == VARYING_SLOT_PNTC &&
         cf->bindings[2].cf_base == 4 && cf->bindings[2].count == 2 &&
         cf->bindings[2].smooth && !cf->bindings[2].perspective);
   /* No fragment, and one that reads the coordinate alone. */
   CHECK(LINK(isim_mesh_link, false, 2, 1, 5, 0, 0));
   CHECK(s.info.uvs.group_offs[UVS_PSIZ] == 4);
   CHECK(LINK(isim_mesh_link, true, 2, 1, 5, 2, 1, 0xfc, 1));
   CHECK(cf->nr_bindings == 1 && cf->bindings[0].cf_base == 0);
   /* The size without its word, the word without a size, the coordinate of no
    * point, twice, and of another width. */
   CHECK(!LINK(isim_mesh_link, false, 2, 1, 4, 0, 0));
   CHECK(!LINK(isim_mesh_link, false, 2, 0, 5, 0, 0));
   CHECK(!LINK(isim_mesh_link, true, 2, 0, 4, 2, 1, 0xfc, 1));
   CHECK(!LINK(isim_mesh_link, true, 2, 1, 5, 4, 2, 0xfc, 1, 0xfc, 1));
   CHECK(!LINK(isim_mesh_link, true, 2, 1, 5, 3, 1, 0xfc, 2));

   /* Mesh clip distances: the last words, one clip plane each. */
   CHECK(LINK(isim_mesh_link, false, 2, 18, 9, 3, 1, 0, 1, 3));
   CHECK(s.info.uvs.size == 9 && s.info.uvs.user_size == 2);
   CHECK(s.info.uvs.group_offs[UVS_PSIZ] == 6);
   CHECK(s.info.uvs.group_offs[UVS_LAYER_VIEWPORT] == 6);
   CHECK(s.info.uvs.group_offs[UVS_CLIP_DIST] == 6);
   CHECK(s.info.uvs.osel.opaque[0] == 0x7);
   CHECK(s.info.clip_distance_array_size == 3);
   CHECK(s.b.info.outputs == (VARYING_BIT_POS | VARYING_BIT_CLIP_DIST0 |
                              BITFIELD64_BIT(VARYING_SLOT_VAR0)));
   CHECK(LINK(isim_mesh_link, true, 2, 18, 9, 3, 1, 0, 1, 3));
   CHECK(cf->nr_bindings == 2 && cf->nr_cf == 3);
   /* Eight of them behind a point size, and no fragment. */
   CHECK(LINK(isim_mesh_link, false, 2, 17, 13, 0, 0, 8));
   CHECK(s.info.uvs.group_offs[UVS_PSIZ] == 4);
   CHECK(s.info.uvs.group_offs[UVS_CLIP_DIST] == 5);
   CHECK(s.info.uvs.osel.opaque[0] == 0x400ff);
   CHECK(s.b.info.outputs == (VARYING_BIT_POS | VARYING_BIT_PSIZ |
                              VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1));
   /* None, nine, the words without the count and the count without words. */
   CHECK(!LINK(isim_mesh_link, false, 2, 16, 4, 0, 0, 0));
   CHECK(!LINK(isim_mesh_link, false, 2, 16, 13, 0, 0, 9));
   CHECK(!LINK(isim_mesh_link, false, 2, 0, 5, 0, 0));
   CHECK(!LINK(isim_mesh_link, false, 2, 16, 4, 0, 0, 1));
   CHECK(!LINK(isim_mesh_link, false, 2, 16, 5, 0, 0));

   /* The layer/viewport word: behind the size, before the clip distances. */
   CHECK(LINK(isim_mesh_link, false, 2, 23, 11, 3, 1, 0, 1, 3));
   CHECK(s.info.uvs.group_offs[UVS_PSIZ] == 6);
   CHECK(s.info.uvs.group_offs[UVS_LAYER_VIEWPORT] == 7);
   CHECK(s.info.uvs.group_offs[UVS_CLIP_DIST] == 8);
   CHECK(s.info.uvs.osel.opaque[0] == 0x1c0007);
   CHECK((s.b.info.outputs & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ==
         (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT));
   CHECK(LINK(isim_mesh_link, false, 2, 4, 5, 0, 0));
   CHECK(s.info.uvs.group_offs[UVS_LAYER_VIEWPORT] == 4);
   CHECK(s.info.uvs.group_offs[UVS_CLIP_DIST] == 5);
   CHECK(s.info.uvs.osel.opaque[0] == 0x180000);
   CHECK(!LINK(isim_mesh_link, false, 2, 4, 4, 0, 0));

   return 0;
}
