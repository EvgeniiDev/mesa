/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of the coefficient bindings of imported fragments: the linkage
 * blobs of vertex and fragment pairs (hk_isim_dynamic_link.h) and of mesh
 * pairs (hk_isim_mesh_link.h) with the rasterizer's barycentric weights, which
 * Apple's compiler reads as two coefficients over w or linear. */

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

   return 0;
}
