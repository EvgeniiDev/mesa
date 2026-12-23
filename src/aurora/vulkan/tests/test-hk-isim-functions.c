/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of hk_isim_dynamic.h's record FUNCTIONS (tests/metal/native/
 * ISR2.md in the iSim tree): a fragment with linked functions reads its
 * function table's directory and index words through the record's pointer
 * table, which replaces the CORE table. The decoder takes the live inputs in
 * that table as bound, and still refuses a live input that neither CORE nor
 * the table writes, a stage load that writes into the table, a linked
 * fragment with textures, and an unbound vertex input. A linked fragment
 * keeps its constant samplers as any stage does. Its table may name the
 * viewport depth ranges, and no other code past the buffers. Also the load of
 * a draw's grid (ISIM_LOAD_MESH_GRID).
 *
 * Every recipe is built here field by field; none is compiler output. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_isim_dynamic.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

/* Apple's default sampler state, as its compiler emits it for fragments that
 * sample nothing. */
#define DEFAULT_SAMPLER UINT64_C(0x8000000000008000)

struct blob {
   uint8_t b[4096];
   size_t n;
};

static void
put(struct blob *o, uint64_t v, unsigned bytes)
{
   CHECK(o->n + bytes <= sizeof(o->b));
   for (unsigned i = 0; i < bytes; i++)
      o->b[o->n++] = (uint8_t)(v >> (8 * i));
}

/* The knobs of one render recipe: a vertex stage with one buffer pointer,
 * then a fragment with a constant program, one literal load and, when
 * table_words is not 0, record FUNCTIONS. The defaults are the layout of
 * a fragment whose constant program reads a function table: the directory
 * word 7 (halves 28..31, dense buffer 2), a selector buffer word 19 and the
 * table's own index word 20 (halves 76..83). */
struct recipe {
   bool isr1;
   uint64_t vs_live;
   uint64_t fs_live;
   uint32_t fs_textures;
   unsigned fs_constants;
   unsigned load_start;
   unsigned table_words;
   uint64_t live_high;
   /* A load of the draw's grid in the first stage: its halves, or none. */
   unsigned grid_halves, grid_offset;
   unsigned word8; /* the code of table word 8, or 0 for a zero word */
};

static const struct recipe linked = {
   .fs_live = UINT64_C(0xf0000000),
   .fs_constants = 1,
   .load_start = 90,
   .table_words = 21,
   .live_high = 0xff000,
};

static void
put_stage(struct blob *o, bool vertex, const struct recipe *r)
{
   for (unsigned i = 0; i < 32; i++)
      put(o, vertex ? i : 0x80 | i, 1); /* digest */
   const bool cprog = !vertex || r->vs_live;
   put(o, vertex ? (cprog ? 128 : 64) : 1024, 4); /* size */
   put(o, vertex ? (cprog ? 64 : 0) : 256, 4);    /* entry */
   put(o, vertex ? (cprog ? 32 : 0) : 230, 4);    /* pre_size */
   put(o, 0, 4);                                  /* scratch */
   put(o, 0, 4);                                  /* pre_scratch */
   put(o, vertex ? 8 : 28, 2);                    /* gprs */
   put(o, 4, 2);                                  /* staging */
   put(o, cprog ? 8 : 0, 2);                      /* pre_gprs */
   put(o, 0, 2);                                  /* pre_staging */
   put(o, vertex ? 8 : 96, 2);                    /* uniforms */
   put(o, vertex ? r->vs_live : r->fs_live, 8);
   put(o, vertex ? 0 : r->fs_textures, 4);
   put(o, 0, 4);                                  /* samplers */
   put(o, 0, 1);                                  /* first */
   put(o, vertex ? 0 : r->fs_constants, 1);
   put(o, 0, 1);                                  /* ptr_base */
   put(o, vertex ? 1 : 0, 1);                     /* ptr_count */
   put(o, vertex ? r->grid_halves != 0 : 1, 1);   /* load_count */
   if (vertex) {
      put(o, 0, 1); /* the vertex buffer */
      if (r->grid_halves) {
         put(o, 4, 2);
         put(o, r->grid_halves, 2);
         put(o, ISIM_LOAD_MESH_GRID, 1);
         put(o, r->grid_offset, 4);
      }
      return;
   }
   for (unsigned i = 0; i < r->fs_constants; i++)
      put(o, DEFAULT_SAMPLER, 8);
   /* A literal load of 6 halves. */
   put(o, r->load_start, 2);
   put(o, 6, 2);
   put(o, 255, 1);
   put(o, 0, 4);
   for (unsigned i = 0; i < 12; i++)
      put(o, i, 1);
}

static void
put_core(struct blob *o, const struct recipe *r)
{
   /* One B8G8R8A8 slot written whole, 1 sample, 3 dense buffers, pixel
    * class 0, Apple's release for it. */
   static const uint8_t head[] = {1, 0, 15, 0, 1, 3, 1, 0};
   for (unsigned i = 0; i < sizeof(head); i++)
      put(o, head[i], 1);
   put(o, 0x2f3, 2);
   put_stage(o, true, r);
   put_stage(o, false, r);
}

static void
put_functions(struct blob *o, const struct recipe *r)
{
   put(o, 1, 1);          /* version */
   put(o, 1, 1);          /* fragment */
   put(o, 0, 2);          /* ptr_base */
   put(o, r->live_high, 8);
   put(o, r->table_words, 1);
   for (unsigned i = 0; i < r->table_words; i++)
      put(o, i == 7 ? 2 : i == 19 ? 1 : i == 8 && r->word8 ? r->word8 : 255, 1);
   put(o, 3, 1); /* three functions */
   put(o, 0x200, 4);
   put(o, 0x240, 4);
   put(o, 0x280, 4);
   put(o, 1, 1); /* one bitmap: immediate bit k is instruction bit k */
   for (unsigned b = 0; b < 32; b++)
      put(o, b, 1);
   put(o, 1, 1); /* one patch: the low half of function 0 at byte 0x74 */
   put(o, 0x74, 4);
   put(o, 0, 1);
   put(o, 0, 1);
   put(o, 0, 1);
}

static bool
decode(const struct recipe *r, struct isim_recipe *out)
{
   struct blob o = {0}, core = {0}, functions = {0};
   put_core(&core, r);
   if (r->isr1) {
      memcpy(o.b, "ISR1", 4);
      o.n = 4;
      memcpy(o.b + o.n, core.b, core.n);
      o.n += core.n;
   } else {
      memcpy(o.b, "ISR2", 4);
      o.n = 4;
      put(&o, r->table_words ? 2 : 1, 1);
      put(&o, 1, 1); /* CORE */
      put(&o, core.n, 2);
      memcpy(o.b + o.n, core.b, core.n);
      o.n += core.n;
      if (r->table_words) {
         put_functions(&functions, r);
         put(&o, 0x39, 1); /* FUNCTIONS */
         put(&o, functions.n, 2);
         memcpy(o.b + o.n, functions.b, functions.n);
         o.n += functions.n;
      }
   }
   memset(out, 0, sizeof(*out));
   return isim_decode_recipe(out, o.b, o.n);
}

static void
test_linked_fragment_binds_its_table_inputs(void)
{
   struct isim_recipe r;
   CHECK(decode(&linked, &r));
   CHECK(!r.stages[0].unbound && !r.stages[1].unbound);
   CHECK(r.functions.count == 3 && r.functions.ptr_count == 21);
   CHECK(r.functions.bindings[7] == 2 && r.functions.bindings[19] == 1 &&
         r.functions.bindings[20] == 255);
   /* The constant sampler is carried, as in a stage without a linked
    * function. */
   CHECK(r.stages[1].constant_count == 1 && r.stages[1].constants[0] == DEFAULT_SAMPLER);
}

static void
test_an_input_no_record_binds_is_refused(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.table_words = 0;
   CHECK(!decode(&t, &r));
   /* The same stages without the live inputs decode. */
   t.fs_live = 0;
   CHECK(decode(&t, &r));
   /* ISR1 refuses it too, after CORE. */
   t.isr1 = true;
   CHECK(decode(&t, &r));
   t.fs_live = linked.fs_live;
   CHECK(!decode(&t, &r));
}

static void
test_the_table_must_cover_every_unbound_input(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.live_high = 0;
   t.table_words = 7; /* halves 0..27: the directory word is outside */
   CHECK(!decode(&t, &r));
   t.table_words = 8;
   CHECK(decode(&t, &r));
}

static void
test_high_inputs_must_be_bound(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.table_words = 19; /* halves 0..75: words 19 and 20 are outside */
   CHECK(!decode(&t, &r));
   t.live_high = 0xf00; /* halves 72..75, word 18 */
   CHECK(decode(&t, &r));
   t.live_high = UINT64_C(0x3f) << 26; /* halves 90..95: the stage's load */
   CHECK(decode(&t, &r));
}

static void
test_a_load_must_not_write_into_the_table(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.load_start = 80; /* halves 80..85 overlap word 20 */
   CHECK(!decode(&t, &r));
   t.load_start = 84;
   CHECK(decode(&t, &r));
}

static void
test_functions_bind_no_vertex_input(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.vs_live = BITFIELD64_BIT(6); /* the vertex table covers halves 0..3 */
   CHECK(!decode(&t, &r));
   t.vs_live = BITFIELD64_BIT(2);
   CHECK(decode(&t, &r));
}

static void
test_a_linked_fragment_still_has_no_textures(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.fs_textures = 1;
   CHECK(!decode(&t, &r));
   t.fs_textures = 0;
   t.fs_constants = 0;
   CHECK(decode(&t, &r));
}

/* The address of the draw's grid, or of the threads of an object function's
 * threadgroups. */
static void
test_a_grid_load_has_two_offsets(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.grid_halves = 4;
   t.vs_live = BITFIELD64_BIT(6);
   CHECK(decode(&t, &r));
   CHECK(r.stages[0].loads[0].binding == ISIM_LOAD_MESH_GRID && !r.stages[0].loads[0].offset);
   t.grid_offset = ISIM_MESH_GRID_THREADS;
   CHECK(decode(&t, &r));
   CHECK(r.stages[0].loads[0].offset == ISIM_MESH_GRID_THREADS);
   t.grid_offset = 4;
   CHECK(!decode(&t, &r));
   t.grid_offset = 12;
   CHECK(!decode(&t, &r));
   t.grid_offset = 0;
   t.grid_halves = 2;
   CHECK(!decode(&t, &r));
}

static void
test_the_table_may_hold_the_depth_ranges(void)
{
   struct isim_recipe r;
   struct recipe t = linked;
   t.word8 = ISIM_LOAD_DEPTH_RANGE;
   CHECK(decode(&t, &r));
   CHECK(r.functions.bindings[7] == 2 &&
         r.functions.bindings[8] == ISIM_LOAD_DEPTH_RANGE);
   /* Dense buffers 0..2 are the others it may name. */
   for (unsigned code = 1; code < 255; code++) {
      t.word8 = code;
      CHECK(decode(&t, &r) == (code < 3 || code == ISIM_LOAD_DEPTH_RANGE));
   }
}

int
main(void)
{
   test_a_grid_load_has_two_offsets();
   test_linked_fragment_binds_its_table_inputs();
   test_an_input_no_record_binds_is_refused();
   test_the_table_must_cover_every_unbound_input();
   test_high_inputs_must_be_bound();
   test_a_load_must_not_write_into_the_table();
   test_functions_bind_no_vertex_input();
   test_a_linked_fragment_still_has_no_textures();
   test_the_table_may_hold_the_depth_ranges();
   printf("hk_isim_functions: all tests passed\n");
   return 0;
}
