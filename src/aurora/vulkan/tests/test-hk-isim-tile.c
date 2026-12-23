/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of Metal tile functions and explicit imageblocks: records DISPATCH
 * and 15 (tests/metal/native/ISR2.md in the iSim tree), and the move of colour
 * tile accesses to the pass's layout (hk_isim_tiles.h). Records PIXEL and
 * IMAGES of ordinary fragments as well.
 *
 * Every recipe and instruction is built here field by field; none is compiler
 * output. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_isim_dynamic.h"
#include "hk_isim_tile_size.h"
#include "hk_isim_tiles.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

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

/* A tile function's recipe: a covering vertex program that fetches nothing,
 * then the function as a fragment that owns its pixels. */
struct recipe {
   uint8_t dispatch[8];
   unsigned dispatch_size;
   unsigned block; /* bytes of the explicit imageblock */
   unsigned classes, flags, release, samples;
   unsigned shift; /* of the struct's offsets */
   unsigned colours; /* RGBA16Float ones behind the BGRA8 one */
   bool vertex_only; /* no fragment stage */
};

#define OWNED (ISIM_RECIPE_OWNS_PIXEL | ISIM_RECIPE_WRITES_MEMORY)

/* A strip over matching tiles that stores the colour. */
static const struct recipe plain = {
   .dispatch = {2, 1}, .dispatch_size = 2,
   .classes = 1, .flags = ISIM_RECIPE_OWNS_PIXEL, .samples = 1,
};

static void
put_stage(struct blob *o, bool vertex)
{
   for (unsigned i = 0; i < 32; i++)
      put(o, vertex ? i : 0x80 | i, 1); /* digest */
   put(o, vertex ? 64 : 1024, 4);       /* size */
   for (unsigned i = 0; i < 4; i++)
      put(o, 0, 4);                     /* entry, pre_size, scratch, pre_scratch */
   put(o, 8, 2);                        /* gprs */
   put(o, 4, 2);                        /* staging */
   put(o, 0, 2);                        /* pre_gprs */
   put(o, 0, 2);                        /* pre_staging */
   put(o, 16, 2);                       /* uniforms */
   put(o, 0, 8);                        /* live */
   put(o, 0, 4);                        /* textures */
   put(o, 0, 4);                        /* samplers */
   put(o, 0, 1);                        /* first */
   put(o, 0, 1);                        /* constants */
   put(o, 0, 1);                        /* ptr_base */
   put(o, 0, 1);                        /* ptr_count */
   put(o, 0, 1);                        /* loads */
}

static size_t
encode(const struct recipe *r, struct blob *o)
{
   struct blob core = {0};
   for (unsigned i = 0; i < 4; i++)
      put(&core, 0, 1); /* the slots are in TARGETS */
   put(&core, 1, 1);    /* samples */
   put(&core, 0, 1);    /* buffers */
   put(&core, r->classes, 1);
   put(&core, 0, 1);
   put(&core, r->release, 2);
   put_stage(&core, true);
   if (!r->vertex_only)
      put_stage(&core, false);

   *o = (struct blob){.b = "ISR2", .n = 4};
   put(o, 4 + !!r->block + !!r->dispatch_size, 1);
   put(o, ISIM_RECORD_CORE, 1);
   put(o, core.n, 2);
   memcpy(o->b + o->n, core.b, core.n);
   o->n += core.n;
   put(o, ISIM_RECORD_PIXEL, 1);
   put(o, 8, 2);
   put(o, r->samples, 1);
   put(o, r->classes, 1);
   put(o, r->release, 2);
   put(o, r->flags, 4);
   put(o, ISIM_RECORD_TARGETS, 1);
   /* A size without attachments of its own gets the word's. */
   const unsigned slots = r->block ? MAX2(isim_block_slots(r->block), 1) : 0;
   const bool helper = r->dispatch_size == 2 && r->dispatch[1] == 3;
   const unsigned rts = 1 + r->colours + slots, end = r->colours ? 4 + 8 * r->colours : 4;
   put(o, 1 + 6 * rts, 2);
   put(o, rts, 1);
   /* BGRA8Unorm (80) in bytes 0..3, then the struct from byte 8 in R32Uint
    * (53), RG32Uint (103) and RGBA32Uint (123), or, for a helper, from 4. */
   put(o, 80, 2);
   put(o, 15, 1);
   put(o, 0, 2);
   put(o, 4, 1);
   /* RGBA16Float (115): four lanes of two bytes. */
   for (unsigned i = 0; i < r->colours; i++) {
      put(o, 115, 2);
      put(o, 15, 1);
      put(o, 4 + 8 * i, 2);
      put(o, 8, 1);
   }
   for (unsigned i = 0; i < slots; i++) {
      const unsigned bytes = isim_block_slots(r->block) ? isim_block_slot_B(r->block, i) : 4;
      put(o, bytes == 4 ? 53 : bytes == 8 ? 103 : 123, 2);
      put(o, helper ? 15 : (1 << (bytes / 4)) - 1, 1);
      put(o, (helper ? end : ALIGN_POT(end, 8)) + 16 * i + r->shift, 2);
      put(o, bytes, 1);
   }
   put(o, ISIM_RECORD_TILES, 1);
   put(o, 0, 2);
   if (r->block) {
      put(o, ISIM_RECORD_IMAGEBLOCK, 1);
      put(o, 1, 2);
      put(o, r->block, 1);
   }
   if (!r->dispatch_size)
      return o->n;
   put(o, ISIM_RECORD_DISPATCH, 1);
   put(o, r->dispatch_size, 2);
   for (unsigned i = 0; i < r->dispatch_size; i++)
      put(o, r->dispatch[i], 1);
   return o->n;
}

static bool
decode(const struct recipe *r, struct isim_recipe *out)
{
   struct blob o;
   encode(r, &o);
   memset(out, 0, sizeof(*out));
   return isim_decode_recipe(out, o.b, o.n);
}

static void
test_every_dispatch_record(void)
{
   struct isim_recipe r;
   for (unsigned version = 0; version < 256; version++) {
      for (unsigned flags = 0; flags < 256; flags++) {
         struct recipe t = plain;
         t.dispatch[0] = version;
         t.dispatch[1] = flags;
         /* Flag 4, the layers, goes with each of the others. */
         const unsigned which = flags & ~4u;
         const bool ok = ((version == 1 || version == 2) && which <= 1) ||
                         (version == 2 && which == 3);
         CHECK(decode(&t, &r) == ok);
         if (ok)
            CHECK(r.tile && r.tile_matches == (flags & 1) &&
                  r.tile_helper == (which == 3) &&
                  r.tile_layered == !!(flags & 4) &&
                  r.tile_strip == (version == 2));
      }
      /* Every other size of the record. */
      for (unsigned size = 1; size <= 8; size++) {
         struct recipe t = plain;
         t.dispatch[0] = version;
         t.dispatch_size = size;
         if (size != 2)
            CHECK(!decode(&t, &r));
      }
   }
}

static void
test_pixels_and_the_imageblock_word(void)
{
   struct isim_recipe r;
   struct recipe t = plain;
   CHECK(decode(&t, &r));
   t.flags = OWNED;
   CHECK(decode(&t, &r));
   const unsigned refused[] = {
      0, ISIM_RECIPE_WRITES_MEMORY, OWNED | ISIM_RECIPE_EARLY_TESTS,
      OWNED | ISIM_RECIPE_WRITES_DEPTH, OWNED | ISIM_RECIPE_DISCARD, OWNED | ISIM_RECIPE_PER_SAMPLE,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(refused); i++) {
      t.flags = refused[i];
      CHECK(!decode(&t, &r));
   }
   t = plain;
   t.release = 0x2f3;
   CHECK(!decode(&t, &r));

   /* With the imageblock word: it may be written back, the colour may not. The
    * triangle and tiles of another size do not reach it. */
   for (unsigned version = 1; version <= 2; version++) {
      for (unsigned matches = 0; matches <= 1; matches++) {
         for (unsigned classes = 0; classes < 4; classes++) {
            t = plain;
            t.block = 4;
            t.dispatch[0] = version;
            t.dispatch[1] = matches;
            t.flags = OWNED;
            t.classes = classes;
            const bool ok = version == 2 && matches && !(classes & 1);
            CHECK(decode(&t, &r) == ok);
            if (ok)
               CHECK(r.imageblock_B == 4);
         }
      }
   }
}

/* In a pass with several samples a pixel only the triangle runs a tile function
 * once for each: no strip, for a helper either, and no explicit imageblock. */
static void
test_multisampled_functions(void)
{
   struct isim_recipe r;
   for (unsigned samples = 0; samples <= 16; samples++) {
      for (unsigned version = 1; version <= 2; version++) {
         for (unsigned flags = 0; flags < 4; flags++) {
            struct recipe t = plain;
            t.samples = samples;
            t.dispatch[0] = version;
            t.dispatch[1] = flags;
            const bool count = samples == 1 || samples == 2 || samples == 4 || samples == 8;
            const bool ok = flags != 2 && (samples == 1 ? version == 2 || flags <= 1 : count && version == 1);
            CHECK(decode(&t, &r) == ok);
            if (ok)
               CHECK(r.tile && r.samples == samples && r.tile_strip == (version == 2) &&
                     r.tile_helper == (flags == 3));
            t.flags = OWNED;
            CHECK(decode(&t, &r) == ok);
            t.block = 4;
            t.classes = 0;
            CHECK(decode(&t, &r) == (samples == 1 && version == 2 && (flags == 1 || flags == 3)));
         }
      }
   }
}

/* The viewport of a multisampled dispatch: never one that has the GPU move a
 * corner of the clipped triangle, and no pixel of the grid on a cut. */
static void
test_multisampled_viewports(void)
{
   static const struct {
      unsigned w, h, vw, vh; /* 0, 0: refused */
   } sizes[] = {
      {1, 1, 2, 2},           {64, 48, 128, 96},
      {2048, 1536, 4096, 3072}, {8192, 8192, 16384, 16384},
      {8224, 64, 16384, 256}, {16384, 64, 16384, 256},
      {64, 16384, 256, 16384}, {10240, 10240, 16384, 16384},
      {16384, 4096, 16384, 16384}, {4096, 16384, 16384, 16384},
      {16384, 4097, 0, 0},    {4097, 16384, 0, 0},
      {16384, 4112, 0, 0},    {12800, 12800, 0, 0},
      {16384, 16384, 0, 0},
   };
   uint32_t vw, vh;
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
      const bool ok = isim_tile_viewport(sizes[i].w, sizes[i].h, &vw, &vh);
      CHECK(ok == !!sizes[i].vw);
      if (ok)
         CHECK(vw == sizes[i].vw && vh == sizes[i].vh);
   }
   for (unsigned w = 16; w <= 16384; w += 16) {
      for (unsigned h = 16; h <= 16384; h += 16) {
         const bool ok = isim_tile_viewport(w, h, &vw, &vh);
         /* The refusal's text in isim_tile_dispatch_check() says so. */
         CHECK(ok == (w + h <= 20480));
         if (!ok)
            continue;
         CHECK(vw >= w && vh >= h);
         /* The viewport begins at 0, so no corner is below that. */
         CHECK(1.25 * vw <= 20480 && 1.25 * vh <= 20480);
         /* The furthest sample lies 1/16 of a pixel inside the grid's corner. */
         const double x = (w - 0.0625) / vw, y = (h - 0.0625) / vh;
         CHECK(x + y < 1.25 && 0.4 * x + y < 1.25);
      }
   }
}

/* DISPATCH v2: a tile function copies tile memory out without storing any, or
 * stores it, the word included; a helper (flag 2) does one of the two with an
 * explicit imageblock, whose attachments it sees as colours, so it may store
 * the colour as well. */
static void
test_helpers(void)
{
   struct isim_recipe r;
   for (unsigned helper = 0; helper < 2; helper++) {
      for (unsigned block = 0; block <= 24; block += block ? 20 : 4) {
         for (unsigned classes = 0; classes < 8; classes++) {
            /* No tile function has a vertex program that stores. */
            for (unsigned flags = 0; flags < 4096; flags++) {
               struct recipe t = plain;
               t.dispatch[1] = helper ? 3 : 1;
               t.block = block;
               t.classes = classes;
               t.flags = flags;
               bool ok;
               /* A slot that is not there is stored by nobody. */
               const unsigned slots = block ? isim_block_slots(block) : 0;
               if (block && (classes >> (1 + slots)))
                  ok = false;
               else if (block && helper)
                  ok = flags == (classes ? ISIM_RECIPE_OWNS_PIXEL : OWNED);
               else if (block)
                  ok = !(classes & 1) && (flags == OWNED ||
                                          (classes && flags == ISIM_RECIPE_OWNS_PIXEL));
               else
                  ok = (flags == OWNED || flags == ISIM_RECIPE_OWNS_PIXEL) &&
                       (classes == 1 || (!classes && flags == OWNED));
               CHECK(decode(&t, &r) == ok);
               if (ok)
                  CHECK(r.tile_helper == !!helper && r.imageblock_B == block);
            }
         }
      }
   }
}

/* A vertex program that stores to buffers, alone or before a fragment: the one
 * flag that needs no fragment, beside any of the fragment's own. */
static void
test_vertex_writes(void)
{
   struct isim_recipe r;
   struct recipe t = {.samples = 1, .vertex_only = true};
   for (unsigned flags = 0; flags < 8192; flags++) {
      t.flags = flags;
      const bool ok = !(flags & ~ISIM_RECIPE_VERTEX_WRITES_MEMORY);
      CHECK(decode(&t, &r) == ok);
      if (ok)
         CHECK(r.flags == flags && !r.stages[1].size && !isim_recipe_fragment(&r));
   }
   t = (struct recipe){.samples = 1, .classes = 1, .release = 0x2f3};
   for (unsigned flags = 0; flags < 2048; flags++) {
      t.flags = flags;
      const bool ok = decode(&t, &r);
      t.flags = flags | ISIM_RECIPE_VERTEX_WRITES_MEMORY;
      CHECK(decode(&t, &r) == ok);
      if (ok)
         CHECK(r.flags == t.flags && r.stages[1].size);
      t.flags = flags | 1u << 12;
      CHECK(!decode(&t, &r));
   }
   t.flags = ISIM_RECIPE_WRITES_MEMORY | ISIM_RECIPE_EARLY_TESTS | ISIM_RECIPE_VERTEX_WRITES_MEMORY;
   CHECK(decode(&t, &r));
}

/* A storing fragment that owns every pixel class tests early where Apple's
 * depth mode says so. A tile function has no tests (test_pixels_...). */
static void
test_early_tests_of_an_owned_fragment(void)
{
   struct isim_recipe r;
   struct recipe t = {.samples = 1, .classes = 1, .release = 0, .flags = OWNED};
   CHECK(decode(&t, &r));
   t.flags = OWNED | ISIM_RECIPE_EARLY_TESTS;
   CHECK(decode(&t, &r) && r.flags == t.flags);
   const unsigned refused[] = {
      /* No store, a depth of its own, and a loader that releases a class. */
      ISIM_RECIPE_OWNS_PIXEL | ISIM_RECIPE_EARLY_TESTS,
      OWNED | ISIM_RECIPE_EARLY_TESTS | ISIM_RECIPE_WRITES_DEPTH,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(refused); i++) {
      t.flags = refused[i];
      CHECK(!decode(&t, &r));
   }
   t.flags = OWNED | ISIM_RECIPE_EARLY_TESTS;
   t.release = 0x2f3;
   CHECK(!decode(&t, &r));
}

/* Record IMAGES: the types of version 2 are of written textures, a 3D one is
 * nothing else, and one of them is not 2D. */
static void
test_written_texture_types(void)
{
   for (unsigned version = 0; version < 4; version++) {
      for (unsigned bits = 0; bits < 1 << 12; bits++) {
         /* Three textures; the high half of each word as well. */
         const uint32_t word[4] = {(bits & 7) * 0x10001u, (bits >> 3 & 7) * 0x10001u,
                                   (bits >> 6 & 7) * 0x10001u, (bits >> 9 & 7) * 0x10001u};
         struct blob o = {0};
         put(&o, version, 1);
         for (unsigned i = 0; i < 4; i++)
            put(&o, word[i], 4);
         struct isim_recipe r = {0};
         const uint32_t any = word[1] | word[2] | word[3];
         const bool ok = version == 2 && any && !(any & ~word[0]) && !((word[1] | word[2]) & word[3]);
         CHECK(isim_decode_images(&r, o.b, 17) == ok);
         if (ok)
            CHECK(r.images == word[0] && r.images_layered == word[1] &&
                  r.images_cube == word[2] && r.images_volume == word[3]);
         r = (struct isim_recipe){0};
         CHECK(isim_decode_images(&r, o.b, 5) == (version == 1 && word[0]));
         CHECK(!r.images_layered && !r.images_cube && !r.images_volume);
         for (unsigned n = 0; n < 24; n++) {
            if (n != 5 && n != 17)
               CHECK(!isim_decode_images(&r, o.b, n));
         }
      }
   }
}

/* A fragment that names the explicit imageblock, or a tile function: which
 * sizes the record may have, and where the struct lies. */
static void
test_block_sizes(void)
{
   struct isim_recipe r;
   for (unsigned bytes = 1; bytes < 256; bytes++) {
      const unsigned tail = bytes % 16;
      const bool ok = bytes <= 64 && (tail == 0 || tail == 4 || tail == 8);
      CHECK(!!isim_block_slots(bytes) == ok);
      for (unsigned helper = 0; helper < 2; helper++) {
         struct recipe t = plain;
         t.dispatch[1] = helper ? 3 : 1;
         t.block = bytes;
         t.classes = 0;
         t.flags = OWNED;
         CHECK(decode(&t, &r) == ok);
         if (ok) {
            unsigned sum = 0;
            for (unsigned i = 1; i < r.rt_count; i++)
               sum += r.tile_sizes[i];
            CHECK(r.imageblock_B == bytes && sum == bytes &&
                  r.rt_count == 1 + isim_block_slots(bytes));
         }
         /* Four bytes further: only an older worker's helper, at byte 8. */
         t.shift = 4;
         CHECK(decode(&t, &r) == (helper && bytes == 4));
         /* Byte 16: a struct with members of that alignment. */
         t.shift = 8;
         CHECK(decode(&t, &r) == (ok && !helper));
         t.shift = 16;
         CHECK(!decode(&t, &r));
         /* No tile dispatch: a fragment orders the struct by raster order
          * groups, or owns every class. */
         t = (struct recipe){.block = bytes, .samples = 1};
         for (unsigned classes = 0; classes < 4; classes++) {
            t.classes = classes;
            for (unsigned release = 0; release < 0x400; release++) {
               t.release = release;
               const bool fragment = classes ? isim_release_partitions(release) != 0
                                             : isim_release_ok(0, release);
               CHECK(decode(&t, &r) == (ok && release && fragment));
            }
            t.release = 0x2f3;
            t.flags = ISIM_RECIPE_OWNS_PIXEL;
            CHECK(!decode(&t, &r));
            t.release = 0;
            CHECK(decode(&t, &r) == (ok && classes));
            t.flags = 0;
         }
      }
   }
}

/* The struct behind one to eight colours: BGRA8, then RGBA16Float. */
static void
test_blocks_beside_colours(void)
{
   struct isim_recipe r;
   for (unsigned bytes = 4; bytes <= 64; bytes += 4) {
      const unsigned slots = isim_block_slots(bytes);
      for (unsigned more = 0; more < 8; more++) {
         const bool ok = slots && 1 + more + slots <= 8;
         const unsigned end = 4 + 8 * more;
         for (unsigned form = 0; form < 3; form++) {
            /* A fragment, a tile function and a helper. */
            struct recipe t = {.block = bytes, .samples = 1, .colours = more};
            if (form)
               t.dispatch_size = 2, t.dispatch[0] = 2, t.dispatch[1] = form == 2 ? 3 : 1;
            for (unsigned rt = 0; rt < 8; rt++) {
               t.classes = 1u << rt;
               t.flags = form ? ISIM_RECIPE_OWNS_PIXEL : 0;
               t.release = form ? 0 : 0x2f3;
               /* Only a tile function of the application's stores no colour. */
               CHECK(decode(&t, &r) == (ok && rt < 1 + more + slots &&
                                        (form != 1 || rt > more)));
            }
            t.classes = 1u << (1 + more);
            for (t.shift = 0; t.shift <= 32; t.shift += 4) {
               const unsigned at = (form == 2 ? end : ALIGN_POT(end, 8)) + t.shift;
               const bool place = form == 2 ? at == end || (bytes == 4 && at == ALIGN_POT(end, 8))
                                            : at == ALIGN_POT(end, 8) || at == ALIGN_POT(end, 16);
               CHECK(decode(&t, &r) == (ok && place));
            }
         }
      }
   }
}

/* Which pipelines draw in which passes: the pass's own struct, or none and
 * no colour in the slots of the pass's. Normal, patch and mesh draws ask the
 * same function. */
static void
test_which_pass_a_pipeline_fits(void)
{
   for (unsigned pass = 0; pass <= 64; pass += 4) {
      const unsigned slots = isim_block_slots(pass);
      if (pass && !slots)
         continue;
      for (unsigned colours = 1; colours + slots <= 8; colours++) {
         for (unsigned pipeline = 0; pipeline <= 64; pipeline += 4) {
            for (unsigned rts = 0; rts <= 8; rts++) {
               const bool ok = pipeline ? pipeline == pass
                                        : !pass || rts <= colours;
               CHECK(isim_block_fits(pipeline, rts, pass, colours + slots) == ok);
            }
         }
      }
   }
}

/* The LLDCOL or LSTCOL of these encoder fields. */
static size_t
tile_access(uint8_t *out, bool agx3c, bool load, const uint64_t f[AGX3_MAX_FIELDS])
{
   const agx3_table *table = agx3c ? &agx3c_table : &agx3b_table;
   const enum agx3_mnemonic mn = load ? AGX3_MN_lldcol : AGX3_MN_lstcol;
   uint64_t back[AGX3_MAX_FIELDS];
   for (int32_t form = 0; form < (int32_t)table->num_forms; form++) {
      if (table->forms[form].mnemonic != mn || !agx3_compose(table, form, f, out))
         continue;
      const size_t n = table->forms[form].size;
      if (agx3_decode(table, out, n, mn, back) == form && !memcmp(f, back, sizeof(back)))
         return n;
   }
   CHECK(!"no encoding");
   return 0;
}

/* One access to a single-sampled slot. */
static size_t
slot_access(uint8_t *out, bool agx3c, bool load, unsigned offset, unsigned width,
            unsigned lanes, bool indexed)
{
   uint64_t f[AGX3_MAX_FIELDS] = {0};
   f[9] = 2, f[37] = 2, f[38] = 1, f[52] = 1, f[66] = 1;
   f[10] = width, f[26] = lanes;
   f[51] = f[65] = indexed ? 2 : 1;
   if (indexed)
      f[44] = 3, f[58] = 8, f[69] = 1;
   else
      f[43] = 1, f[57] = offset;
   if (load)
      f[12] = agx3c ? 8 : 6, f[18] = !indexed;
   if (agx3c) {
      f[17] = load ? 110 : 111;
      f[load ? 74 : 13] = load ? 2 : 1;
   }
   return tile_access(out, agx3c, load, f);
}

/* One access, all four lanes, to one sample of a multisampled slot. */
struct sample_access {
   bool load;
   uint8_t reg, width, offset; /* data register, log2 bytes a lane, slot byte */
   uint8_t slot;               /* scoreboard slot of a load, 0 for the last */
};

static size_t
sample_access(uint8_t *out, bool agx3c, const struct sample_access *a)
{
   uint64_t f[AGX3_MAX_FIELDS] = {0};
   f[2] = a->reg, f[10] = a->width, f[57] = a->offset;
   f[9] = 2, f[26] = 15, f[35] = 9, f[37] = 7, f[38] = 1, f[52] = 1;
   /* The sample comes from the register of field 44. */
   f[51] = 2, f[65] = f[66] = 1;
   f[44] = !a->load ? 6 : agx3c ? 32 : 35;
   if (a->load) {
      f[12] = a->slot ? a->slot : agx3c ? 8 : 6;
      if (agx3c)
         f[74] = a->slot == 2 ? 2 : 0;
      else
         f[23] = !a->slot;
   } else {
      f[13] = 1;
      f[55] = !a->offset;
   }
   if (agx3c)
      f[17] = a->load ? 110 : 111;
   return tile_access(out, agx3c, a->load, f);
}

/* An OIT struct of 24 bytes behind a BGRA8 colour, which the pass lays out as
 * RGBA32 at 0, RG32 at 16 and the colour at 24. */
static void
test_members_move_with_their_slot(void)
{
   const struct isim_tile_map map = {
      .count = 3, .from = {0, 8, 24}, .size = {4, 16, 8}, .to = {24, 0, 16},
   };
   for (unsigned agx3c = 0; agx3c < 2; agx3c++) {
      const agx3_table *table = agx3c ? &agx3c_table : &agx3b_table;
      for (unsigned load = 0; load < 2; load++) {
         const enum agx3_mnemonic mn = load ? AGX3_MN_lldcol : AGX3_MN_lstcol;
         for (unsigned offset = 0; offset < 40; offset++) {
            for (unsigned width = 0; width < 3; width++) {
               for (unsigned count = 1; count <= 4; count++) {
                  if (offset & ((1 << width) - 1))
                     continue;
                  uint8_t code[64];
                  const size_t n = slot_access(code, agx3c, load, offset, width,
                                          BITFIELD_MASK(count), false);
                  const unsigned end = offset + (count << width);
                  int want = offset < 4 ? (end <= 4 ? 24 + (int)offset : -2)
                           : offset < 8 ? -1
                           : offset < 24 ? (end <= 24 ? (int)offset - 8 : -3)
                           : offset < 32 ? (end <= 32 ? (int)offset - 8 : -4) : -1;
                  const int got = isim_relocate_tiles(agx3c, code, n, &map);
                  CHECK(got == (want < 0 ? want : 1));
                  uint64_t f[AGX3_MAX_FIELDS];
                  CHECK(agx3_decode(table, code, n, mn, f) >= 0);
                  CHECK(f[ISIM_TILE_OFFSET] == (want < 0 ? offset : (unsigned)want) &&
                        f[ISIM_TILE_WIDTH] == width);
               }
            }
         }
         /* An indexed access reads as offset 0: never the colour's. */
         uint8_t code[64];
         const size_t n = slot_access(code, agx3c, load, 0, 1, 1, true);
         CHECK(isim_relocate_tiles(agx3c, code, n, &map) == -1);
      }
   }
}

/* One sample's loads and stores of three 4x colours of 4, 8 and 4 bytes: the
 * register they name picks the sample, not the offset. */
static void
test_multisampled_accesses_move(void)
{
   static const struct sample_access accesses[6] = {
      {true, 0, 0, 0, 0}, {true, 18, 0, 12, 1}, {true, 2, 1, 4, 2},
      {false, 14, 0, 12, 0}, {false, 0, 1, 4, 0}, {false, 4, 0, 0, 0},
   };
   const struct isim_tile_map map = {
      .count = 3, .from = {0, 4, 12}, .size = {4, 8, 4}, .to = {8, 0, 12},
   };
   for (unsigned agx3c = 0; agx3c < 2; agx3c++) {
      const agx3_table *table = agx3c ? &agx3c_table : &agx3b_table;
      const size_t n = agx3c ? 14 : 12;
      uint8_t before[6 * 14], code[6 * 14 + 16];
      for (unsigned i = 0; i < 6; i++) {
         CHECK(sample_access(code, agx3c, &accesses[i]) == n);
         memcpy(before + i * n, code, n);
      }
      memcpy(code, before, 6 * n);
      CHECK(isim_relocate_tiles(agx3c, code, 6 * n, &map) == 6);
      for (unsigned i = 0; i < 6; i++) {
         const enum agx3_mnemonic mn = accesses[i].load ? AGX3_MN_lldcol : AGX3_MN_lstcol;
         const unsigned from = accesses[i].offset;
         uint64_t was[AGX3_MAX_FIELDS], is[AGX3_MAX_FIELDS];
         CHECK(agx3_decode(table, before + i * n, n, mn, was) >= 0);
         CHECK(agx3_decode(table, code + i * n, n, mn, is) >= 0);
         CHECK(was[ISIM_TILE_OFFSET] == from);
         was[ISIM_TILE_OFFSET] = from == 0 ? 8 : from == 4 ? 0 : 12;
         CHECK(!memcmp(was, is, sizeof(was)));
      }
   }
}

/* Which colour partitions Apple's release mask leaves to the fragment, and
 * whether classes 0 and 1 stay with it: bit 1 never goes without bit 0. */
static void
test_release_masks(void)
{
   static const struct {
      uint16_t release;
      uint8_t partitions;
      bool keeps;
   } masks[] = {
      {0x2f3, 1, false}, {0x2f2, 1, false}, {0x2cf, 2, false}, {0x2c3, 3, false},
      {0x203, 7, false}, {0x2e3, 3, false}, {0x2f0, 1, true},  {0x2cc, 2, true},
      {0x2c0, 3, true},  {0x23c, 4, true},  {0x230, 5, true},  {0x20c, 6, true},
      {0x200, 7, true},  {0x2ff, 0, false}, {0x2fe, 0, false}, {0x2fc, 0, true},
      {0x2f1, 0, false}, {0x2c1, 0, false}, {0x201, 0, false}, {0x0f0, 0, true},
      {0x3f0, 0, true},  {0, 0, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(masks); i++) {
      CHECK(isim_release_partitions(masks[i].release) == masks[i].partitions);
      CHECK(isim_keeps_class_1(masks[i].release) == masks[i].keeps);
   }
   /* The recipe names what is written, the mask what the fragment orders. */
   CHECK(isim_release_ok(1, 0x2f0) && isim_release_ok(3, 0x2c0) &&
         isim_release_ok(5, 0x230) && isim_release_ok(7, 0x200));
   CHECK(!isim_release_ok(3, 0x2f0) && !isim_release_ok(1, 0x2c0) &&
         !isim_release_ok(3, 0x2c1) && !isim_release_ok(0, 0x2fc));
}

static void
test_cut_and_padded_blobs(void)
{
   struct isim_recipe r;
   struct blob o;
   const size_t n = encode(&plain, &o);
   CHECK(isim_decode_recipe(&r, o.b, n));
   for (size_t i = 0; i < n; i++)
      CHECK(!isim_decode_recipe(&r, o.b, i));
   CHECK(!isim_decode_recipe(&r, o.b, n + 1));
}

int
main(void)
{
   test_every_dispatch_record();
   test_pixels_and_the_imageblock_word();
   test_multisampled_functions();
   test_multisampled_viewports();
   test_helpers();
   test_vertex_writes();
   test_early_tests_of_an_owned_fragment();
   test_written_texture_types();
   test_block_sizes();
   test_blocks_beside_colours();
   test_which_pass_a_pipeline_fits();
   test_members_move_with_their_slot();
   test_multisampled_accesses_move();
   test_cut_and_padded_blobs();
   test_release_masks();
   printf("hk_isim_tile: all tests passed\n");
   return 0;
}
