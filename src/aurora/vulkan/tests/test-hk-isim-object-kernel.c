/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of the recipe region of an object function that runs as a kernel
 * (hk_isim_object_kernel.h): the form a driver takes, and each way it can be
 * damaged. Every recipe is built here field by field; none is compiler
 * output. With arguments, CHIP REPLY..., it finds the OBJ1 section of mesh
 * replies (AGX1) and decodes that instead: run it so on what a worker
 * answered. */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HK_ISIM_COMPUTE_DECODE_ONLY
#include "aurora/lib/agx_chip.h"
#include "util/bitscan.h"
#include "util/macros.h"

#include "hk_isim_object_kernel.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct bytes {
   uint8_t b[1024];
   size_t n;
};

static void
put(struct bytes *o, uint64_t v, unsigned bytes)
{
   CHECK(o->n + bytes <= sizeof(o->b));
   for (unsigned i = 0; i < bytes; i++)
      o->b[o->n++] = v >> (8 * i);
}

static void
text(struct bytes *o, const char *s)
{
   for (; *s; s++)
      put(o, *s, 1);
}

/* A kernel of buffers 0, 5 and 30, of which 30 is the task record, with the
 * grid words in its pointer table and in a uniform range, and with threadgroup
 * arguments 1 and 4 behind 20 bytes of its own. */
struct shape {
   const char *magic, *chip;
   uint8_t binding[3], access[3], pointer, range, flags, textures, samplers, words;
   uint32_t offset[2], shared, total;
   int extra;       /* bytes past the end, or missing there */
   int recipe_size; /* off by this */
};

static const struct shape good = {
   .magic = "OBS1", .chip = "g16g", .binding = {3, 4, ISIM_OBJECT_RECORD},
   .access = {ISIM_CS_ACCESS_READ, ISIM_CS_ACCESS_READ | ISIM_CS_ACCESS_WRITE,
              ISIM_CS_ACCESS_READ | ISIM_CS_ACCESS_WRITE},
   .pointer = ISIM_CS_GRID_A, .range = ISIM_CS_GRID_A, .flags = ISIM_CS_FLAG_WRITES,
   .offset = {32, 1056}, .shared = 20, .total = 1072,
};

static struct bytes
encode(const struct shape *s)
{
   struct bytes o = {0};
   text(&o, "ISC1");
   text(&o, s->chip);
   for (unsigned i = 0; i < 32; i++)
      put(&o, i, 1);
   put(&o, 512, 4); /* size */
   put(&o, 64, 4);  /* entry */
   put(&o, 64, 4);  /* pre_size */
   put(&o, 0, 4);
   put(&o, 0, 4);
   put(&o, s->shared, 4);
   put(&o, 64, 2); /* gprs */
   put(&o, 0, 2);
   put(&o, 16, 2); /* pre_gprs */
   put(&o, 0, 2);
   put(&o, 64, 2);   /* uniforms */
   put(&o, 1024, 2); /* max_threads */
   put(&o, 0, 2);    /* table_start */
   put(&o, 32, 2);   /* table_bytes */
   put(&o, 8, 2);    /* block_bytes */
   put(&o, 0, 2);
   put(&o, s->flags, 1);
   const uint8_t counts[] = {3, s->textures, s->samplers, s->words, 0, 4, 2, 2, 2};
   for (unsigned i = 0; i < sizeof(counts); i++)
      put(&o, counts[i], 1);
   static const uint8_t slots[3] = {0, 5, 30};
   for (unsigned i = 0; i < 3; i++) {
      put(&o, slots[i], 1);
      put(&o, s->access[i], 1);
   }
   for (unsigned i = 0; i < s->textures; i++) {
      put(&o, i, 1);
      put(&o, ISIM_CS_ACCESS_READ, 1);
   }
   for (unsigned i = 0; i < s->samplers; i++)
      put(&o, i, 1);
   for (unsigned i = 0; i < s->words; i++) /* constant samplers */
      put(&o, 0x100 + i, 8);
   for (unsigned i = 0; i < 4; i++) {
      put(&o, i < 3 ? slots[i] : s->pointer, 1);
      put(&o, 8 * i, 2);
      put(&o, i < 3 && s->access[i] & ISIM_CS_ACCESS_WRITE, 1);
   }
   put(&o, ISIM_CS_RANGE_LOAD, 1); /* 16 to 22: three words of the grid */
   put(&o, s->range, 1);
   put(&o, 16, 2);
   put(&o, 6, 2);
   put(&o, 0, 4);
   put(&o, ISIM_CS_RANGE_CONSTANTS, 1);
   put(&o, 0, 1);
   put(&o, 24, 2);
   put(&o, 4, 2);
   put(&o, 0, 4);
   static const uint8_t arguments[2] = {1, 4};
   for (unsigned i = 0; i < 2; i++) {
      put(&o, ISIM_CS_LOCAL_ARGUMENT_OFFSET, 1);
      put(&o, arguments[i], 1);
      put(&o, 4 * i, 2);
   }
   put(&o, arguments[0], 1);
   put(&o, arguments[1], 1);

   struct bytes region = {0};
   text(&region, s->magic);
   put(&region, o.n + s->recipe_size, 4);
   memcpy(region.b + region.n, o.b, o.n);
   region.n += o.n;
   for (unsigned i = 0; i < 3; i++)
      put(&region, s->binding[i], 1);
   for (unsigned i = 0; i < 2; i++)
      put(&region, s->offset[i], 4);
   region.n += s->extra;
   return region;
}

static bool
takes(const struct shape *s, enum agx_chip chip, struct isim_compute *out)
{
   const struct bytes o = encode(s);
   struct isim_compute *c = calloc(1, sizeof(*c));
   CHECK(c);
   const bool ok = isim_object_kernel_decode(chip, o.b, o.n, s->total, c);
   if (out)
      *out = *c;
   free(c->literals);
   free(c);
   return ok;
}

static void
damaged(void)
{
#define REFUSED(...) do { \
   struct shape s = good; \
   __VA_ARGS__; \
   CHECK(!takes(&s, AGX_CHIP_G16G, NULL)); \
} while (0)
   REFUSED(s.magic = "ISC1");
   REFUSED(s.chip = "g17p");
   REFUSED(s.extra = 1);
   REFUSED(s.extra = -1);
   REFUSED(s.recipe_size = 1);
   REFUSED(s.recipe_size = -1);
   REFUSED(s.recipe_size = 1 << 20);
   /* Exactly one buffer is the record, and the others are vertex bindings. */
   REFUSED(s.binding[2] = 5);
   REFUSED(s.binding[0] = ISIM_OBJECT_RECORD);
   REFUSED(s.binding[0] = AGX_MAX_VBUFS);
   /* Nothing a draw does not give a kernel. */
   REFUSED(s.textures = 1);
   REFUSED(s.samplers = 1);
   REFUSED(s.pointer = ISIM_CS_TEXTURES);
   REFUSED(s.pointer = ISIM_CS_IMAGES);
   REFUSED(s.pointer = ISIM_CS_SAMPLERS);
   REFUSED(s.pointer = ISIM_CS_CALL_RECORD);
   REFUSED(s.pointer = ISIM_CS_HEAP_IMAGES);
   REFUSED(s.flags |= ISIM_CS_FLAG_MATRIX);
   REFUSED(s.flags |= ISIM_CS_FLAG_WRITES_IMAGES);
   /* Constant samplers are in the heap of samplers alone. */
   REFUSED(s.words = 1);
   REFUSED(s.words = 1; s.pointer = ISIM_CS_HEAP_TEXTURES);
   REFUSED(s.access[0] |= ISIM_CS_ACCESS_BOUNDS | ISIM_CS_ACCESS_TENSOR);
   /* Threadgroup arguments lie behind the kernel's own memory, in the total,
    * on 16 bytes; an offset the runtime never wrote is zero. */
   REFUSED(s.offset[0] = 0);
   REFUSED(s.offset[0] = 16);
   REFUSED(s.offset[1] = 1060);
   REFUSED(s.offset[1] = 1088);
   REFUSED(s.total = 16);
#undef REFUSED
}

static void
forms(void)
{
   struct isim_compute c;
   CHECK(takes(&good, AGX_CHIP_G16G, &c));
   CHECK(c.object && c.shared_total == good.total && !memcmp(c.binding, good.binding, 3));
   CHECK(c.tg_offset[1] == 32 && c.tg_offset[4] == 1056 && !c.tg_offset[0]);
   static const struct { const char *name; enum agx_chip chip; } chips[] = {
      {"g15s", AGX_CHIP_G15S}, {"g17p", AGX_CHIP_G17P},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      struct shape s = good;
      s.chip = chips[i].name;
      CHECK(takes(&s, chips[i].chip, NULL));
      CHECK(!takes(&s, AGX_CHIP_G16G, NULL));
   }
   static const uint8_t pointers[] = {ISIM_CS_GRID_A, ISIM_CS_GRID_B, ISIM_CS_DIVIDE};
   for (unsigned i = 0; i < ARRAY_SIZE(pointers); i++) {
      struct shape s = good;
      s.pointer = pointers[i];
      CHECK(takes(&s, AGX_CHIP_G16G, NULL));
   }
   /* The Metal heaps, which it reads. */
   static const uint8_t heaps[] = {ISIM_CS_HEAP_TEXTURES, ISIM_CS_HEAP_INFO,
                                   ISIM_CS_HEAP_SAMPLERS};
   for (unsigned i = 0; i < ARRAY_SIZE(heaps); i++) {
      struct shape s = good;
      s.pointer = heaps[i];
      s.flags |= ISIM_CS_FLAG_READS_IMAGES;
      s.words = heaps[i] == ISIM_CS_HEAP_SAMPLERS ? 2 : 0;
      CHECK(takes(&s, AGX_CHIP_G16G, &c));
      CHECK(c.nword == s.words && (!s.words || c.constexprs[1] == 0x101));
   }
   struct shape s = good;
   s.offset[1] = s.total; /* an argument of no bytes */
   CHECK(takes(&s, AGX_CHIP_G16G, NULL));
   /* A kernel's own recipe is never one of a draw's. */
   CHECK(!isim_object_is_kernel((const uint8_t *)"ISC1----", 8));
   CHECK(!isim_object_is_kernel((const uint8_t *)"OBS1---", 7));
}

/* The OBJ1 section at the end of the driver blob of a mesh reply, whose
 * threadgroup offsets the runtime writes: here one after the other, 16 bytes
 * each. */
static int
reply(const char *path, const char *name)
{
   static uint8_t data[1u << 22];
   FILE *f = fopen(path, "rb");
   CHECK(f);
   const size_t n = fread(data, 1, sizeof(data), f);
   fclose(f);
   unsigned found = 0;
   for (size_t i = 0; i + 24 <= n; i++) {
      uint32_t w[5];
      if (memcmp(data + i, "OBJ1", 4))
         continue;
      memcpy(w, data + i + 4, sizeof(w));
      const uint64_t section = 8ull + w[3] + 5 + w[4];
      if (!w[3] || !w[4] || section > i || memcmp(data + i - section, name, 4))
         continue;
      uint8_t *recipe = data + i - section + 8;
      if (!isim_object_is_kernel(recipe, w[3])) {
         printf("%s: the hardware's object form\n", path);
         return 1;
      }
      struct isim_compute *c = calloc(1, sizeof(*c));
      CHECK(c);
      uint32_t blob;
      memcpy(&blob, recipe + 4, 4);
      const unsigned arguments = recipe[8 + 93];
      uint32_t total = w[2];
      for (unsigned k = 0; k < arguments; k++, total += 16)
         memcpy(recipe + w[3] - 4 * (arguments - k), &total, 4);
      const char *chips[] = {"g15s", "g16g", "g17p"};
      const enum agx_chip ids[] = {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P};
      bool ok = false;
      for (unsigned k = 0; k < ARRAY_SIZE(chips); k++) {
         if (!strcmp(chips[k], name))
            ok = isim_object_kernel_decode(ids[k], recipe, w[3], total, c);
      }
      printf("%s: %s: entry %u bytes, %u threads, %u buffers, %u threadgroup bytes and %u arguments, "
             "%u uniform ranges, constant program %u bytes\n", path, ok ? "ok" : "REFUSED", w[0],
             w[1], c->nbuf, w[2], c->ntg, c->nrange, c->pre_size);
      free(c->literals);
      free(c);
      if (!ok)
         return 1;
      found++;
   }
   if (found != 1)
      printf("%s: %u object sections\n", path, found);
   return found != 1;
}

int
main(int argc, char **argv)
{
   if (argc > 2) {
      int bad = 0;
      for (int i = 2; i < argc; i++)
         bad |= reply(argv[i], argv[1]);
      return bad;
   }
   forms();
   damaged();
   return 0;
}
