/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of linked intersection functions in Apple-compiled ray tracing
 * kernels: the IFT3 record of an ISC1 recipe (hk_isim_compute.h) in every
 * shape a driver takes and in every malformed one, the addresses of visible
 * functions in a constant program (CP), the launch slots of the
 * command's intersection table, and the GEN1 program that starts a leaf
 * (hk_isim_ift.h). Every recipe is built here field by field; none is
 * compiler output. With arguments, CHIP REPLY..., it decodes worker replies
 * (AGX1) or bare recipes instead: run it so on what a worker answered. */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HK_ISIM_COMPUTE_DECODE_ONLY
#include "aurora/lib/agx_chip.h"
#include "aurora/compiler/agx3_compose/agx3_decode.h"
#include "aurora/compiler/agx3_pack.h"
#include "aurora/isa/disasm.h"
#include "util/bitscan.h"
#include "util/macros.h"

#include "hk_isim_compute.h"
#include "hk_isim_ift.h"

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
      o->b[o->n++] = v >> (8 * i);
}

/* A kernel of main, 256 bytes, then functions of 128 bytes, then a private
 * launch program where the shape has one. */
struct shape {
   const char *name;
   enum agx_chip chip;
   unsigned driver, functions;
   bool triangles;
};

#define ENTRY 64u
#define GEN1_SHAPES(name, chip) \
   {name, chip, ISIM_CS_RT_PRIMITIVE_BYTES, 1, false}, \
   {name, chip, ISIM_CS_RT_PRIMITIVE_BYTES, 2, false}, \
   {name, chip, ISIM_CS_RT_INSTANCE_BYTES, 1, true}, \
   {name, chip, ISIM_CS_RT_INSTANCE_BYTES, 1, false}, \
   {name, chip, ISIM_CS_RT_INSTANCE_BYTES, 2, false}, \
   {name, chip, ISIM_CS_RT_INSTANCE_BYTES, 4, false}
static const struct shape shapes[] = {
   GEN1_SHAPES("g15s", AGX_CHIP_G15S),
   GEN1_SHAPES("g16g", AGX_CHIP_G16G),
   GEN1_SHAPES("g17p", AGX_CHIP_G17P),
   {"g17s", AGX_CHIP_G17S, ISIM_CS_RT_M5_COMPACT_BYTES, 1, false},
   {"g17s", AGX_CHIP_G17S, ISIM_CS_RT_M5_COMPACT_BYTES, 2, false},
   {"g17s", AGX_CHIP_G17S, ISIM_CS_RT_M5_DRIVER_BYTES, 1, true},
   {"g17s", AGX_CHIP_G17S, ISIM_CS_RT_M5_DRIVER_BYTES, 1, false},
   {"g17s", AGX_CHIP_G17S, ISIM_CS_RT_M5_DRIVER_BYTES, 2, false},
   {"g17s", AGX_CHIP_G17S, ISIM_CS_RT_M5_DRIVER_BYTES, 4, false},
};

/* The driver bytes of a chip's primitive and instance kernels. 72 bytes are
 * the first on GEN1 and the second on G17S. */
static unsigned
primitive_bytes(enum agx_chip chip)
{
   return chip == AGX_CHIP_G17S ? ISIM_CS_RT_M5_COMPACT_BYTES : ISIM_CS_RT_PRIMITIVE_BYTES;
}

static unsigned
instance_bytes(enum agx_chip chip)
{
   return chip == AGX_CHIP_G17S ? ISIM_CS_RT_M5_DRIVER_BYTES : ISIM_CS_RT_INSTANCE_BYTES;
}

/* What a driver takes: a triangle function of an instance structure, one or
 * two box functions of a primitive one, up to four of an instance one. */
static bool
supported(const struct shape *s)
{
   if (s->driver == instance_bytes(s->chip))
      return s->functions <= (s->triangles ? 1 : 4);
   return s->driver == primitive_bytes(s->chip) && !s->triangles && s->functions <= 2;
}

/* Box functions behind an instance. */
static bool
behind(const struct shape *s)
{
   return !s->triangles && s->driver == instance_bytes(s->chip);
}

static bool
has_launch(const struct shape *s)
{
   return s->triangles || s->functions == 2 || behind(s);
}

struct record {
   char magic[5];
   uint32_t size, body, functions[5];
   uint16_t gprs, nbuf, literal_bytes;
   uint8_t triangles, zero, buffers[8];
   uint8_t ntables, npatch, table;
   uint16_t table_offset, driver;
   bool linked, extra, cut;
};

static struct record
record(const struct shape *s)
{
   const bool launch = has_launch(s);
   struct record r = {
      .magic = "IFT3", .functions = {256, 384, 512, 640, 768}, .size = 128,
      .body = 256 + 128 * (s->functions + launch), .gprs = 100, .nbuf = 3,
      .literal_bytes = 72, .triangles = s->triangles, .buffers = {0, 2, 1},
      .ntables = 1, .table = 1, .table_offset = 176, .driver = s->driver, .linked = true,
   };
   return r;
}

static struct blob
encode(const struct shape *s, const struct record *r)
{
   struct blob o = {0};
   for (const char *c = "ISC1"; *c; c++)
      put(&o, *c, 1);
   for (unsigned i = 0; i < 4; i++)
      put(&o, s->name[i], 1);
   for (unsigned i = 0; i < 32; i++)
      put(&o, i, 1);
   put(&o, ENTRY + r->body, 4);
   put(&o, ENTRY, 4); /* entry */
   put(&o, ENTRY, 4); /* pre_size */
   put(&o, 0, 4);     /* scratch */
   put(&o, 0, 4);     /* pre_scratch */
   put(&o, 0, 4);     /* shared */
   put(&o, 64, 2);    /* gprs */
   put(&o, 0, 2);
   put(&o, 16, 2);    /* pre_gprs */
   put(&o, 0, 2);
   put(&o, 128, 2);   /* uniforms */
   put(&o, 1024, 2);  /* max_threads */
   put(&o, 0, 2);     /* table_start */
   put(&o, 200, 2);   /* table_bytes */
   put(&o, 0, 2);     /* block_bytes */
   put(&o, r->driver, 2);
   put(&o, ISIM_CS_FLAG_WRITES | ISIM_CS_FLAG_RAY_TRACING | (r->linked ? ISIM_CS_FLAG_LINKED : 0), 1);
   const uint8_t counts[] = {4, 0, 0, 0, 0, 4, 1, 0, 0}; /* nbuf .. ntg */
   for (unsigned i = 0; i < sizeof(counts); i++)
      put(&o, counts[i], 1);
   for (unsigned i = 0; i < 4; i++) { /* the structure, the table, rays, hits */
      put(&o, i, 1);
      put(&o, ISIM_CS_ACCESS_READ | (i == 3 ? ISIM_CS_ACCESS_WRITE : 0), 1);
   }
   for (unsigned i = 0; i < 4; i++) {
      put(&o, i, 1);
      put(&o, i == 1 ? r->table_offset : 168 + 8 * i, 2);
      put(&o, i == 3, 1);
   }
   put(&o, ISIM_CS_RANGE_LOAD, 1);
   put(&o, ISIM_CS_RT_SCALAR, 1);
   put(&o, 100, 2);
   put(&o, 2, 2);
   put(&o, 0, 4);
   if (!r->linked)
      return o;

   for (const char *c = "ISF1"; *c; c++)
      put(&o, *c, 1);
   put(&o, r->ntables, 1);
   put(&o, r->npatch, 1);
   put(&o, s->functions, 2);
   put(&o, r->table, 1);
   for (unsigned i = 0; i < s->functions; i++)
      put(&o, r->functions[i], 4);
   for (unsigned i = 0; i < 4; i++)
      put(&o, r->magic[i], 1);
   put(&o, r->size, 4);
   put(&o, r->gprs, 2);
   put(&o, r->nbuf, 2);
   put(&o, r->literal_bytes, 2);
   put(&o, r->triangles, 1);
   put(&o, r->zero, 1);
   for (unsigned i = 0; i < r->nbuf; i++)
      put(&o, r->buffers[i], 1);
   for (unsigned i = 0; i < r->literal_bytes; i++)
      put(&o, i ^ 0x5a, 1);
   if (r->extra)
      put(&o, 0, 1);
   if (r->cut)
      o.n--;
   return o;
}

static bool
decode(const struct shape *s, const struct record *r, struct isim_compute *out)
{
   const struct blob o = encode(s, r);
   /* An exact allocation: a read past the recipe is a read past the heap. */
   uint8_t *copy = malloc(o.n);
   CHECK(copy);
   memcpy(copy, o.b, o.n);
   memset(out, 0, sizeof(*out));
   const bool ok = isim_decode_compute(s->chip, copy, o.n, out);
   free(copy);
   free(out->literals);
   out->literals = NULL;
   return ok;
}

static void
test_every_supported_shape_decodes(void)
{
   for (unsigned i = 0; i < ARRAY_SIZE(shapes); i++) {
      const struct shape *s = &shapes[i];
      const struct record r = record(s);
      struct isim_compute c;
      CHECK(supported(s) && decode(s, &r, &c));
      CHECK(c.ntables == 1 && c.tables[0] == 1 && c.nfunc == s->functions);
      CHECK(c.leaf.size == 128 && c.leaf.gprs == 100 && c.leaf.nbuf == 3);
      CHECK(c.leaf.triangles == s->triangles && c.leaf.literal_bytes == 72);
      CHECK(!memcmp(c.leaf.buffers, r.buffers, 3));
      CHECK(c.leaf.literals[0] == 0x5a && c.leaf.literals[71] == (71 ^ 0x5a));
   }
}

/* A kernel that calls visible functions through a table: a 64-byte constant
 * program, main and two functions, with the first function's address in the
 * constant program (CP) and in main. */
#define PATCHES 3
struct patch {
   uint32_t at;
   uint8_t high, index;
};

static bool
decode_calls(const struct patch *patches, struct isim_compute *out)
{
   struct blob o = {0};
   for (const char *c = "ISC1g17s"; *c; c++)
      put(&o, *c, 1);
   for (unsigned i = 0; i < 32; i++)
      put(&o, i, 1);
   const uint32_t sizes[] = {ENTRY + 256, ENTRY, ENTRY, 0, 0, 0}; /* .. entry, pre_size, .. */
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
      put(&o, sizes[i], 4);
   /* gprs, pre_gprs, uniforms, max_threads, pointer table, blocks, driver bytes */
   const uint16_t words[] = {64, 0, 16, 0, 128, 1024, 0, 192, 0, 0};
   for (unsigned i = 0; i < ARRAY_SIZE(words); i++)
      put(&o, words[i], 2);
   put(&o, ISIM_CS_FLAG_WRITES | ISIM_CS_FLAG_LINKED, 1);
   const uint8_t counts[] = {2, 0, 0, 0, 0, 3, 0, 0, 0}; /* nbuf .. ntg */
   for (unsigned i = 0; i < sizeof(counts); i++)
      put(&o, counts[i], 1);
   for (unsigned i = 0; i < 2; i++) { /* the results, the table */
      put(&o, i, 1);
      put(&o, ISIM_CS_ACCESS_READ | (i ? 0 : ISIM_CS_ACCESS_WRITE), 1);
   }
   const uint8_t sources[] = {ISIM_CS_DIRECTORY, 0, 46}; /* 46: table 0's index */
   const uint16_t offsets[] = {56, 176, 184};
   for (unsigned i = 0; i < ARRAY_SIZE(sources); i++) {
      put(&o, sources[i], 1);
      put(&o, offsets[i], 2);
      put(&o, i == 1, 1);
   }
   for (const char *c = "ISF1"; *c; c++)
      put(&o, *c, 1);
   put(&o, 1, 1);
   put(&o, PATCHES, 1);
   put(&o, 2, 2);
   put(&o, 1, 1); /* the table's buffer */
   put(&o, 128, 4);
   put(&o, 192, 4);
   for (unsigned i = 0; i < PATCHES; i++) {
      put(&o, patches[i].at, 4);
      put(&o, patches[i].high, 1);
      put(&o, patches[i].index, 1);
      for (unsigned b = 0; b < 32; b++)
         put(&o, 16 + b, 1); /* the value is bytes 2..5 of the instruction */
   }
   uint8_t *copy = malloc(o.n);
   CHECK(copy);
   memcpy(copy, o.b, o.n);
   memset(out, 0, sizeof(*out));
   const bool ok = isim_decode_compute(AGX_CHIP_G17S, copy, o.n, out);
   free(copy);
   free(out->literals);
   out->literals = NULL;
   return ok;
}

static uint32_t
word(const uint8_t *p)
{
   return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
}

static void
test_addresses_in_the_constant_program(void)
{
   const struct patch good[PATCHES] = {
      {8, ISIM_CS_PATCH_PROGRAM, 1},
      {20, ISIM_CS_PATCH_PROGRAM | 1, ISIM_CS_PATCH_HIGH_INDEX},
      {8, 0, 0},
   };
   struct isim_compute c;
   CHECK(decode_calls(good, &c));
   CHECK(c.npatch == PATCHES && c.patches[0].program && !c.patches[0].high &&
         c.patches[1].program && c.patches[1].high && !c.patches[2].program);

   uint8_t image[ENTRY + 256], before[sizeof(image)];
   const uint64_t base = UINT64_C(0x1234567800);
   memset(image, 0xa5, sizeof(image));
   for (unsigned i = 0; i < PATCHES; i++) {
      const uint32_t old = c.patches[i].high ? 0 : c.functions[c.patches[i].index];
      memcpy(image + (c.patches[i].program ? 0 : ENTRY) + c.patches[i].at + 2, &old, 4);
   }
   memcpy(before, image, sizeof(image));
   CHECK(isim_cs_relocate(&c, image, base));
   CHECK(word(image + 10) == (uint32_t)(base + 192) && word(image + 22) == base >> 32);
   CHECK(word(image + ENTRY + 10) == (uint32_t)(base + 128));
   for (unsigned i = 0; i < sizeof(image); i++) {
      if (!(i >= 10 && i < 14) && !(i >= 22 && i < 26) && !(i >= ENTRY + 10 && i < ENTRY + 14))
         CHECK(image[i] == before[i]);
   }
   /* The immediate must hold what the worker left there. */
   memcpy(image, before, sizeof(image));
   image[10] ^= 1;
   CHECK(!isim_cs_relocate(&c, image, base));

   const struct patch bad[] = {
      {ENTRY, ISIM_CS_PATCH_PROGRAM, 1},      /* main is past the program */
      {ENTRY - 14, ISIM_CS_PATCH_PROGRAM, 1}, /* reaches into main */
      {9, ISIM_CS_PATCH_PROGRAM, 1},
      {8, ISIM_CS_PATCH_PROGRAM, 2},          /* no such function */
      {8, ISIM_CS_PATCH_PROGRAM | 1, 0},
      {8, 4, 1},
      {8, 4 | ISIM_CS_PATCH_PROGRAM, 1},
      {256, 0, 0},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad); i++) {
      struct patch p[PATCHES] = {bad[i], good[1], good[2]};
      CHECK(!decode_calls(p, &c));
   }
}

static void
test_malformed_records_are_refused(void)
{
   for (unsigned i = 0; i < ARRAY_SIZE(shapes); i++) {
      const struct shape *s = &shapes[i];
      const bool launch = has_launch(s);
      struct isim_compute c;
#define REFUSED(...) do { \
      struct record r = record(s); \
      __VA_ARGS__; \
      if (decode(s, &r, &c)) { \
         fprintf(stderr, "%s:%d: shape %u takes %s\n", __FILE__, __LINE__, i, #__VA_ARGS__); \
         abort(); \
      } \
   } while (0)
      REFUSED(r.magic[3] = '2');
      REFUSED(r.magic[3] = '4');
      REFUSED(r.triangles = 2);
      /* Both classes run behind an instance: one function's record can be either. */
      if (s->driver != instance_bytes(s->chip) || s->functions != 1)
         REFUSED(r.triangles = !r.triangles);
      REFUSED(r.zero = 1);
      REFUSED(r.size = 0);
      if (!launch) /* not the function; before a launch no length says so */
         REFUSED(r.size = 64);
      REFUSED(r.size = 130); /* not at a 64-byte address */
      REFUSED(r.size = r.body + 64);
      if (launch)
         REFUSED(r.size = r.body - r.functions[s->functions - 1]); /* the function itself */
      REFUSED(r.gprs = 0);
      REFUSED(r.gprs = ISIM_CS_MAX_LEAF_GPRS + 2);
      REFUSED(r.nbuf = ISIM_CS_MAX_LEAF_BUFFERS + 1; r.buffers[3] = 4; r.buffers[4] = 5);
      REFUSED(r.buffers[1] = 31);
      REFUSED(r.buffers[2] = r.buffers[0]);
      REFUSED(r.literal_bytes = 0);
      REFUSED(r.literal_bytes = 70);
      REFUSED(r.literal_bytes = ISIM_CS_MAX_LEAF_LITERALS + 4);
      REFUSED(r.extra = true);
      REFUSED(r.cut = true);
      REFUSED(r.ntables = 0);
      REFUSED(r.npatch = 1);
      REFUSED(r.table = 2);
      REFUSED(r.table_offset = 192 + 8); /* past the table */
      REFUSED(r.functions[0] = 0);
      REFUSED(r.functions[0] = 288);
      REFUSED(r.linked = false); /* no request word: a user table no one described */
      for (unsigned f = 1; f < s->functions; f++) {
         REFUSED(r.functions[f] = r.functions[f - 1]);
         REFUSED(r.functions[f] = 128 * (f + 2) + 32);
         REFUSED(r.functions[f] = 128 * (s->functions + 2));
      }
      /* The driver bytes of every other class, chip and query layout. */
      static const uint16_t drivers[] = {0, 40, 72, 88, 92, 244, 276, 304};
      for (unsigned d = 0; d < ARRAY_SIZE(drivers); d++) {
         /* Two box functions with a launch after them are a shape of each. */
         const bool each = s->functions == 2 && (drivers[d] == primitive_bytes(s->chip) ||
                                                 drivers[d] == instance_bytes(s->chip));
         if (drivers[d] != s->driver && !each)
            REFUSED(r.driver = drivers[d]);
      }
#undef REFUSED
      /* The same bytes under every chip's name, with a launch where that chip
       * wants one: the GEN1 chips take each other's shapes, and G17S has only
       * the 72 bytes in common with them, for another kind of kernel. */
      static const struct { const char *name; enum agx_chip chip; } others[] = {
         {"g15s", AGX_CHIP_G15S}, {"g16g", AGX_CHIP_G16G},
         {"g17p", AGX_CHIP_G17P}, {"g17s", AGX_CHIP_G17S},
      };
      for (unsigned k = 0; k < ARRAY_SIZE(others); k++) {
         struct shape o = *s;
         o.name = others[k].name;
         o.chip = others[k].chip;
         const struct record r = record(&o);
         const bool same = (o.chip == AGX_CHIP_G17S) == (s->chip == AGX_CHIP_G17S);
         CHECK(!same || supported(&o));
         CHECK(decode(&o, &r, &c) == supported(&o));
      }
   }
   static const struct { const char *name; enum agx_chip chip; } chips[] = {
      {"g15s", AGX_CHIP_G15S}, {"g16g", AGX_CHIP_G16G},
      {"g17p", AGX_CHIP_G17P}, {"g17s", AGX_CHIP_G17S},
   };
   for (unsigned k = 0; k < ARRAY_SIZE(chips); k++) {
      struct isim_compute c;
      /* Two triangle functions need a selection no one described. */
      const struct shape two = {chips[k].name, chips[k].chip, instance_bytes(chips[k].chip), 2, true};
      struct record r = record(&two);
      CHECK(!decode(&two, &r, &c));
      /* Only the launch behind an instance takes more than two box functions, and only four. */
      struct shape many = {chips[k].name, chips[k].chip, instance_bytes(chips[k].chip), 5, false};
      r = record(&many);
      CHECK(!decode(&many, &r, &c));
      many.functions = 3;
      r = record(&many);
      CHECK(decode(&many, &r, &c));
      r.driver = primitive_bytes(chips[k].chip);
      CHECK(!decode(&many, &r, &c));
   }
}

static void
test_a_class_launches_the_leaf(void)
{
   static uint8_t table[HK_ISIM_IFT_BYTES], old[HK_ISIM_IFT_BYTES];
   for (unsigned triangles = 0; triangles < 2; triangles++) {
      /* As GEN1's own table: six entries of a triangle block and two of a
       * bounding-box block launch a program; every entry has a control. */
      for (unsigned e = 0; e < HK_ISIM_IFT_BYTES / 16; e++) {
         const unsigned block = e / 8, position = e % 8;
         const bool leaf = (block >= 1 && block <= 8 && position < 6) ||
                           (block >= 65 && block <= 72 && position < 2) || block == 57;
         const uint64_t words[2] = {leaf ? 0x10010020000ull + e * 0x4000 : 0,
                                    UINT64_C(0x800001d0) << 32 | e};
         memcpy(table + 16 * e, words, 16);
      }
      memcpy(old, table, sizeof(old));
      const uint64_t program = 0x10000123440ull;
      CHECK(hk_isim_ift_launch(table, triangles, program) == (triangles ? 48 : 16));
      for (unsigned e = 0; e < HK_ISIM_IFT_BYTES / 16; e++) {
         const unsigned block = e / 8, position = e % 8;
         const bool hit = triangles ? block >= 1 && block <= 8 && position < 6
                                    : block >= 65 && block <= 72 && position < 2;
         uint64_t now[2], was[2];
         memcpy(now, table + 16 * e, 16);
         memcpy(was, old + 16 * e, 16);
         CHECK(now[1] == was[1] && now[0] == (hit ? program : was[0]));
      }
   }
   memset(table, 0, sizeof(table));
   CHECK(!hk_isim_ift_launch(table, true, 64)); /* the caller refuses it */
}

/* Run the program's loads and copies on registers and uniforms. */
#define BUFFERS UINT64_C(0x4000001008)
#define LITERALS UINT64_C(0x4000002000)
#define SHADER UINT64_C(0x10000030040)
#define PROGRAM UINT64_C(0x10000123440)
#define RAY_STATE UINT64_C(0x00000abc00012340)

static uint32_t
memory(const struct isim_intersection_leaf *leaf, uint64_t va)
{
   CHECK(!(va & 3));
   if (va >= LITERALS && va < LITERALS + leaf->literal_bytes) {
      uint32_t v;
      memcpy(&v, leaf->literals + (va - LITERALS), 4);
      return v;
   }
   CHECK(va >= BUFFERS && va < BUFFERS + 8 * 31);
   return 0xb0000000 | (uint32_t)(va - BUFFERS);
}

static void
check_entry(const struct isim_intersection_leaf *leaf)
{
   uint8_t code[HK_ISIM_GEN1_LEAF_BYTES];
   size_t length = 0;
   CHECK(hk_isim_gen1_leaf_program(leaf, PROGRAM, SHADER, BUFFERS, LITERALS, code, &length));
   CHECK(length <= sizeof(code) && !(length & 63));

   uint32_t reg[128] = {0}, uniform[128] = {0};
   bool known[128] = {0}, set[128] = {0};
   unsigned shaders = 0, copies = 0;
   for (size_t pc = 0;;) {
      CHECK(pc < length);
      const int n = agx3b_instr_length(code + pc, length - pc, NULL);
      CHECK(n > 0);
      uint64_t f[AGX3_MAX_FIELDS];
      const int form = agx3_decode(&agx3b_table, code + pc, n, AGX3_MN_NONE, f);
      CHECK(form >= 0);
      const enum agx3_mnemonic op = agx3b_table.forms[form].mnemonic;
      if (op == AGX3_MN_ldimm) {
         /* The packed immediate: find it by the packer's own bytes. */
         const uint64_t values[] = {0x6000, LITERALS, LITERALS >> 32, BUFFERS >> 32,
            BUFFERS + 8 * leaf->buffers[0], BUFFERS + 8 * leaf->buffers[1],
            BUFFERS + 8 * leaf->buffers[2], BUFFERS + 8 * leaf->buffers[3]};
         bool found = false;
         for (unsigned h = 0; h < 128 && !found; h += 2) {
            for (unsigned v = 0; v < ARRAY_SIZE(values) && !found; v++) {
               struct agx3_encoded_ldimm imm;
               CHECK(agx3_pack_ldimm_u32(AGX_ISA_ENCODING_AGX3B, h, (uint32_t)values[v], &imm));
               if (imm.length == n && !memcmp(imm.bytes, code + pc, n)) {
                  reg[h / 2] = (uint32_t)values[v];
                  known[h / 2] = found = true;
               }
            }
         }
         CHECK(found);
      } else if (op == AGX3_MN_ldscs) {
         CHECK(f[31] == 8 && known[4] && reg[4] + f[71] == 0x6050 && f[70] == 2);
         const unsigned d = f[2] / 2;
         reg[d] = (uint32_t)RAY_STATE;
         reg[d + 1] = RAY_STATE >> 32;
         known[d] = known[d + 1] = true;
      } else if (op == AGX3_MN_lddev) {
         const unsigned a = f[31] / 2, d = f[2] / 2;
         CHECK(known[a] && known[a + 1]);
         const uint64_t va = (reg[a] | (uint64_t)reg[a + 1] << 32) + f[76];
         const unsigned words = util_bitcount(f[73]);
         CHECK(words && f[73] == BITFIELD_MASK(words));
         for (unsigned i = 0; i < words; i++) {
            reg[d + i] = memory(leaf, va + 4 * i);
            known[d + i] = true;
         }
      } else if (op == AGX3_MN_ldshdr) {
         CHECK(f[0] == SHADER && f[1] == 3);
         shaders++;
      } else if (op == AGX3_MN_copy) {
         const unsigned u = f[3] / 2, h = f[16] / 2;
         CHECK(known[h] && !set[u]);
         CHECK((f[31] != 0) == !copies); /* the first waits for the loads */
         uniform[u] = reg[h];
         set[u] = true;
         copies++;
      } else if (op == AGX3_MN_b) {
         CHECK(pc + n <= length - 64 && f[0] == PROGRAM + length - 64);
         break;
      } else {
         CHECK(op == AGX3_MN_specLM || op == AGX3_MN_specTPR);
      }
      pc += n;
   }
   const unsigned dwords = 2 + 2 * leaf->nbuf + leaf->literal_bytes / 4;
   CHECK(shaders == 1 && copies == dwords);
   CHECK(uniform[0] == (uint32_t)RAY_STATE && uniform[1] == RAY_STATE >> 32);
   for (unsigned i = 0; i < 2 * leaf->nbuf; i++)
      CHECK(uniform[2 + i] == memory(leaf, BUFFERS + 8 * leaf->buffers[i / 2] + 4 * (i & 1)));
   for (unsigned i = 0; i < leaf->literal_bytes / 4; i++)
      CHECK(uniform[2 + 2 * leaf->nbuf + i] == memory(leaf, LITERALS + 4 * i));

   /* The constant program: no constants. */
   static const uint8_t end[4] = {0x0e, 0, 0, 0};
   CHECK(!memcmp(code + length - 64, end, 4));
   for (unsigned i = 4; i < 64; i++)
      CHECK(code[length - 64 + i] == (i & 1 ? 0 : 0x06));
}

static void
test_the_gen1_program_loads_every_uniform(void)
{
   struct isim_intersection_leaf leaf = {.size = 2048, .gprs = 72, .buffers = {5, 0, 30, 2}};
   for (unsigned i = 0; i < sizeof(leaf.literals); i++)
      leaf.literals[i] = 7 * i + 1;
   uint8_t code[HK_ISIM_GEN1_LEAF_BYTES];
   size_t length;
   for (unsigned nbuf = 0; nbuf <= ISIM_CS_MAX_LEAF_BUFFERS; nbuf++) {
      for (unsigned bytes = 4; bytes <= ISIM_CS_MAX_LEAF_LITERALS; bytes += 4) {
         leaf.nbuf = nbuf;
         leaf.literal_bytes = bytes;
         check_entry(&leaf);
      }
   }
   CHECK(!hk_isim_gen1_leaf_program(&leaf, PROGRAM + 4, SHADER, BUFFERS, LITERALS, code, &length));
   CHECK(!hk_isim_gen1_leaf_program(&leaf, PROGRAM, SHADER + 4, BUFFERS, LITERALS, code, &length));
   CHECK(!hk_isim_gen1_leaf_program(&leaf, PROGRAM, SHADER, BUFFERS + 4, LITERALS, code, &length));
   CHECK(!hk_isim_gen1_leaf_program(&leaf, PROGRAM, SHADER, BUFFERS, LITERALS + 2, code, &length));
   leaf.literal_bytes = 0;
   CHECK(!hk_isim_gen1_leaf_program(&leaf, PROGRAM, SHADER, BUFFERS, LITERALS, code, &length));
}

static int
decode_files(int argc, char **argv)
{
   const enum agx_chip chip = !strcmp(argv[1], "g15s") ? AGX_CHIP_G15S :
                              !strcmp(argv[1], "g16g") ? AGX_CHIP_G16G :
                              !strcmp(argv[1], "g17p") ? AGX_CHIP_G17P : AGX_CHIP_G17S;
   int bad = 0;
   for (int i = 2; i < argc; i++) {
      static uint8_t data[1 << 20];
      static struct isim_compute c;
      FILE *f = fopen(argv[i], "rb");
      CHECK(f);
      const size_t n = fread(data, 1, sizeof(data), f);
      fclose(f);
      memset(&c, 0, sizeof(c));
      /* A reply: "AGX1", a digest, the recipe's size, the recipe, the code. */
      const uint8_t *recipe = data;
      size_t size = n;
      if (n >= 40 && !memcmp(data, "AGX1", 4)) {
         recipe = data + 40;
         size = MIN2(isim_cs_u32(data + 36), n - 40);
      }
      const bool ok = isim_decode_compute(chip, recipe, size, &c);
      printf("%s %s", ok ? "ok" : "REFUSED", argv[i]);
      if (ok && c.ntables) {
         uint8_t code[HK_ISIM_GEN1_LEAF_BYTES];
         size_t length = 0;
         const bool entry = hk_isim_gen1_leaf_program(&c.leaf, PROGRAM, SHADER, BUFFERS, LITERALS,
                                                      code, &length);
         printf(" leaf %s size %u gprs %u buffers %u literals %u functions %u entry %zu",
                c.leaf.triangles ? "triangles" : "boxes", c.leaf.size, c.leaf.gprs, c.leaf.nbuf,
                c.leaf.literal_bytes, c.nfunc, length);
         if (entry && chip != AGX_CHIP_G17S)
            check_entry(&c.leaf);
      }
      printf("\n");
      free(c.literals);
      bad += !ok;
   }
   return bad != 0;
}

int
main(int argc, char **argv)
{
   if (argc > 2)
      return decode_files(argc, argv);
   test_every_supported_shape_decodes();
   test_malformed_records_are_refused();
   test_addresses_in_the_constant_program();
   test_a_class_launches_the_leaf();
   test_the_gen1_program_loads_every_uniform();
   puts("linked intersection functions: records, launch slots and GEN1 leaf program passed");
   return 0;
}
