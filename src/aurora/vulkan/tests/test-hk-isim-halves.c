/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of the join of a fragment that is made for two runs
 * (hk_isim_halves.h). Every instruction is built here field by field; none is
 * compiler output. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_isim_halves.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct field {
   uint8_t id;
   uint64_t value;
};

struct program {
   bool agx3c;
   uint8_t b[1024];
   size_t n;
};

/* The fields that both encodings have, then those that only AGX3C has. */
static size_t
put(struct program *p, enum agx3_mnemonic mnemonic, const struct field *f, unsigned n,
    const struct field *c, unsigned nc)
{
   uint64_t fields[AGX3_MAX_FIELDS] = {0};
   for (unsigned i = 0; i < n; i++)
      fields[f[i].id] = f[i].value;
   for (unsigned i = 0; i < nc && p->agx3c; i++)
      fields[c[i].id] = c[i].value;
   uint8_t out[ISIM_INSTR_BYTES];
   const unsigned size = isim_halves_compose(p->agx3c ? &agx3c_table : &agx3b_table,
                                             mnemonic, fields, out);
   if (!size)
      fprintf(stderr, "%s does not encode\n", agx3_mnemonic_name(mnemonic));
   CHECK(size && p->n + size <= sizeof(p->b));
   memcpy(p->b + p->n, out, size);
   p->n += size;
   return p->n - size;
}

#define F(...) (const struct field[]){__VA_ARGS__}, \
               ARRAY_SIZE(((const struct field[]){__VA_ARGS__}))
#define PUT(p, mn, ...) put(p, AGX3_MN_##mn, __VA_ARGS__)

static void
special(struct program *p, unsigned dest, unsigned number)
{
   PUT(p, rld, F({2, dest}, {9, 2}, {10, 1}, {12, 1}, {21, number}, {23, 7}, {24, 1}, {38, 1}),
       F({28, 4}, {29, 144}));
}

static void
wait_pixel(struct program *p, unsigned classes)
{
   PUT(p, pixwait, F({14, classes}), F({16, 3}, {17, 122}));
}

static void
release(struct program *p, unsigned classes)
{
   PUT(p, pixrel, F({14, classes}), F({15, 1}, {16, 121}));
}

/* A 32-bit zero. */
static void
zero(struct program *p, unsigned dest)
{
   PUT(p, clr, F({2, dest}, {9, 2}, {10, 2}), F({14, 3}, {15, 25}));
}

/* 32 bits from a register to a staging register. */
static void
stage(struct program *p, unsigned dest, unsigned src)
{
   PUT(p, copy, F({5, dest}, {9, 5}, {10, 2}, {12, 1}, {16, src}, {23, 2}, {24, 2}),
       F({28, 1}, {29, 35}));
}

static void
mask(struct program *p, unsigned staged)
{
   wait_pixel(p, 1);
   PUT(p, movmsk, F({5, staged}, {9, 5}, {12, 1}, {13, 1}, {17, 1}),
       F({10, 2}, {14, 2}, {16, 112}));
}

/* Four components of 8 bits. */
static void
store(struct program *p, unsigned classes, unsigned src)
{
   wait_pixel(p, classes);
   PUT(p, lstcol,
       F({2, src}, {9, 2}, {13, 1}, {26, 15}, {35, 9}, {37, 7}, {38, 1}, {43, 1}, {51, 1},
         {52, 1}, {65, 1}, {66, 1}),
       F({17, 111}));
}

static void
compare(struct program *p, unsigned src)
{
   PUT(p, icmp, F({2, src}, {9, 2}, {10, 1}, {13, 1}, {14, 1}, {16, 2}, {24, 1}, {25, 1},
                  {34, 1}, {42, 4}),
       F({32, 3}, {33, 82}));
}

/* A sample of three components at a given level: two coordinates from staging
 * registers, a third for a 3D texture (kind 3, 2D is 1), and the level six
 * halves behind the first. */
static void
sample(struct program *p, unsigned dest, unsigned staged, unsigned kind)
{
   PUT(p, smp,
       F({2, dest}, {9, 2}, {10, 2}, {12, 1}, {19, staged}, {23, 5}, {26, 1}, {27, 1}, {38, 1},
         {52, 1}, {62, 1}, {74, 1}, {75, 11}, {76, kind}, {78, 2}, {89, 3}, {90, 3}, {103, 1},
         {104, 1}, {112, 4}, {118, 3}, {119, 3}, {124, 1}, {132, 1}, {133, 1}, {138, 1},
         {139, 4}),
       F({24, 2}, {60, 2}, {61, 164}));
}

static void
open_block(struct program *p)
{
   PUT(p, cndst, F({12, 1}), F({2, 3}, {3, 33}));
}

static void
other_block(struct program *p)
{
   if (p->agx3c)
      PUT(p, cndef, F({1, 6}, {12, 1}), F({2, 3}, {3, 29}, {16, 2}, {17, 2}, {18, 2}));
   else
      PUT(p, cndef, F({1, 6}, {12, 1}, {13, 2}, {14, 2}), F({0, 0}));
}

static void
close_block(struct program *p)
{
   if (p->agx3c)
      PUT(p, cndend, F({10, 1}), F({0, 3}, {1, 30}, {14, 2}, {15, 2}, {16, 2}));
   else
      PUT(p, cndend, F({10, 1}, {11, 2}, {12, 2}), F({0, 0}));
}

/* A branch over what follows; land() gives it its target. */
static size_t
jump(struct program *p)
{
   return PUT(p, bn, F({0, 512}), F({1, 3}, {2, 21}));
}

static void
land(struct program *p, size_t at, signed off)
{
   struct program q = {.agx3c = p->agx3c};
   put(&q, AGX3_MN_bn, F({0, p->n - at + off}), F({1, 3}, {2, 21}));
   memcpy(p->b + at, q.b, q.n);
}

enum change {
   PLAIN,
   CONSTANTS,     /* before the choice; the first half overwrites them */
   MANY_CONSTANTS,
   TWO_COLOURS,
   RELEASES_ALL,  /* the last release has the colours */
   UNTOUCHED,     /* the second half reads what nothing writes */
   CLASH,         /* ... what the first half writes */
   STAGED_CLASH,  /* ... from a staging register */
   THIRD_CLASH,   /* ... only as the third coordinate of a sample */
   NO_THIRD,      /* the same sample with two coordinates */
   BOTH_ARMS,     /* ... unless both arms of an if write it before */
   ONE_ARM,       /* ... or only one of them */
   NESTED,        /* an if in the first half, its branch leads to the else */
   BEHIND,        /* the register is not read first */
   TWICE,
   MISPLACED,     /* the first branch leads past the else */
   LEAVES,        /* a branch in the second half leads out of it */
   OTHER_CLASS,
   OTHER_RELEASE,
   STORES_FIRST,
   NOT_KNOWN,     /* an instruction that the table lacks */
   CUT,           /* no end */
   WHOLE,         /* not split */
   CHANGES,
};

static struct program
build(bool agx3c, enum change c)
{
   struct program p = {.agx3c = agx3c};
   if (c == BEHIND)
      zero(&p, 20);
   special(&p, 0, c == WHOLE ? 39 : 42);
   compare(&p, 0);
   if (c == CONSTANTS || c == MANY_CONSTANTS)
      zero(&p, 4);
   for (unsigned i = 0; i < (c == MANY_CONSTANTS ? 8 : 0); i++)
      zero(&p, 40 + 2 * i);
   wait_pixel(&p, 512);
   open_block(&p);
   const size_t first = jump(&p);

   zero(&p, 4);
   if (c == STORES_FIRST)
      store(&p, 12, 4);
   if (c == NESTED) {
      special(&p, 6, 39);
      compare(&p, 6);
      open_block(&p);
      const size_t inner = jump(&p);
      zero(&p, 8);
      close_block(&p);
      land(&p, inner, 0);
   }
   const unsigned staged = c == THIRD_CLASH || c == NO_THIRD ? 4 : 6;
   stage(&p, staged, 4);
   mask(&p, staged);

   if (c == MISPLACED) {
      other_block(&p);
      land(&p, first, 0);
   } else {
      land(&p, first, 0);
      other_block(&p);
   }
   const size_t second = jump(&p);
   if (c == TWICE)
      special(&p, 9, 42);
   if (c == NOT_KNOWN)
      PUT(&p, itrcoords, F({2, 10}, {9, 2}, {10, 2}, {11, 1}, {16, 2}, {23, 2}, {24, 1}, {38, 1}),
          F({28, 3}, {29, 102}));
   if (c == STAGED_CLASH || c == THIRD_CLASH || c == NO_THIRD)
      sample(&p, 10, 0, c == THIRD_CLASH ? 3 : 1);
   if (c == BOTH_ARMS || c == ONE_ARM) {
      special(&p, 9, 39);
      compare(&p, 9);
      open_block(&p);
      zero(&p, 4);
      other_block(&p);
      zero(&p, c == ONE_ARM ? 6 : 4);
      close_block(&p);
   }
   if (c == LEAVES) {
      const size_t out = jump(&p);
      land(&p, out, 200);
   }
   if (c != CONSTANTS && c != UNTOUCHED && c != CLASH && c != BOTH_ARMS && c != ONE_ARM)
      zero(&p, 4);
   if (c == TWO_COLOURS)
      store(&p, 48, 4);
   store(&p, c == OTHER_CLASS ? 2 : 12, c == UNTOUCHED ? 30 : 4);
   land(&p, second, 0);
   close_block(&p);
   release(&p, c == RELEASES_ALL ? 0x2fc : c == OTHER_RELEASE ? 513 : 512);
   if (c != CUT)
      PUT(&p, end, F({0, 0}), F({0, 3}, {1, 39}));
   return p;
}

/* The instructions but NOPs that wait for nothing, and the pixel classes. */
static unsigned
list(const struct program *p, enum agx3_mnemonic *names, uint64_t *classes, unsigned max)
{
   const agx3_table *table = p->agx3c ? &agx3c_table : &agx3b_table;
   struct isim_halves_instr i;
   unsigned n = 0;
   size_t pc = 0;
   for (; isim_halves_at(p->agx3c, p->b, p->n, pc, &i); pc += i.size) {
      uint64_t f[AGX3_MAX_FIELDS];
      const int32_t form = agx3_decode(table, p->b + pc, i.size, AGX3_MN_NONE, f);
      CHECK(form >= 0 && n < max);
      const enum agx3_mnemonic mnemonic = table->forms[form].mnemonic;
      if (mnemonic == AGX3_MN_nop && !f[ISIM_NOP_WAITS])
         continue;
      classes[n] = mnemonic == AGX3_MN_pixwait || mnemonic == AGX3_MN_pixrel
                      ? f[ISIM_PIXEL_CLASSES] : 0;
      names[n++] = mnemonic;
   }
   CHECK(pc == p->n);
   return n;
}

static void
test_joined(bool agx3c, enum change c, const enum agx3_mnemonic *want, unsigned count,
            uint64_t last)
{
   struct program p = build(agx3c, c);
   const char *why = NULL;
   const int joined = isim_join_halves(agx3c, p.b, p.n, &why);
   if (joined != 1)
      fprintf(stderr, "change %u: %s\n", c, why);
   CHECK(joined == 1);

   enum agx3_mnemonic names[64];
   uint64_t classes[64];
   const unsigned n = list(&p, names, classes, ARRAY_SIZE(names));
   CHECK(n == count);
   unsigned releases = 0;
   for (unsigned i = 0; i < n; i++) {
      CHECK(names[i] == want[i]);
      /* The coverage is given back behind the mask, all else at the end. */
      if (names[i] == AGX3_MN_pixrel) {
         CHECK(classes[i] == (releases ? last : ISIM_PIXEL_COVERAGE));
         CHECK(names[i - 1] == (releases ? AGX3_MN_lstcol : AGX3_MN_nop));
         releases++;
      }
   }
   CHECK(releases == 2);

   /* It reads the register still, but there is no choice left. */
   CHECK(isim_join_halves(agx3c, p.b, p.n, &why) == -1);
}

static void
test_left_alone(bool agx3c, enum change c, int result, const char *reason)
{
   struct program p = build(agx3c, c);
   const struct program before = p;
   const char *why = NULL;
   const int got = isim_join_halves(agx3c, p.b, p.n, &why);
   if (got != result || (reason && !strstr(why, reason)))
      fprintf(stderr, "change %u: %d, %s\n", c, got, why ? why : "-");
   CHECK(got == result);
   CHECK(!reason || strstr(why, reason));
   CHECK(!memcmp(&before, &p, sizeof(p)));
}

#define M(name) AGX3_MN_##name
#define START   M(rld), M(icmp)
#define CHOICE  M(pixwait)
#define COVER   M(clr), M(copy), M(pixwait), M(movmsk), M(nop), M(pixrel)
#define COLOUR  M(pixwait), M(lstcol)
#define FINISH  M(pixrel), M(end)
#define JOINED(agx3c, c, last, ...) \
   test_joined(agx3c, c, (const enum agx3_mnemonic[]){__VA_ARGS__}, \
               ARRAY_SIZE(((const enum agx3_mnemonic[]){__VA_ARGS__})), last)

int
main(void)
{
   for (unsigned agx3c = 0; agx3c < 2; agx3c++) {
      JOINED(agx3c, PLAIN, 524, START, CHOICE, COVER, M(clr), COLOUR, FINISH);
      JOINED(agx3c, CONSTANTS, 524, START, M(clr), CHOICE, COVER, M(clr), COLOUR, FINISH);
      JOINED(agx3c, TWO_COLOURS, 572, START, CHOICE, COVER, M(clr), COLOUR, COLOUR, FINISH);
      JOINED(agx3c, RELEASES_ALL, 0x2fc, START, CHOICE, COVER, M(clr), COLOUR, FINISH);
      JOINED(agx3c, UNTOUCHED, 524, START, CHOICE, COVER, COLOUR, FINISH);
      JOINED(agx3c, BOTH_ARMS, 524, START, CHOICE, COVER, M(rld), M(icmp), M(cndst), M(clr),
             M(cndef), M(clr), M(cndend), COLOUR, FINISH);
      JOINED(agx3c, NO_THIRD, 524, START, CHOICE, COVER, M(smp), M(clr), COLOUR, FINISH);
      JOINED(agx3c, NESTED, 524, START, CHOICE, M(clr), M(rld), M(icmp), M(cndst), M(bn), M(clr),
             M(cndend), M(copy), M(pixwait), M(movmsk), M(nop), M(pixrel), M(clr), COLOUR, FINISH);

      test_left_alone(agx3c, WHOLE, 0, NULL);
      test_left_alone(agx3c, CLASH, -1, "reads a register of the first");
      test_left_alone(agx3c, STAGED_CLASH, -1, "reads a register of the first");
      test_left_alone(agx3c, THIRD_CLASH, -1, "reads a register of the first");
      test_left_alone(agx3c, ONE_ARM, -1, "reads a register of the first");
      test_left_alone(agx3c, MANY_CONSTANTS, -1, NULL);
      test_left_alone(agx3c, BEHIND, -1, "at the start");
      test_left_alone(agx3c, TWICE, -1, "at the start");
      test_left_alone(agx3c, MISPLACED, -1, "choice");
      test_left_alone(agx3c, LEAVES, -1, "bn");
      test_left_alone(agx3c, OTHER_CLASS, -1, "coverage and the colour");
      test_left_alone(agx3c, STORES_FIRST, -1, "coverage and the colour");
      test_left_alone(agx3c, OTHER_RELEASE, -1, "release");
      test_left_alone(agx3c, NOT_KNOWN, -1, "itrcoords");
      test_left_alone(agx3c, CUT, -1, "before its end");
   }
   printf("hk_isim_halves: %u programs in both encodings\n", CHANGES);
   return 0;
}
