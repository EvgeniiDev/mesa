/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fragment programs that Apple's compiler splits in two halves.
 *
 * Apple's driver can have the hardware run an opaque fragment that updates its
 * coverage twice: first to settle which samples it keeps, then, once hidden
 * surfaces are gone, to shade the rest. Special register 42 tells the runs
 * apart. Where the shading is long enough to be worth it, Apple's compiler
 * makes the whole program one if/else on that register: the coverage update
 * with its depth test and discard, else the shading and the colour stores.
 *
 * This driver runs a fragment once. A split program then does only one half: it
 * stores its colour without a depth test, over whatever is nearer. Joining the
 * halves gives what Apple's compiler makes of a shorter fragment: the coverage
 * update, its release, the shading, and one release of all other pixel classes.
 *
 * The halves are made for different runs, so the second cannot count on a
 * register of the first. Constants that both use can be loaded before the
 * choice, though, and the first half may overwrite them, so they are loaded
 * again between the halves. Anything else that the second half reads before it
 * writes it must be a register that the first half leaves alone. This is
 * checked, and a program that breaks it is refused.
 *
 * Only the instruction tables are used here, so a host build can test it.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "hk_isim_tiles.h"

/* RLD: register number, and file 7 for the special ones. */
#define ISIM_RLD_NUMBER 21
#define ISIM_RLD_FILE   23
#define ISIM_SR_HALF    42
/* PIXWAIT and PIXREL: pixel classes. 1 is the coverage update's, the pairs
 * from 4 up are the colours', and 512 is the program's own. */
#define ISIM_PIXEL_CLASSES  14
#define ISIM_PIXEL_COVERAGE 1
#define ISIM_PIXEL_COLOUR   0xfc
#define ISIM_PIXEL_PROGRAM  512
/* B and BN: distance from the branch in bytes. CNDST and CNDEND: levels they
 * open and end. NOP: the first of the result slots it waits for. */
#define ISIM_BRANCH_DISTANCE 0
#define ISIM_CNDST_LEVELS    12
#define ISIM_CNDEND_LEVELS   10
#define ISIM_NOP_WAITS       2

struct isim_halves_instr {
   size_t pc;
   signed size;
   const char *name;
};

static inline bool
isim_halves_at(bool agx3c, const uint8_t *code, size_t size, size_t pc,
               struct isim_halves_instr *i)
{
   *i = (struct isim_halves_instr){.pc = pc};
   if (pc >= size)
      return false;
   i->size = agx3c ? agx3c_instr_length(code + pc, size - pc, &i->name)
                   : agx3b_instr_length(code + pc, size - pc, &i->name);
   return i->size > 0 && i->name;
}

/* A display name may carry trailing padding. */
static inline bool
isim_halves_is(const struct isim_halves_instr *i, const char *mnemonic)
{
   const size_t n = strlen(mnemonic);
   return !strncmp(i->name, mnemonic, n) && (!i->name[n] || i->name[n] == ' ');
}

/* The registers of an instruction, one bit per 16-bit half: the general ones,
 * the staging ones, and the flags behind them. */
#define ISIM_REGS_FILE  512
#define ISIM_REGS_FLAGS (2 * ISIM_REGS_FILE)
#define ISIM_REGS_WORDS (ISIM_REGS_FLAGS / 64 + 1)
#define ISIM_FLAG_TRUE  6

struct isim_regs {
   uint64_t bits[ISIM_REGS_WORDS];
};

static inline bool
isim_regs_add(struct isim_regs *r, unsigned file, uint64_t first, unsigned count)
{
   if (first + count > (file == ISIM_REGS_FLAGS ? ISIM_FLAG_TRUE : ISIM_REGS_FILE))
      return false;
   for (unsigned h = file + first; h < file + first + count; h++)
      r->bits[h / 64] |= UINT64_C(1) << (h % 64);
   return true;
}

/* A name in a list of them, set apart by spaces. */
static inline bool
isim_halves_in(const struct isim_halves_instr *i, const char *names)
{
   while (*names) {
      const size_t n = strcspn(names, " ");
      if (!strncmp(i->name, names, n) && (!i->name[n] || i->name[n] == ' '))
         return true;
      names += n + strspn(names + n, " ");
   }
   return false;
}

/* Where instructions name their operands. An operand has a field for its kind
 * and the others around it: the register seven before, the staging register
 * four before, the size right behind. A row holds for both encodings: a field
 * that one of them lacks reads as no operand there. */
struct isim_operands {
   const char *names;
   uint8_t dest, src[6];
   uint8_t flag;  /* the field with the number of a flag that is read */
   uint8_t mask;  /* the field with the components of what 9 names */
   uint8_t pair;  /* the source that is two in a row, a pixel's x and y */
   bool wide;     /* the sizes do not say all: count the most there can be */
};

#define ISIM_WIDE_HALVES 16

static const struct isim_operands isim_operand_table[] = {
   /* One result, up to four sources. */
   {"clr ldimm set", 9},
   {"copy rld flt2int cbs ft1 inv rev itrcoords f32fastdivstep1 "
    "qRedAND qRedOR qRedXOR qRediadd qRedsmax qRedsmin qRedumax qRedumin "
    "sRedAND sRedOR sRedXOR sRediadd sRedsmax sRedsmin sRedumax sRedumin", 9, {23}},
   {"qRedf16add qRedf16mul sRedf16add sRedf16mul", 9, {24}},
   {"f32dfdx f32dfdy f32exp2 f32log2 f32rint f32rsqrt f32sinc f32sqrtstep int2flt normflt "
    "qRedf32add qRedf32mul qRedfmax qRedfmin sRedf32add sRedf32mul sRedfmax sRedfmin", 9, {25}},
   {"bit_and bit_andc bit_nand bit_nandc bit_or bit_orc bit_nor bit_norc bit_xor bit_xnor "
    "shfl quadshfl quadbfly quadshftdn quadshftup simdbcast simdbfly simdshftdn simdshftup",
    9, {23, 37}},
   {"cmsk iadd iadd32 iadd64 isub isub32 isub64 sra srau quadiballot simdiballot", 9, {23, 38}},
   {"fltnorm quadfballot simdfballot packhfp8", 9, {23, 40}},
   {"f16add f16mul", 9, {24, 41}},
   {"f32interp", 9, {25, 39}},
   {"f32add f32rcp f32div", 9, {25, 42}},
   {"simdshffdn simdshffup pack_smpir pack_imgwir", 9, {23, 37, 51}},
   {"sll sllu srl srlu extract", 9, {23, 38, 52}},
   {"imadd imadd32 imadd64 imsub imsub32 imsub64", 9, {23, 38, 53}},
   {"cem_calc", 9, {23, 40, 57}},
   {"f16fma", 9, {24, 41, 58}},
   {"f32fma f32powr", 9, {25, 42, 59}},
   {"pack", 9, {23, 40, 57, 74}},
   {"f16fmashffdn f16fmashffup", 9, {24, 41, 58, 72}},
   {"f32mul f32fmashffdn f32fmashffup", 9, {25, 42, 59, 73}},
   {"iseli16 iseli32", 9, {23, 38, 53, 67}},
   {"fseli16 fseli32", 9, {23, 40, 57, 71}},
   {"iself16 iself32", 9, {25, 40, 55, 72}},
   {"fself16 fself32", 9, {25, 42, 59, 76}},
   {"seli16 seli32", 9, {23, 37}, .flag = 43},
   {"self16 self32", 9, {25, 42}, .flag = 51},
   /* Several results in a row. */
   {"unpack", 9, {25}},
   {"ldcfr", 9, {23}},
   {"pixinfo", 9, {37, 51, 66}, .pair = 37},
   {"lldcol", 9, {37, 51, 65}, .mask = 26, .pair = 37},
   {"ldtps", 9, {23}, .mask = 54},
   {"ldtg ldscs", 9, {23, 38, 53}, .mask = 68},
   {"lddev", 9, {23, 38, 53}, .mask = 73},
   {"smp", 9, {23, 37, 89, 103, 118, 132}, .mask = 75},
   {"edgechk", 9, {23, 38, 53}, .wide = true},
   {"vseli32", 9, {23, 38, 52}, .wide = true},
   {"unpackhfp8", 9, {25}, .wide = true},
   {"atomicdev atomictg", 9, {23, 37, 52, 67}, .wide = true},
   /* The result is a flag, or has its place by the first field. */
   {"icmp", 0, {9, 24}},
   {"fcmp", 0, {9, 26}},
   {"selp16 selp32", 0, {11, 25}, .flag = 31},
   {"iselp16 iselp32", 0, {11, 26, 41, 55}},
   {"fselp16 fselp32", 0, {11, 28, 45, 59}},
   {"sel", 0, {42, 59}, .flag = 68},
   {"isel", 0, {42, 57, 72, 89}},
   {"fsel", 0, {42, 59, 76, 93}},
   /* No result; what 9 names is read. */
   {"lstcol", 0, {9, 37, 51, 65}, .mask = 26, .pair = 37},
   {"sttps", 0, {9, 23}, .mask = 54},
   {"sttg stscs", 0, {9, 23, 38, 53}, .mask = 68},
   {"stdev", 0, {9, 23, 38, 53}, .mask = 71},
   {"movmsk", 0, {9}},
   {"depthf", 0, {9}},
   {"imgwblk", 0, {9, 45, 59}, .wide = true},
   {"imgwci", 0, {9, 85, 99}, .wide = true},
   {"cndst cndlt cndef cndcf", .flag = 1},
   {"cndend b bn nop pixwait pixrel barrier"},
};

/* What cannot stand in a half, and why. */
static const struct {
   const char *names, *why;
} isim_refused_table[] = {
   {"end", "the program's end inside a half"},
   {"bl cndcall cndret dbgrtn incStk srsave srrestore", "a call, which has registers of its own"},
   {"intersect_ray continue_ray update_bvh update_node", "a ray that is traced"},
   {"f16matmad4x4 f16matmad8x8 f32matmad4x4 f32matmad8x8 fGeMM16x16x16 iGeMM16x16x16",
    "a matrix, which has its registers in rows"},
   {"allocate_uvb uvst uvsw ldshdr msg", "an instruction of a vertex or mesh program"},
   {"brk yield setProfileCtl specLM specTPR", "an instruction for the system"},
};

/* What has a row above that no program of Apple's compiler has shown to be right:
 * none that has it was at hand, or the one that has it leaves open where the
 * result ends. A row that counts too little draws wrong without a word, so these
 * are refused by name. To take a name out here and in the test, check its row
 * against such a program first: that nothing is read which was never written,
 * that no value is overwritten which is still needed, and that the half behind
 * each result can hold another value. One encoding does not stand for the other:
 * first what neither has shown, then what AGX3B and AGX3C have not. */
static const char isim_unproven[] =
   "atomictg bit_nandc bit_norc cndcf edgechk f32fmashffdn imgwblk ldscs ldtg "
   "ldtps pack_imgwir quadiballot set shfl sRedf16add sRedfmin sRedumin srlu "
   "sttg sttps";
static const char *const isim_unproven_in[2] = {
   "imgwci imsub inv qRedsmin simdshffdn sRedsmin stscs",
   "f32div f32fastdivstep1 fselp32 imsub32 imsub64 iselp32 packhfp8 qRedf16mul "
   "self16 self32 seli32 selp16 selp32 unpackhfp8 vseli32",
};

static inline bool
isim_halves_unproven(bool agx3c, const struct isim_halves_instr *i)
{
   return isim_halves_in(i, isim_unproven) || isim_halves_in(i, isim_unproven_in[agx3c]);
}

/* The halves of a value by the field of its size: 0 is 8 bits, 1 is 16. */
static inline unsigned
isim_size_halves(uint64_t size)
{
   return !size ? 1 : size <= 4 ? 1u << (size - 1) : 0;
}

/* Add an operand's halves, as many as given or else what its size says; wide:
 * at least that many, as far as the file goes. False for an unknown kind or
 * size. */
static inline bool
isim_operand_regs(const uint64_t *f, unsigned kind, unsigned halves, bool wide,
                  struct isim_regs *regs)
{
   const unsigned file = f[kind] == 5 ? ISIM_REGS_FILE : 0;
   const uint64_t first = f[kind] == 5 ? f[kind - 4] : f[kind - 7];
   if (!halves)
      halves = isim_size_halves(f[kind + 1]);
   if (wide && first < ISIM_REGS_FILE)
      halves = MIN2(MAX2(halves, ISIM_WIDE_HALVES), ISIM_REGS_FILE - first);
   switch (f[kind]) {
   case 0: /* none */
   case 1: /* an immediate */
   case 3: /* a uniform */
   case 6: /* a coefficient */
   case 7: /* a special register */
      return true;
   case 2:
   case 5:
      return halves && isim_regs_add(regs, file, first, halves);
   default: /* a spill */
      return false;
   }
}

/* What an instruction reads at most, what it writes at most, and what of that
 * it surely writes in whole; f gets its fields. False if that is not known. A
 * flag that is always true is no register. */
static inline bool
isim_instr_regs(bool agx3c, const uint8_t *code, const struct isim_halves_instr *i,
                struct isim_regs *reads, struct isim_regs *writes, struct isim_regs *sure,
                uint64_t f[AGX3_MAX_FIELDS])
{
   const struct isim_operands *o = NULL;
   for (unsigned n = 0; n < ARRAY_SIZE(isim_operand_table) && !o; n++) {
      if (isim_halves_in(i, isim_operand_table[n].names))
         o = &isim_operand_table[n];
   }
   memset(reads, 0, sizeof(*reads));
   memset(writes, 0, sizeof(*writes));
   memset(sure, 0, sizeof(*sure));
   if (!o || agx3_decode(agx3c ? &agx3c_table : &agx3b_table, code + i->pc, i->size,
                         AGX3_MN_NONE, f) < 0)
      return false;

   unsigned dest = o->dest, flag = 0;
   if (isim_halves_in(i, "icmp")) {
      flag = 31;
   } else if (isim_halves_in(i, "fcmp")) {
      flag = 35;
   } else if (isim_halves_in(i, "selp16 selp32 fselp16 fselp32 iselp16 iselp32")) {
      if (f[0] != 1)
         return false;
      flag = 1;
   } else if (isim_halves_in(i, "sel fsel isel")) {
      /* A register, one that can be a staging register, or a flag. */
      if (f[0] > 2)
         return false;
      dest = f[0] == 0 ? 10 : f[0] == 1 ? 24 : 0;
      flag = f[0] == 2 ? 32 : 0;
   }
   if ((flag && (!isim_regs_add(writes, ISIM_REGS_FLAGS, f[flag], 1) ||
                 !isim_regs_add(sure, ISIM_REGS_FLAGS, f[flag], 1))) ||
       (o->flag && f[o->flag] != ISIM_FLAG_TRUE &&
        !isim_regs_add(reads, ISIM_REGS_FLAGS, f[o->flag], 1)))
      return false;

   /* The values in a row that field 9 names: as many as the mask has bits (that of
    * PIXINFO is not in both encodings), the three coefficients of an input, the
    * four components of a packed colour (three without alpha), both bytes of a
    * half that are made numbers. A cube's first step gives the major axis in a
    * word and the face in the half behind it, whatever its size says; the half
    * behind that may go with them. Colours of 8 bits stand two in a half, so two
    * that FLTNORM packs take one half, and two of 16 bits take two; its size is
    * the same for both. */
   const bool sample = isim_halves_in(i, "smp"), cube = isim_halves_in(i, "cem_calc") && !f[75];
   const unsigned unit = isim_size_halves(f[10]);
   unsigned most = 0, least = 0;
   if (o->mask) {
      most = least = util_bitcount64(f[o->mask]) * unit;
      if (!most)
         return false;
      if (!f[10] && isim_halves_in(i, "lstcol lldcol"))
         least = DIV_ROUND_UP(least, 2);
      if (sample && f[142]) /* whether its pages were there, in a word */
         most += 3;
   } else if (isim_halves_in(i, "pixinfo") && f[26]) {
      most = least = util_bitcount64(f[26]) * unit;
   } else if (isim_halves_in(i, "ldcfr")) {
      most = least = 3 * unit;
   } else if (cube) {
      most = 4;
      least = 3;
   } else if (isim_halves_in(i, "normflt") && f[41]) {
      most = least = 2 * unit;
   } else if (isim_halves_in(i, "fltnorm") && f[59]) {
      const bool bits16 = f[58] == 2 || f[58] == 3;
      const bool bits8 = f[58] < 2 || f[58] == 4 || f[58] == 6;
      most = bits8 ? 1 : 2;
      least = bits16 ? 2 : 1;
   } else if (isim_halves_in(i, "unpack")) {
      most = 4 * unit;
      least = (f[40] ? 3 : 4) * unit;
   }
   if (dest && f[dest]) {
      if (f[dest] != 2 && f[dest] != 5)
         return false;
      if (!isim_operand_regs(f, dest, most, o->wide, writes) ||
          (!o->wide && (most || f[dest + 1]) &&
           !isim_operand_regs(f, dest, least, false, sure)))
         return false;
   }

   /* A sample takes its coordinates from staging registers in a row, two but
    * for a 1D texture (kind 0), the mask update a word, the depth a word behind that of the mask,
    * the stencil one more, a store the values above. */
   const unsigned first = sample                         ? (f[76] ? 4 : 2)
                          : isim_halves_in(i, "movmsk") ? 2
                          : isim_halves_in(i, "depthf") ? (f[26] ? 6 : 4)
                          : o->dest                     ? 0
                                                        : least;
   for (unsigned n = 0; n < ARRAY_SIZE(o->src) && o->src[n]; n++) {
      const unsigned k = o->src[n];
      const unsigned halves = k == o->pair ? 2 * isim_size_halves(f[k + 1]) : n ? 0 : first;
      if (!isim_operand_regs(f, k, halves, o->wide, reads))
         return false;
   }
   /* Behind them stand what the kind of sample asks for: the third coordinate
    * or the sample's number, or the reference it compares with; a word packed of
    * the level or its bias, the layer, the face and the offset; and the three
    * derivatives each way. A lowest level takes either of the first two. A cube
    * (kind 4) has two coordinates and its face. */
   if (sample && f[23] == 5) {
      const bool lowest = f[140] >= 2, derivatives = f[139] == 5;
      const bool third = (f[76] >= 2 && f[76] != 4) || f[143] || lowest;
      const bool word = (f[139] >= 3 && !derivatives) || f[76] >= 4 || f[77] >= 2 ||
                        f[141] >= 2 || lowest;
      if ((third && !isim_regs_add(reads, ISIM_REGS_FILE, f[19] + 4, 2)) ||
          (word && !isim_regs_add(reads, ISIM_REGS_FILE, f[19] + 6, 2)) ||
          (derivatives && !isim_regs_add(reads, ISIM_REGS_FILE, f[19] + 8, 12)))
         return false;
   }
   return true;
}

/* Walk code[start, end), a piece whose if/else blocks are whole. Adds what it
 * writes to `writes`, and to `needs` what it reads that is neither in `has`
 * nor written before in the piece on every way there. A write inside a block
 * counts behind it only if both of its arms make it. Returns the name of an
 * instruction that is not known or cannot stand here, or the reason, or NULL. */
static inline const char *
isim_piece_regs(bool agx3c, const uint8_t *code, size_t start, size_t end,
                struct isim_regs has, struct isim_regs *needs, struct isim_regs *writes)
{
   struct {
      struct isim_regs before, first, left;
      bool other;
   } level[16];
   unsigned levels = 0;
   uint64_t f[AGX3_MAX_FIELDS];
   struct isim_halves_instr i;

   for (size_t pc = start; pc < end; pc += i.size) {
      if (!isim_halves_at(agx3c, code, end, pc, &i))
         return "bytes that are no instruction";
      for (unsigned n = 0; n < ARRAY_SIZE(isim_refused_table); n++) {
         if (isim_halves_in(&i, isim_refused_table[n].names))
            return isim_refused_table[n].why;
      }
      struct isim_regs r, w, sure;
      if (isim_halves_unproven(agx3c, &i) ||
          !isim_instr_regs(agx3c, code, &i, &r, &w, &sure, f))
         return i.name;
      for (unsigned b = 0; b < ISIM_REGS_WORDS; b++) {
         needs->bits[b] |= r.bits[b] & ~has.bits[b];
         writes->bits[b] |= w.bits[b];
         has.bits[b] |= sure.bits[b];
      }

      if (isim_halves_is(&i, "b") || isim_halves_is(&i, "bn")) {
         const int64_t to = (int64_t)pc + util_sign_extend(f[ISIM_BRANCH_DISTANCE], 48);
         if (to < (int64_t)start || to > (int64_t)end)
            return i.name;
      } else if (isim_halves_is(&i, "cndst")) {
         for (uint64_t n = 0; n < f[ISIM_CNDST_LEVELS]; n++) {
            if (levels == ARRAY_SIZE(level))
               return i.name;
            level[levels].before = has;
            memset(&level[levels].left, 0xff, sizeof(level[levels].left));
            level[levels++].other = false;
         }
      } else if (isim_halves_is(&i, "cndef")) {
         if (!levels || level[levels - 1].other)
            return i.name;
         level[levels - 1].first = has;
         level[levels - 1].other = true;
         has = level[levels - 1].before;
      } else if (isim_halves_in(&i, "cndlt cndcf")) {
         /* Some leave here, for one level or more: behind the ends, only what
          * was written up to now is written for all. */
         if (!levels)
            return i.name;
         for (unsigned l = 0; l < levels; l++) {
            for (unsigned b = 0; b < ISIM_REGS_WORDS; b++)
               level[l].left.bits[b] &= has.bits[b];
         }
      } else if (isim_halves_is(&i, "cndend")) {
         for (uint64_t n = 0; n < f[ISIM_CNDEND_LEVELS]; n++) {
            if (!levels--)
               return i.name;
            for (unsigned b = 0; b < ISIM_REGS_WORDS; b++) {
               has.bits[b] = level[levels].other
                                ? has.bits[b] & level[levels].first.bits[b]
                                : level[levels].before.bits[b];
               has.bits[b] &= level[levels].left.bits[b];
            }
         }
      }
   }
   return levels ? "a block without an end" : NULL;
}

/* Encode an instruction from its fields, checked by reading it back. Returns
 * its size, 0 if there is none like it. */
#define ISIM_INSTR_BYTES 24
static inline unsigned
isim_halves_compose(const agx3_table *table, enum agx3_mnemonic mnemonic,
                    const uint64_t f[AGX3_MAX_FIELDS], uint8_t out[ISIM_INSTR_BYTES])
{
   uint64_t check[AGX3_MAX_FIELDS];
   for (uint32_t form = table->mnemonic_forms[mnemonic];
        form && form <= table->num_forms && table->forms[form - 1].mnemonic == mnemonic;
        form++) {
      const unsigned size = table->forms[form - 1].size;
      if (size <= ISIM_INSTR_BYTES && agx3_compose(table, form - 1, f, out) &&
          agx3_decode(table, out, size, mnemonic, check) >= 0 &&
          !memcmp(f, check, sizeof(check)))
         return size;
   }
   return 0;
}

/* Join the halves of code[0, size), a fragment main with its helpers, in place.
 * Returns 1 if it was split, 0 if it does not read register 42 and stays as it
 * is, and -1 if it reads it but cannot be joined; `why` then says what is not
 * as expected. */
static inline int
isim_join_halves(bool agx3c, uint8_t *code, size_t size, const char **why)
{
   const agx3_table *table = agx3c ? &agx3c_table : &agx3b_table;
   uint64_t f[AGX3_MAX_FIELDS];
   struct isim_halves_instr i;
   size_t reads = 0, read_pc = 0;
   bool ends = false;

   for (size_t pc = 0; isim_halves_at(agx3c, code, size, pc, &i); pc += i.size) {
      ends |= isim_halves_is(&i, "end");
      if (isim_halves_is(&i, "rld") &&
          agx3_decode(table, code + pc, i.size, AGX3_MN_rld, f) >= 0 &&
          f[ISIM_RLD_FILE] == 7 && f[ISIM_RLD_NUMBER] == ISIM_SR_HALF) {
         read_pc = pc;
         reads++;
      }
   }
   *why = "an instruction before its end is not known";
   if (!ends)
      return -1;
   if (!reads)
      return 0;
   *why = "register 42 is not read once, at the start";
   if (reads != 1 || read_pc)
      return -1;

   /* The control flow that goes: cndst, bn, cndef, bn, cndend. The constants
    * before it: CLR and LDIMM read no register. `left` is what the first run
    * leaves in the registers, `has` what the second half is given again. */
   *why = "the start is not the choice between two halves";
   struct isim_halves_instr gone[5];
   struct isim_regs left = {0}, has = {0}, r, w, sure;
   uint8_t constants[32];
   size_t constant_size = 0;
   unsigned compares = 0;
   size_t pc = 0;
   for (;; pc += i.size) {
      if (!isim_halves_at(agx3c, code, size, pc, &i) ||
          !isim_instr_regs(agx3c, code, &i, &r, &w, &sure, f))
         return -1;
      if (isim_halves_is(&i, "cndst"))
         break;
      const bool constant = isim_halves_is(&i, "clr") || isim_halves_is(&i, "ldimm");
      if (constant) {
         if (constant_size + i.size > sizeof(constants))
            return -1;
         memcpy(constants + constant_size, code + pc, i.size);
         constant_size += i.size;
      } else if (isim_halves_is(&i, "icmp")) {
         compares++;
      } else if (pc && !isim_halves_is(&i, "nop") &&
                 !(isim_halves_is(&i, "pixwait") &&
                   f[ISIM_PIXEL_CLASSES] == ISIM_PIXEL_PROGRAM)) {
         return -1;
      }
      for (unsigned b = 0; b < ISIM_REGS_WORDS; b++) {
         left.bits[b] |= w.bits[b];
         has.bits[b] = constant ? has.bits[b] | sure.bits[b] : has.bits[b] & ~w.bits[b];
      }
   }
   if (compares != 1 || f[ISIM_CNDST_LEVELS] != 1)
      return -1;
   gone[0] = i;

   /* Each branch leads over one half, right to the instruction behind it. */
   for (unsigned g = 1; g < 5; g += 2) {
      if (!isim_halves_at(agx3c, code, size, gone[g - 1].pc + gone[g - 1].size, &gone[g]) ||
          !isim_halves_is(&gone[g], "bn") ||
          agx3_decode(table, code + gone[g].pc, gone[g].size, AGX3_MN_bn, f) < 0 ||
          f[ISIM_BRANCH_DISTANCE] <= (uint64_t)gone[g].size ||
          f[ISIM_BRANCH_DISTANCE] >= size - gone[g].pc ||
          !isim_halves_at(agx3c, code, size, gone[g].pc + f[ISIM_BRANCH_DISTANCE],
                          &gone[g + 1]) ||
          !isim_halves_is(&gone[g + 1], g == 1 ? "cndef" : "cndend"))
         return -1;
   }
   if (agx3_decode(table, code + gone[4].pc, gone[4].size, AGX3_MN_cndend, f) < 0 ||
       f[ISIM_CNDEND_LEVELS] != 1)
      return -1;

   /* First the coverage and no colour, then the colour and no coverage. */
   *why = "the halves are not the coverage and the colour";
   const size_t start[2] = {gone[1].pc + gone[1].size, gone[3].pc + gone[3].size};
   uint64_t colour = 0;
   for (unsigned half = 0; half < 2; half++) {
      unsigned covers = 0, stores = 0;
      const size_t end = gone[2 * half + 2].pc;
      for (pc = start[half]; pc < end; pc += i.size) {
         if (!isim_halves_at(agx3c, code, end, pc, &i))
            return -1;
         const bool wait = isim_halves_is(&i, "pixwait");
         if (isim_halves_is(&i, "lldcol") || isim_halves_is(&i, "depthf") ||
             isim_halves_is(&i, "pixrel") || isim_halves_is(&i, "end"))
            return -1;
         if (wait && agx3_decode(table, code + pc, i.size, AGX3_MN_pixwait, f) < 0)
            return -1;
         if (wait && f[ISIM_PIXEL_CLASSES] == ISIM_PIXEL_COVERAGE)
            covers++;
         else if (wait && f[ISIM_PIXEL_CLASSES] &&
                  !(f[ISIM_PIXEL_CLASSES] & ~(uint64_t)ISIM_PIXEL_COLOUR))
            colour |= f[ISIM_PIXEL_CLASSES];
         else if (wait)
            return -1;
         covers += isim_halves_is(&i, "movmsk");
         stores += isim_halves_is(&i, "lstcol");
      }
      if (pc != end || (half ? covers || !stores || !colour : !covers || stores || colour))
         return -1;
   }

   /* The second half may need nothing that the first run has changed. */
   struct isim_regs needs = {0}, unused = {0};
   if ((*why = isim_piece_regs(agx3c, code, start[0], gone[2].pc, has, &unused, &left)) ||
       (*why = isim_piece_regs(agx3c, code, start[1], gone[4].pc, has, &needs, &unused)))
      return -1;
   *why = "the second half reads a register of the first";
   for (unsigned b = 0; b < ISIM_REGS_WORDS; b++) {
      if (needs.bits[b] & left.bits[b])
         return -1;
   }

   /* The one release behind them gives the colours back as well: the second run
    * ends with them, a program that runs once has to say so. */
   *why = "the release behind the halves";
   uint8_t release[ISIM_INSTR_BYTES], between[2 * ISIM_INSTR_BYTES + sizeof(constants)];
   if (!isim_halves_at(agx3c, code, size, gone[4].pc + gone[4].size, &i) ||
       !isim_halves_is(&i, "pixrel") ||
       agx3_decode(table, code + i.pc, i.size, AGX3_MN_pixrel, f) < 0 ||
       !(f[ISIM_PIXEL_CLASSES] & ISIM_PIXEL_PROGRAM) ||
       f[ISIM_PIXEL_CLASSES] & ~(uint64_t)(ISIM_PIXEL_PROGRAM | ISIM_PIXEL_COLOUR))
      return -1;
   f[ISIM_PIXEL_CLASSES] |= colour;
   if (isim_halves_compose(table, AGX3_MN_pixrel, f, release) != (unsigned)i.size)
      return -1;

   /* Between the halves: the release of the coverage, as in a program that is
    * not split, and the constants. Before them, the results that the first half
    * left on their way have to arrive: the mask update reads its register late,
    * and both halves name the same slots. NOP can wait for all of them. */
   f[ISIM_PIXEL_CLASSES] = ISIM_PIXEL_COVERAGE;
   uint64_t wait[AGX3_MAX_FIELDS] = {0};
   static const uint8_t nop[2] = {0x06, 0x00};
   if (agx3_decode(table, nop, sizeof(nop), AGX3_MN_nop, wait) < 0)
      return -1;
   for (unsigned slot = 0; slot < (agx3c ? 8 : 6); slot++)
      wait[ISIM_NOP_WAITS + slot] = 1;
   const unsigned wait_size = isim_halves_compose(table, AGX3_MN_nop, wait, between);
   const unsigned cover_size =
      isim_halves_compose(table, AGX3_MN_pixrel, f, between + wait_size);
   const size_t between_size = wait_size + cover_size + constant_size;
   memcpy(between + wait_size + cover_size, constants, constant_size);

   /* The first half moves up over the choice, which makes room behind it. All
    * its branches are relative and stay inside. */
   const size_t first_size = gone[2].pc - start[0];
   const size_t room = start[1] - gone[0].pc - first_size;
   *why = "no room between the halves";
   if (!wait_size || !cover_size || between_size > room ||
       (room - between_size) % sizeof(nop) || gone[4].size % sizeof(nop))
      return -1;

   uint8_t *at = code + gone[0].pc;
   memmove(at, code + start[0], first_size);
   at += first_size;
   memcpy(at, between, between_size);
   for (at += between_size; at < code + start[1]; at += sizeof(nop))
      memcpy(at, nop, sizeof(nop));
   for (at = code + gone[4].pc; at < code + i.pc; at += sizeof(nop))
      memcpy(at, nop, sizeof(nop));
   memcpy(code + i.pc, release, i.size);
   return 1;
}
