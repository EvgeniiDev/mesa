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

/* Where an instruction names its operands. An operand has a field for its kind
 * and the others around it: the register seven before, the staging register
 * four before, the size right behind. */
struct isim_operands {
   const char *name;
   uint8_t dest, src[6];
};

static const struct isim_operands isim_operand_table[] = {
   /* One result, up to four sources. */
   {"copy", 9, {23}},           {"clr", 9},
   {"ldimm", 9},                {"rld", 9, {23}},
   {"cmsk", 9, {23, 38}},       {"cem_calc", 9, {23, 40, 57}},
   {"bit_and", 9, {23, 37}},    {"bit_andc", 9, {23, 37}},
   {"sll", 9, {23, 38, 52}},    {"srl", 9, {23, 38, 52}},
   {"iadd", 9, {23, 38}},       {"iadd32", 9, {23, 38}},
   {"isub", 9, {23, 38}},       {"isub32", 9, {23, 38}},
   {"imadd", 9, {23, 38, 53}},  {"imadd32", 9, {23, 38, 53}},
   {"f16add", 9, {24, 41}},     {"f16mul", 9, {24, 41}},
   {"f16fma", 9, {24, 41, 58}}, {"f32add", 9, {25, 42}},
   {"f32mul", 9, {25, 42, 59, 73}},
   {"f32fma", 9, {25, 42, 59}}, {"f32powr", 9, {25, 42, 59}},
   {"f32rcp", 9, {25, 42}},     {"f32interp", 9, {25, 39}},
   {"f32dfdx", 9, {25}},        {"f32dfdy", 9, {25}},
   {"f32exp2", 9, {25}},        {"f32log2", 9, {25}},
   {"f32rint", 9, {25}},        {"f32rsqrt", 9, {25}},
   {"f32sinc", 9, {25}},        {"f32sqrtstep", 9, {25}},
   {"int2flt", 9, {25}},        {"normflt", 9, {25}},
   {"flt2int", 9, {23}},        {"fltnorm", 9, {23, 40}},
   {"fself16", 9, {25, 42, 59, 76}}, {"fself32", 9, {25, 42, 59, 76}},
   {"fseli16", 9, {23, 40, 57, 71}}, {"fseli32", 9, {23, 40, 57, 71}},
   {"iself16", 9, {25, 40, 55, 72}}, {"iself32", 9, {25, 40, 55, 72}},
   {"iseli16", 9, {23, 38, 53, 67}}, {"iseli32", 9, {23, 38, 53, 67}},
   {"pack_smpir", 9, {23, 37, 51}},
   /* Several results in a row. */
   {"smp", 9, {23, 37, 89, 103, 118, 132}}, {"lddev", 9, {23, 38, 53}},
   /* The result is a flag, or has its place by the first field. */
   {"icmp", 0, {9, 24}},             {"fcmp", 0, {9, 26}},
   {"fselp16", 0, {11, 28, 45, 59}}, {"iselp16", 0, {11, 26, 41, 55}},
   {"fsel", 0, {42, 59, 76, 93}},    {"isel", 0, {42, 57, 72, 89}},
   /* No result. */
   {"movmsk", 0, {9}}, {"lstcol", 0, {9, 37, 51, 65}},
   {"cndst"}, {"cndlt"}, {"cndef"}, {"cndend"}, {"b"}, {"bn"}, {"nop"},
   {"pixwait"}, {"pixrel"},
};

/* Add an operand's halves: as many as given, or else what its size says, one
 * for 16 bits, two for 32, four for 64. False for an unknown kind or size. */
static inline bool
isim_operand_regs(const uint64_t *f, unsigned kind, unsigned halves,
                  struct isim_regs *regs)
{
   if (!halves && f[kind + 1] <= 3)
      halves = f[kind + 1] == 3 ? 4 : f[kind + 1];
   switch (f[kind]) {
   case 0: /* none */
   case 1: /* an immediate */
   case 3: /* a uniform */
   case 6: /* a coefficient */
   case 7: /* a special register */
      return true;
   case 2:
      return halves && isim_regs_add(regs, 0, f[kind - 7], halves);
   case 5:
      return halves && isim_regs_add(regs, ISIM_REGS_FILE, f[kind - 4], halves);
   default:
      return false;
   }
}

/* What an instruction reads and writes; f gets its fields. False if that is
 * not known. A flag that is always true is no register. */
static inline bool
isim_instr_regs(bool agx3c, const uint8_t *code, const struct isim_halves_instr *i,
                struct isim_regs *reads, struct isim_regs *writes,
                uint64_t f[AGX3_MAX_FIELDS])
{
   const struct isim_operands *o = NULL;
   for (unsigned n = 0; n < ARRAY_SIZE(isim_operand_table) && !o; n++) {
      if (isim_halves_is(i, isim_operand_table[n].name))
         o = &isim_operand_table[n];
   }
   memset(reads, 0, sizeof(*reads));
   memset(writes, 0, sizeof(*writes));
   if (!o || agx3_decode(agx3c ? &agx3c_table : &agx3b_table, code + i->pc, i->size,
                         AGX3_MN_NONE, f) < 0)
      return false;

   unsigned dest = o->dest, flag = 0;
   if (isim_halves_is(i, "icmp")) {
      flag = 31;
   } else if (isim_halves_is(i, "fcmp")) {
      flag = 35;
   } else if (isim_halves_is(i, "fselp16") || isim_halves_is(i, "iselp16")) {
      if (f[0] != 1)
         return false;
      flag = 1;
   } else if (isim_halves_is(i, "fsel") || isim_halves_is(i, "isel")) {
      /* A register, one that can be a staging register, or a flag. */
      if (f[0] > 2)
         return false;
      dest = f[0] == 0 ? 10 : f[0] == 1 ? 24 : 0;
      flag = f[0] == 2 ? 32 : 0;
   }
   if (flag && !isim_regs_add(writes, ISIM_REGS_FLAGS, f[flag], 1))
      return false;
   if ((isim_halves_is(i, "cndst") || isim_halves_is(i, "cndlt") ||
        isim_halves_is(i, "cndef")) &&
       f[1] != ISIM_FLAG_TRUE && !isim_regs_add(reads, ISIM_REGS_FLAGS, f[1], 1))
      return false;

   /* Results of more than one value: a sample and a load give the components of
    * their mask in a row, the first cube step the major axis and the face. */
   const bool sample = isim_halves_is(i, "smp");
   unsigned results = 0;
   if (sample || isim_halves_is(i, "lddev")) {
      results = util_bitcount64(f[sample ? 75 : 73]) * MAX2(f[10], 1);
      if (!results || f[10] > 2)
         return false;
   } else if (isim_halves_is(i, "cem_calc") && !f[75]) {
      results = 3;
   }
   if (dest && ((f[dest] != 2 && f[dest] != 5) ||
                !isim_operand_regs(f, dest, results, writes)))
      return false;

   /* A sample takes its coordinates from staging registers in a row, two at
    * least, the mask update a word, a colour store the components of its mask. */
   unsigned first = 0;
   if (sample)
      first = 4;
   else if (isim_halves_is(i, "movmsk"))
      first = 2;
   else if (isim_halves_is(i, "lstcol"))
      first = DIV_ROUND_UP(util_bitcount64(f[26]) << MIN2(f[10], 2), 2);
   for (unsigned n = 0; n < ARRAY_SIZE(o->src) && o->src[n]; n++) {
      if (!isim_operand_regs(f, o->src[n], n ? 0 : first, reads))
         return false;
   }
   /* Behind them stand what the kind of sample asks for: the third coordinate
    * or the sample's number, or the reference it compares with; a word packed of
    * the level or its bias, the layer, the face and the offset; and the three
    * derivatives each way. A least level takes either of the first two. A cube
    * (kind 4) has two coordinates and its face. */
   if (sample && f[23] == 5) {
      const bool least = f[140] >= 2, derivatives = f[139] >= 5;
      const bool third = (f[76] >= 2 && f[76] != 4) || f[143] || least;
      const bool word = f[139] >= 3 || f[76] >= 4 || f[77] >= 2 || f[141] >= 2 || least;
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
 * instruction that is not known or cannot stand here, or NULL. */
static inline const char *
isim_piece_regs(bool agx3c, const uint8_t *code, size_t start, size_t end,
                struct isim_regs has, struct isim_regs *needs, struct isim_regs *writes)
{
   struct {
      struct isim_regs before, first;
      bool other;
   } level[16];
   unsigned levels = 0;
   uint64_t f[AGX3_MAX_FIELDS];
   struct isim_halves_instr i;

   for (size_t pc = start; pc < end; pc += i.size) {
      if (!isim_halves_at(agx3c, code, end, pc, &i))
         return "bytes that are no instruction";
      struct isim_regs r, w;
      if (!isim_instr_regs(agx3c, code, &i, &r, &w, f))
         return i.name;
      for (unsigned b = 0; b < ISIM_REGS_WORDS; b++) {
         needs->bits[b] |= r.bits[b] & ~has.bits[b];
         writes->bits[b] |= w.bits[b];
         has.bits[b] |= w.bits[b];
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
            level[levels++].other = false;
         }
      } else if (isim_halves_is(&i, "cndef")) {
         if (!levels || level[levels - 1].other)
            return i.name;
         level[levels - 1].first = has;
         level[levels - 1].other = true;
         has = level[levels - 1].before;
      } else if (isim_halves_is(&i, "cndend")) {
         for (uint64_t n = 0; n < f[ISIM_CNDEND_LEVELS]; n++) {
            if (!levels--)
               return i.name;
            for (unsigned b = 0; b < ISIM_REGS_WORDS; b++)
               has.bits[b] = level[levels].other
                                ? has.bits[b] & level[levels].first.bits[b]
                                : level[levels].before.bits[b];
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
   struct isim_regs left = {0}, has = {0}, r, w;
   uint8_t constants[32];
   size_t constant_size = 0;
   unsigned compares = 0;
   size_t pc = 0;
   for (;; pc += i.size) {
      if (!isim_halves_at(agx3c, code, size, pc, &i) ||
          !isim_instr_regs(agx3c, code, &i, &r, &w, f))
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
         has.bits[b] = constant ? has.bits[b] | w.bits[b] : has.bits[b] & ~w.bits[b];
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
