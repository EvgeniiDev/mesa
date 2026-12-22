/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The range tests that select a stage by its group handles must accept exactly
 * the handles that one equality test per handle accepts.
 */
#include "hk_rt_sbt_match.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/macros.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define MAX_HANDLES 64
#define FUZZ_CASES  4000

static uint32_t
rnd(void)
{
   static uint64_t state = 0x9e3779b97f4a7c15ull;
   state ^= state << 13;
   state ^= state >> 7;
   state ^= state << 17;
   return state >> 32;
}

/* A shader that computes `cond` from an unknown `handle`. */
struct program {
   nir_builder b;
   nir_def *handle, *cond;
};

static struct program
program_begin(void)
{
   static const nir_shader_compiler_options options = {0};
   struct program p = {
      .b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                          "sbt match"),
   };
   p.handle = nir_load_global(&p.b, 1, 32, nir_imm_int64(&p.b, 0x10000),
                              .align_mul = 4);
   return p;
}

static void
program_end(struct program *p, nir_def *cond)
{
   p->cond = cond;
   assert(cond->bit_size == 1 && cond->num_components == 1);
   nir_store_global(&p->b, nir_b2i32(&p->b, cond),
                    nir_imm_int64(&p->b, 0x20000), .align_mul = 4,
                    .write_mask = 1);
   nir_validate_shader(p->b.shader, "sbt match");
}

/* What the dispatch did before: an equality test for every handle. */
static nir_def *
one_test_per_handle(nir_builder *b, nir_def *handle, const uint32_t *handles,
                    uint32_t count)
{
   nir_def *cond = NULL;
   for (uint32_t i = 0; i < count; ++i) {
      nir_def *test = nir_ieq_imm(b, handle, handles[i]);
      cond = cond ? nir_ior(b, cond, test) : test;
   }
   return cond ? cond : nir_imm_false(b);
}

static bool
run(const struct program *p, uint32_t handle)
{
   nir_const_value values[4 * MAX_HANDLES + 16];
   assert(p->b.impl->ssa_alloc <= ARRAY_SIZE(values));

   nir_foreach_instr(instr, nir_start_block(p->b.impl)) {
      if (instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         values[load->def.index] = load->value[0];
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
            srcs[i] = &values[alu->src[i].src.ssa->index];
         nir_eval_const_opcode(alu->op, &values[alu->def.index], NULL, 1,
                               alu->src[0].src.ssa->bit_size, srcs, 0);
      } else if (instr == nir_def_instr(p->handle)) {
         values[p->handle->index] = nir_const_value_for_uint(handle, 32);
      }
   }
   return values[p->cond->index].b;
}

struct cost {
   unsigned comparisons, alu;
};

static struct cost
cost_of(const struct program *p)
{
   struct cost cost = {0};
   nir_foreach_instr(instr, nir_start_block(p->b.impl)) {
      if (instr->type != nir_instr_type_alu)
         continue;
      const nir_op op = nir_instr_as_alu(instr)->op;
      cost.alu++;
      cost.comparisons += op == nir_op_ieq || op == nir_op_ult;
   }
   return cost;
}

static bool
contains(const uint32_t *handles, uint32_t count, uint32_t handle)
{
   for (uint32_t i = 0; i < count; ++i) {
      if (handles[i] == handle)
         return true;
   }
   return false;
}

static const uint32_t extremes[] = {
   0, 1, 2, INT32_MAX, (uint32_t)INT32_MAX + 1, UINT32_MAX - 1, UINT32_MAX,
};

/* Compare both forms on every handle, its neighbours and the extremes, and
 * return what the ranges cost. */
static struct cost
check(const uint32_t *handles, uint32_t count)
{
   assert(count <= MAX_HANDLES);
   uint32_t sorted[MAX_HANDLES] = {0};
   memcpy(sorted, handles, count * sizeof(*handles));

   struct program before = program_begin(), after = program_begin();
   program_end(&before, one_test_per_handle(&before.b, before.handle, handles,
                                            count));
   program_end(&after, hk_rt_handle_is_any_of(&after.b, after.handle, sorted,
                                              count));

   uint32_t probes[3 * MAX_HANDLES + ARRAY_SIZE(extremes) + 8], n = 0;
   for (uint32_t i = 0; i < count; ++i) {
      probes[n++] = handles[i] - 1;
      probes[n++] = handles[i];
      probes[n++] = handles[i] + 1;
   }
   for (uint32_t i = 0; i < ARRAY_SIZE(extremes); ++i)
      probes[n++] = extremes[i];
   while (n < ARRAY_SIZE(probes))
      probes[n++] = rnd();

   for (uint32_t i = 0; i < n; ++i) {
      const bool expected = contains(handles, count, probes[i]);
      assert(run(&before, probes[i]) == expected);
      assert(run(&after, probes[i]) == expected);
   }

   /* A run starts at each handle without a predecessor. */
   uint32_t runs = 0;
   for (uint32_t i = 0; i < count; ++i) {
      runs += !contains(handles, i, handles[i]) &&
              (handles[i] == 0 || !contains(handles, count, handles[i] - 1));
   }

   const struct cost old_cost = cost_of(&before), new_cost = cost_of(&after);
   assert(old_cost.comparisons == count);
   assert(new_cost.comparisons == runs);
   assert(new_cost.alu <= old_cost.alu);

   ralloc_free(before.b.shader);
   ralloc_free(after.b.shader);
   return new_cost;
}

#define CHECK(expected_comparisons, ...)                                       \
   do {                                                                        \
      const uint32_t handles[] = {__VA_ARGS__};                                \
      assert(check(handles, ARRAY_SIZE(handles)).comparisons ==                \
             (expected_comparisons));                                          \
   } while (0)

static void
test_sets(void)
{
   const uint32_t none = 0;
   assert(check(&none, 0).comparisons == 0);

   CHECK(1, 0);
   CHECK(1, 1);
   CHECK(1, UINT32_MAX);

   /* Runs, also at both ends of the handles */
   CHECK(1, 1, 2);
   CHECK(1, 1, 2, 3, 4, 5, 6, 7, 8);
   CHECK(1, 0, 1, 2, 3);
   CHECK(1, UINT32_MAX - 2, UINT32_MAX - 1, UINT32_MAX);
   CHECK(1, INT32_MAX, (uint32_t)INT32_MAX + 1);

   /* Gaps stay gaps, and the ends are not neighbours. */
   CHECK(2, 1, 3);
   CHECK(3, 1, 3, 5);
   CHECK(2, 1, 2, 3, 5, 6);
   CHECK(3, 7, 9, 10, 11, 40);
   CHECK(2, 0, UINT32_MAX);
   CHECK(2, UINT32_MAX - 1, UINT32_MAX, 0, 1);

   /* Repeated and in any order, as replayed handles may be */
   CHECK(1, 5, 5, 5);
   CHECK(1, 4, 2, 3, 1);
   CHECK(1, 3, 1, 2, 3, 2, 1);
   CHECK(2, 9, 1, 8, 2, 9, 1);
   CHECK(1, UINT32_MAX, UINT32_MAX - 1, UINT32_MAX);
}

static void
test_range(uint32_t lo, uint32_t hi)
{
   struct program p = program_begin();
   program_end(&p, hk_rt_handle_in_range(&p.b, p.handle, lo, hi));

   const uint32_t ends[] = {lo - 1, lo, lo + 1, hi - 1, hi, hi + 1};
   for (unsigned i = 0; i < ARRAY_SIZE(ends); ++i)
      assert(run(&p, ends[i]) == (lo <= ends[i] && ends[i] <= hi));
   for (unsigned i = 0; i < ARRAY_SIZE(extremes); ++i)
      assert(run(&p, extremes[i]) == (lo <= extremes[i] && extremes[i] <= hi));
   for (unsigned i = 0; i < 64; ++i) {
      const uint32_t handle = rnd();
      assert(run(&p, handle) == (lo <= handle && handle <= hi));
   }

   const bool everything = lo == 0 && hi == UINT32_MAX;
   assert(cost_of(&p).comparisons == !everything);
   ralloc_free(p.b.shader);
}

static void
test_ranges(void)
{
   /* Every pair of extremes, which includes the full range */
   for (unsigned i = 0; i < ARRAY_SIZE(extremes); ++i) {
      for (unsigned j = i; j < ARRAY_SIZE(extremes); ++j)
         test_range(extremes[i], extremes[j]);
   }

   for (unsigned i = 0; i < 1000; ++i) {
      const uint32_t x = rnd(), y = rnd();
      test_range(MIN2(x, y), MAX2(x, y));
   }
}

static void
test_fuzz(void)
{
   for (unsigned i = 0; i < FUZZ_CASES; ++i) {
      /* A narrow window gives runs and repeats, a wide one gives gaps.  One
       * that starts just below 0 has handles at both ends. */
      const uint32_t base = i % 4 == 0   ? 1
                            : i % 4 == 1 ? 0u - rnd() % 32
                            : i % 4 == 2 ? (uint32_t)INT32_MAX - rnd() % 32
                                         : rnd();
      const uint32_t window = 1u << (rnd() % 9);
      const uint32_t count = rnd() % (MAX_HANDLES + 1);

      uint32_t handles[MAX_HANDLES] = {0};
      for (uint32_t j = 0; j < count; ++j)
         handles[j] = base + rnd() % window;
      check(handles, count);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_sets();
   test_ranges();
   test_fuzz();

   /* The usual pipeline: all groups of one shared stage, created in a row */
   uint32_t row[MAX_HANDLES];
   for (uint32_t i = 0; i < MAX_HANDLES; ++i)
      row[i] = i + 1;
   const struct cost cost = check(row, MAX_HANDLES);
   assert(cost.comparisons == 1 && cost.alu == 3);

   glsl_type_singleton_decref();
   puts("hk_rt_sbt_match: ok");
   return 0;
}
