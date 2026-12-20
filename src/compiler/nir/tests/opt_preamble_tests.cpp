// SPDX-License-Identifier: MIT

#include "nir_test.h"
#include "nir_control_flow.h"

class nir_opt_preamble_test : public nir_test {
protected:
   nir_opt_preamble_test() : nir_test("nir_opt_preamble", MESA_SHADER_FRAGMENT)
   {
      out = nir_variable_create(b->shader, nir_var_shader_out, glsl_int_type(), "out");
   }

   nir_variable *out;
   nir_intrinsic_instr *moved_load = nullptr;

   nir_def *load(unsigned offset = 0, bool speculate = false)
   {
      auto access = speculate ? ACCESS_CAN_SPECULATE : (gl_access_qualifier)0;
      nir_def *value = nir_load_ubo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, offset),
                                    access, 4, 0, offset, 4);
      EXPECT_EQ(nir_instr_can_speculate(nir_def_instr(value)), speculate);
      return value;
   }

   void store(nir_def *value) { nir_store_var(b, out, value, 1); }

   void end_loop(nir_loop *loop)
   {
      nir_jump(b, nir_jump_break);
      nir_pop_loop(b, loop);
   }

   static unsigned count(nir_function_impl *impl, nir_intrinsic_op op,
                         nir_intrinsic_instr **found = nullptr)
   {
      unsigned n = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == op) {
               if (found)
                  *found = intr;
               n++;
            }
         }
      }
      return n;
   }

   void run(unsigned moved, unsigned retained, unsigned moved_offset = 0)
   {
      /* Make only loads and phis profitable. In particular, conditions
       * must be cloned as dependencies of reconstructed control flow.
       */
      nir_opt_preamble_options opts = {};
      opts.def_size = [](nir_def *, unsigned *size, unsigned *align, nir_preamble_class *cls) {
         *size = *align = 1;
         *cls = nir_preamble_class_general;
      };
      opts.preamble_storage_size[0] = 16;
      opts.instr_cost_cb = [](nir_instr *instr, const void *) {
         return instr->type == nir_instr_type_phi ||
                (instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ubo)
                   ? 1.0f : 0.0f;
      };
      opts.rewrite_cost_cb = [](nir_def *, const void *) { return 0.0f; };
      opts.avoid_instr_cb = [](const nir_instr *, const void *) { return false; };

      unsigned size[nir_preamble_num_classes] = {};
      nir_validate_shader(b->shader, "before nir_opt_preamble");
      EXPECT_EQ(nir_opt_preamble(b->shader, &opts, size), moved != 0);
      nir_validate_shader(b->shader, "after nir_opt_preamble");
      nir_validate_ssa_dominance(b->shader, "after nir_opt_preamble");

      EXPECT_EQ(count(b->impl, nir_intrinsic_load_ubo), retained);
      EXPECT_EQ(count(b->impl, nir_intrinsic_load_preamble), moved);
      if (b->impl->preamble) {
         nir_function_impl *pre = b->impl->preamble->impl;
         EXPECT_EQ(count(pre, nir_intrinsic_load_ubo, &moved_load), moved);
         EXPECT_EQ(count(pre, nir_intrinsic_store_preamble), moved);
         if (moved_load) {
            EXPECT_EQ(nir_src_as_uint(moved_load->src[1]), moved_offset);
         }
      } else {
         EXPECT_EQ(moved, 0u);
      }
   }
};

TEST_F(nir_opt_preamble_test, first_iteration)
{
   nir_loop *loop = nir_push_loop(b);
   store(load());
   nir_if *nif = nir_push_if(b, nir_load_front_face(b, 1));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, nif);
   store(load(4));
   nir_pop_loop(b, loop);
   run(1, 1);
}

TEST_F(nir_opt_preamble_test, conditional_continue)
{
   nir_loop *loop = nir_push_loop(b);
   nir_loop_add_continue_construct(loop);
   nir_if *nif = nir_push_if(b, nir_load_front_face(b, 1));
   nir_jump(b, nir_jump_continue);
   nir_pop_if(b, nif);
   store(load());
   end_loop(loop);
   run(0, 1);
}

TEST_F(nir_opt_preamble_test, continue_construct)
{
   nir_loop *loop = nir_push_loop(b);
   nir_loop_add_continue_construct(loop);
   nir_if *nif = nir_push_if(b, nir_load_front_face(b, 1));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, nif);
   nir_push_continue(b, loop);
   store(load());
   store(load(4, true));
   nir_pop_loop(b, loop);
   run(1, 1, 4);
}

TEST_F(nir_opt_preamble_test, conditional_demote)
{
   nir_loop *loop = nir_push_loop(b);
   nir_demote_if(b, nir_load_front_face(b, 1));
   store(load());
   end_loop(loop);
   run(0, 1);
}

TEST_F(nir_opt_preamble_test, call)
{
   nir_function *callee = nir_function_create(b->shader, "callee");
   nir_function_impl_create(callee);
   nir_loop *loop = nir_push_loop(b);
   nir_build_call(b, callee, 0, nullptr);
   store(load());
   end_loop(loop);
   run(0, 1);
}

TEST_F(nir_opt_preamble_test, terminate_before_loop)
{
   nir_terminate_if(b, nir_load_front_face(b, 1));
   nir_loop *loop = nir_push_loop(b);
   store(load());
   end_loop(loop);
   run(0, 1);
}

TEST_F(nir_opt_preamble_test, return_before_loop)
{
   nir_if *nif = nir_push_if(b, nir_imm_true(b));
   nir_jump(b, nir_jump_return);
   nir_pop_if(b, nif);
   nir_loop *loop = nir_push_loop(b);
   store(load());
   end_loop(loop);
   run(0, 1);
}

TEST_F(nir_opt_preamble_test, nonuniform_guard)
{
   nir_if *nif = nir_push_if(b, nir_load_front_face(b, 1));
   nir_loop *loop = nir_push_loop(b);
   store(load());
   end_loop(loop);
   nir_pop_if(b, nif);
   run(0, 1);
}

TEST_F(nir_opt_preamble_test, nested_loops)
{
   nir_loop *outer = nir_push_loop(b);
   nir_loop *inner = nir_push_loop(b);
   store(load());
   end_loop(inner);
   store(load(4));
   end_loop(outer);
   run(1, 1);
}

TEST_F(nir_opt_preamble_test, successive_loops)
{
   nir_loop *first = nir_push_loop(b);
   end_loop(first);

   /* A break is local to its loop, but a demote affects later loops. */
   nir_loop *second = nir_push_loop(b);
   store(load());
   nir_demote_if(b, nir_load_front_face(b, 1));
   end_loop(second);
   nir_loop *third = nir_push_loop(b);
   store(load(4));
   end_loop(third);
   run(1, 1);
}

TEST_F(nir_opt_preamble_test, nested_guards)
{
   nir_if *outer = nir_push_if(b, nir_imm_true(b));
   nir_loop *loop = nir_push_loop(b);
   nir_if *inner = nir_push_if(b, nir_imm_false(b));
   nir_jump(b, nir_jump_break);
   nir_push_else(b, inner);
   store(load());
   nir_pop_if(b, inner);
   end_loop(loop);
   nir_pop_if(b, outer);
   run(1, 0);

   /* The break in the then arm must not prevent moving the else arm.
    * The preamble must preserve both guards and omit the loop.
    */
   ASSERT_NE(b->impl->preamble, nullptr);
   nir_function_impl *pre = b->impl->preamble->impl;
   nir_if *first = nir_block_get_following_if(nir_start_block(pre));
   ASSERT_NE(first, nullptr);
   nir_if *second = nir_block_get_following_if(nir_if_first_then_block(first));
   ASSERT_NE(second, nullptr);
   EXPECT_TRUE(nir_src_as_bool(first->condition));
   EXPECT_FALSE(nir_src_as_bool(second->condition));
   ASSERT_NE(moved_load, nullptr);
   EXPECT_EQ(moved_load->instr.block, nir_if_first_else_block(second));
}

TEST_F(nir_opt_preamble_test, two_predecessor_phi)
{
   nir_loop *loop = nir_push_loop(b);
   nir_if *nif = nir_push_if(b, nir_imm_true(b));
   nir_def *x = load();
   nir_push_else(b, nif);
   nir_def *y = nir_imm_int(b, 0);
   nir_pop_if(b, nif);
   store(nir_if_phi(b, x, y));
   end_loop(loop);
   run(1, 0);

   ASSERT_NE(moved_load, nullptr);
   nir_function_impl *pre = b->impl->preamble->impl;
   nir_if *guard = nir_block_get_following_if(nir_start_block(pre));
   ASSERT_NE(guard, nullptr);
   EXPECT_EQ(moved_load->instr.block, nir_if_first_then_block(guard));
   EXPECT_EQ(nir_block_first_instr(nir_impl_last_block(pre))->type, nir_instr_type_phi);
}

TEST_F(nir_opt_preamble_test, loop_header_phi)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_imm_int(b, 1);
   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, nir_loop_predecessor_block(loop), zero);
   nir_phi_instr_add_src(phi, nir_loop_first_block(loop), one);
   nir_builder_instr_insert(b, &phi->instr);
   store(&phi->def);
   nir_pop_loop(b, loop);
   run(0, 0);
}

TEST_F(nir_opt_preamble_test, single_predecessor_phi)
{
   nir_loop *loop = nir_push_loop(b);
   nir_if *nif = nir_push_if(b, nir_imm_true(b));
   nir_jump(b, nir_jump_break);
   nir_push_else(b, nif);
   nir_def *value = nir_imm_int(b, 1);
   nir_pop_if(b, nif);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, nir_if_last_else_block(nif), value);
   nir_builder_instr_insert(b, &phi->instr);
   store(&phi->def);
   end_loop(loop);
   run(0, 0);
}
