/*
 * Copyright 2026 Aurora Silicon
 *
 * SPDX-License-Identifier: MIT
 */

#include "nir_opt_varyings_test.h"

/* A mesh shader can write all of its vertices with one store in a loop. The
 * value is then the same in all invocations of the workgroup, but it can be
 * another one for each vertex, so the fragment shader input has to be
 * interpolated as the fragment shader says.
 */

namespace {

class nir_opt_varyings_test_mesh_loop : public nir_opt_varyings_test {
 public:
   /* for (i = 0; i < 40; i++) out[i] = vertex_values ? data[i] : data[0]; */
   void setup(bool vertex_values, bool always_interpolate, unsigned interp)
   {
      if (always_interpolate) {
         options.io_options = (nir_io_options)
            (options.io_options | nir_io_always_interpolate_convergent_fs_inputs);
      }

      create_shaders(MESA_SHADER_MESH, MESA_SHADER_FRAGMENT);

      nir_def *first = nir_load_push_constant(b1, 1, 32, nir_imm_int(b1, 0),
                                              .range = 160);
      nir_variable *counter =
         nir_local_variable_create(b1->impl, glsl_uint_type(), "i");
      nir_store_var(b1, counter, nir_imm_int(b1, 0), 0x1);
      nir_push_loop(b1);
      {
         nir_def *i = nir_load_var(b1, counter);
         nir_break_if(b1, nir_uge_imm(b1, i, 40));

         nir_def *value = first;
         if (vertex_values)
            value = nir_load_push_constant(b1, 1, 32, nir_imul_imm(b1, i, 4),
                                           .range = 160);

         nir_io_semantics sem = {0};
         sem.location = VARYING_SLOT_VAR0;
         sem.num_slots = 1;
         nir_store_per_vertex_output(b1, value, i, nir_imm_int(b1, 0),
                                     .write_mask = 0x1,
                                     .src_type = nir_type_float32,
                                     .io_semantics = sem);
         nir_store_var(b1, counter, nir_iadd_imm(b1, i, 1), 0x1);
      }
      nir_pop_loop(b1, NULL);
      NIR_PASS(_, b1->shader, nir_lower_vars_to_ssa);

      store_output(b2, (gl_varying_slot)FRAG_RESULT_DATA0, 0, nir_type_float32,
                   load_input(b2, VARYING_SLOT_VAR0, 0, nir_type_float32, 0,
                              interp),
                   0, false);
   }

   /* The mode with which the fragment shader reads its input. */
   glsl_interp_mode input_mode()
   {
      nir_foreach_block(block, b2->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_input)
               return INTERP_MODE_FLAT;
            if (intr->intrinsic == nir_intrinsic_load_interpolated_input)
               return (glsl_interp_mode)nir_intrinsic_interp_mode(
                  nir_def_as_intrinsic(intr->src[0].ssa));
         }
      }

      ADD_FAILURE() << "the fragment shader reads no input";
      return INTERP_MODE_NONE;
   }
};

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_perspective)
{
   setup(true, false, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_SMOOTH);
}

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_perspective_always_interpolate)
{
   setup(true, true, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_SMOOTH);
}

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_noperspective)
{
   setup(true, false, INTERP_LINEAR_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_NOPERSPECTIVE);
}

/* If all vertices get the same value, any mode gives it. */
TEST_F(nir_opt_varyings_test_mesh_loop, equal_values_become_flat)
{
   setup(false, false, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_FLAT);
}

}
