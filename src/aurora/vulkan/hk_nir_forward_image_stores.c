/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_forward_image_stores.h"

#include <stdlib.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"
#include "nir_format_convert.h"
#include "util/format/u_format.h"
#include "util/u_dynarray.h"

/*
 * G17P image reads do not observe writes issued earlier in the same shader
 * invocation, whereas Vulkan requires intra-invocation read-after-write
 * visibility. Forward each image's latest store to subsequent loads of the same
 * coordinate and sample via function-local variables (converted through the
 * image format) while leaving the store itself intact.
 */

#define MAX_TRACKED_IMAGES 32

#define ACCESS_MAY_ALIAS (1u << 0)
#define STORE_HAD_PRIOR  (1u << 1)

struct tracked_image {
   nir_variable *image;
   enum pipe_format format;
   enum glsl_sampler_dim dim;
   bool array;
   nir_alu_type type;
   bool is_r64;
   bool indexed;
   bool has_lod;
   bool loaded, stored, mutated, unsupported;

   nir_variable *valid, *coord, *index, *sample, *lod, *value;
};

struct forward_state {
   struct tracked_image images[MAX_TRACKED_IMAGES];
   unsigned count;
   bool overflow;
};

static bool
dim_supported(enum glsl_sampler_dim dim, bool array)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_CUBE:
   case GLSL_SAMPLER_DIM_MS:
      return true;
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_BUF:
      return !array;
   default:
      return false;
   }
}

static unsigned
dim_coordinate_count(enum glsl_sampler_dim dim, bool array)
{
   const unsigned coords = glsl_get_sampler_dim_coordinate_components(dim);
   if (dim == GLSL_SAMPLER_DIM_CUBE)
      return coords;

   return coords + (array ? 1 : 0);
}

static bool
format_is_r64(enum pipe_format format)
{
   return format == PIPE_FORMAT_R64_UINT || format == PIPE_FORMAT_R64_SINT;
}

static bool
access_is_r64(enum pipe_format format, nir_alu_type type)
{
   if (format_is_r64(format))
      return true;

   const nir_alu_type base = nir_alu_type_get_base_type(type);
   return format == PIPE_FORMAT_NONE &&
          nir_alu_type_get_type_size(type) == 64 &&
          (base == nir_type_int || base == nir_type_uint);
}

static bool
format_round_trips(enum pipe_format format)
{
   if (format == PIPE_FORMAT_NONE || (unsigned)format >= PIPE_FORMAT_COUNT)
      return false;

   if (format == PIPE_FORMAT_R11G11B10_FLOAT ||
       format == PIPE_FORMAT_R9G9B9E5_FLOAT || format_is_r64(format))
      return true;

   const struct util_format_description *desc =
      util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       desc->block.width != 1 || desc->block.height != 1 ||
       desc->block.depth != 1 || desc->nr_channels == 0 ||
       desc->nr_channels > 4)
      return false;

   for (unsigned c = 0; c < desc->nr_channels; ++c) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if (ch->size == 0 || ch->size > 32)
         return false;

      switch (ch->type) {
      case UTIL_FORMAT_TYPE_VOID:
      case UTIL_FORMAT_TYPE_UNSIGNED:
      case UTIL_FORMAT_TYPE_SIGNED:
         break;
      case UTIL_FORMAT_TYPE_FLOAT:
         if (ch->size != 16 && ch->size != 32)
            return false;
         break;
      default:
         return false;
      }

      if (c == 0) {
         if (ch->shift != 0)
            return false;
      } else if (ch->shift != desc->channel[c - 1].shift +
                                 desc->channel[c - 1].size) {
         return false;
      }
   }

   if (desc->block.bits > 32) {
      const unsigned bits = desc->channel[0].size;
      if (bits != 8 && bits != 16 && bits != 32)
         return false;
      for (unsigned c = 1; c < desc->nr_channels; ++c) {
         if (desc->channel[c].size != bits)
            return false;
      }
   }

   return true;
}

static bool
format_matches_type(enum pipe_format format, nir_alu_type type)
{
   const nir_alu_type base = nir_alu_type_get_base_type(type);
   if (format == PIPE_FORMAT_R11G11B10_FLOAT ||
       format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return base == nir_type_float;

   const struct util_format_description *desc =
      util_format_description(format);
   bool has_int = false, has_uint = false, has_float = false;
   for (unsigned c = 0; c < desc->nr_channels; ++c) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if (ch->type == UTIL_FORMAT_TYPE_VOID)
         continue;
      if (ch->pure_integer) {
         if (ch->type == UTIL_FORMAT_TYPE_SIGNED)
            has_int = true;
         else if (ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
            has_uint = true;
         else
            return false;
      } else {
         has_float = true;
      }
   }

   if (has_int + has_uint + has_float != 1)
      return false;
   if (has_int)
      return base == nir_type_int;
   if (has_uint)
      return base == nir_type_uint;
   return base == nir_type_float;
}

/* The image variable and, for an array of images, the index into it. Deeper
 * chains are left alone. */
static nir_variable *
image_access_variable(nir_intrinsic_instr *intr, nir_def **index)
{
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   *index = NULL;
   if (!deref)
      return NULL;

   if (deref->deref_type == nir_deref_type_var)
      return deref->var;

   if (deref->deref_type != nir_deref_type_array)
      return NULL;

   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   if (!parent || parent->deref_type != nir_deref_type_var)
      return NULL;

   *index = deref->arr.index.ssa;
   return parent->var;
}

static struct tracked_image *
track_image(struct forward_state *state, nir_variable *image, bool create)
{
   for (unsigned i = 0; i < state->count; ++i) {
      if (state->images[i].image == image)
         return &state->images[i];
   }

   if (!create)
      return NULL;

   if (state->count == MAX_TRACKED_IMAGES) {
      state->overflow = true;
      return NULL;
   }

   state->images[state->count] = (struct tracked_image){.image = image};
   return &state->images[state->count++];
}

static void
gather_access(struct forward_state *state, nir_intrinsic_instr *intr,
              bool create)
{
   nir_def *index;
   nir_variable *image = image_access_variable(intr, &index);
   if (!image) {
      /* An access this pass cannot name may alias a tracked image. */
      state->overflow = true;
      return;
   }

   struct tracked_image *t = track_image(state, image, create);
   if (!t)
      return;

   const bool load = intr->intrinsic == nir_intrinsic_image_deref_load;
   const bool store = intr->intrinsic == nir_intrinsic_image_deref_store;
   if (image->data.bindless) {
      if (!load)
         state->overflow = true;
      t->unsupported = true;
      return;
   }

   if (!load)
      t->mutated = true;

   if (!load && !store) {
      /* Atomics read and write the image memory directly. */
      t->unsupported = true;
      return;
   }

   /* Volatile, coherent, or atomic image reads must reach memory, not a
    * remembered store. Atomic image stores also bypass the PBE path. */
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) | image->data.access;
   if ((load && (access &
                 (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))) ||
       (store && (access & ACCESS_ATOMIC)))
      t->unsupported = true;

   const enum pipe_format format = nir_intrinsic_format(intr);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const nir_alu_type type = load ? nir_intrinsic_dest_type(intr)
                                  : nir_intrinsic_src_type(intr);
   const bool is_r64 = access_is_r64(format, type);
   const unsigned expected_bits = is_r64 ? 64 : 32;
   const nir_def *coord = intr->src[1].ssa;
   const nir_def *sample = intr->src[2].ssa;
   const unsigned lod_src = load ? 3 : 4;
   const nir_def *lod = intr->src[lod_src].ssa;
   const nir_def *value = load ? &intr->def : intr->src[3].ssa;
   const bool valid_comps =
      is_r64 ? (value->num_components >= 1 && value->num_components <= 4)
             : (value->num_components == 4);

   if (!dim_supported(dim, array) || !valid_comps ||
       value->bit_size != expected_bits ||
       nir_alu_type_get_type_size(type) != expected_bits ||
       (index && (index->num_components != 1 || index->bit_size != 32)) ||
       coord->bit_size != 32 ||
       coord->num_components < dim_coordinate_count(dim, array) ||
       (dim == GLSL_SAMPLER_DIM_MS &&
        (sample->num_components != 1 || sample->bit_size != 32)) ||
       lod->num_components != 1 || lod->bit_size != 32)
      t->unsupported = true;

   if (!t->loaded && !t->stored) {
      t->format = format;
      t->dim = dim;
      t->array = array;
      t->type = type;
      t->is_r64 = is_r64;
      t->indexed = index != NULL;
   } else if (t->format != format || t->dim != dim || t->array != array ||
              t->type != type || t->is_r64 != is_r64 ||
              t->indexed != (index != NULL)) {
      t->unsupported = true;
   }

   if (!(is_r64 && format == PIPE_FORMAT_NONE) &&
       (!format_round_trips(format) || !format_matches_type(format, type)))
      t->unsupported = true;

   if (!t->unsupported && (!nir_src_is_const(intr->src[lod_src]) ||
                           nir_src_as_uint(intr->src[lod_src]) != 0))
      t->has_lod = true;

   t->loaded |= load;
   t->stored |= store;
}

static unsigned
coordinate_count(const struct tracked_image *t)
{
   return dim_coordinate_count(t->dim, t->array);
}

static const struct glsl_type *
value_type(const struct tracked_image *t)
{
   switch (nir_alu_type_get_base_type(t->type)) {
   case nir_type_int:
      return t->is_r64 ? glsl_vector_type(GLSL_TYPE_INT64, 4)
                       : glsl_ivec4_type();
   case nir_type_uint:
      return t->is_r64 ? glsl_vector_type(GLSL_TYPE_UINT64, 4)
                       : glsl_uvec4_type();
   default:
      return glsl_vec4_type();
   }
}

static nir_def *
in_bounds(nir_builder *b, const struct tracked_image *t,
          nir_intrinsic_instr *intr, nir_def *coord)
{
   const unsigned n = coordinate_count(t);
   unsigned size_components = n;
   if (t->dim == GLSL_SAMPLER_DIM_CUBE && !t->array)
      size_components -= 1;

   nir_def *deref = intr->src[0].ssa;
   const unsigned lod_src =
      intr->intrinsic == nir_intrinsic_image_deref_load ? 3 : 4;
   nir_def *size = nir_image_deref_size(b, size_components, 32, deref,
                                        intr->src[lod_src].ssa,
                                        .image_dim = t->dim,
                                        .image_array = t->array);

   if (t->dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *z = t->array ? nir_imul_imm(b, nir_channel(b, size, 2), 6)
                            : nir_imm_int(b, 6);
      size = nir_vec3(b, nir_channel(b, size, 0), nir_channel(b, size, 1), z);
   }

   nir_def *result = nir_ball(b, nir_ult(b, coord, size));
   if (t->dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_image_deref_samples(b, 32, deref,
                                                 .image_dim = t->dim,
                                                 .image_array = t->array);
      result = nir_iand(b, result, nir_ult(b, intr->src[2].ssa, samples));
   }

   return result;
}

static void
record_store(nir_builder *b, const struct tracked_image *t,
             nir_intrinsic_instr *intr, nir_def *index, bool robust_images,
             bool had_prior)
{
   b->cursor = nir_after_instr(&intr->instr);

   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coordinate_count(t));
   nir_def *value =
      t->is_r64
         ? nir_vec4(b, nir_channel(b, intr->src[3].ssa, 0),
                    nir_imm_int64(b, 0), nir_imm_int64(b, 0),
                    nir_imm_int64(b, 1))
         : nir_format_unpack_rgba(
              b, nir_format_pack_rgba(b, t->format, intr->src[3].ssa),
              t->format);

   /* A robust store outside the view writes nothing, so it leaves the
    * previous record in place. In fragment shaders, helper and demoted
    * invocations also drop image stores while subsequent image loads still
    * read memory (e.g. for quad derivatives). */
   const bool unconditional =
      !robust_images && b->shader->info.stage != MESA_SHADER_FRAGMENT;
   nir_def *write = robust_images ? in_bounds(b, t, intr, coord)
                                  : nir_imm_true(b);
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      nir_def *active = nir_inot(b, nir_is_helper_invocation(b, 1));
      write = robust_images ? nir_iand(b, write, active) : active;
   }

   /* When this store unconditionally overwrites the record, or when no prior
    * barrier-free store can reach this point (so t->valid is guaranteed false),
    * write the fields directly without loading or blending the old record. */
   if (unconditional || !had_prior) {
      nir_store_var(b, t->valid, write, 0x1);
      nir_store_var(b, t->coord, coord, BITFIELD_MASK(coordinate_count(t)));
      nir_store_var(b, t->value, value, 0xf);
      if (t->indexed)
         nir_store_var(b, t->index, index, 0x1);
      if (t->dim == GLSL_SAMPLER_DIM_MS)
         nir_store_var(b, t->sample, intr->src[2].ssa, 0x1);
      if (t->has_lod)
         nir_store_var(b, t->lod, intr->src[4].ssa, 0x1);
      return;
   }

   nir_store_var(b, t->valid, nir_ior(b, write, nir_load_var(b, t->valid)),
                 0x1);
   nir_store_var(b, t->coord,
                 nir_bcsel(b, write, coord, nir_load_var(b, t->coord)),
                 BITFIELD_MASK(coordinate_count(t)));
   nir_store_var(b, t->value,
                 nir_bcsel(b, write, value, nir_load_var(b, t->value)), 0xf);
   if (t->indexed) {
      nir_store_var(b, t->index,
                    nir_bcsel(b, write, index, nir_load_var(b, t->index)),
                    0x1);
   }
   if (t->dim == GLSL_SAMPLER_DIM_MS) {
      nir_store_var(b, t->sample,
                    nir_bcsel(b, write, intr->src[2].ssa,
                              nir_load_var(b, t->sample)),
                    0x1);
   }
   if (t->has_lod) {
      nir_store_var(b, t->lod,
                    nir_bcsel(b, write, intr->src[4].ssa,
                              nir_load_var(b, t->lod)),
                    0x1);
   }
}

static void
forward_load(nir_builder *b, const struct tracked_image *t,
             nir_intrinsic_instr *intr, nir_def *index)
{
   b->cursor = nir_after_instr(&intr->instr);

   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coordinate_count(t));
   nir_def *match = nir_iand(
      b, nir_load_var(b, t->valid),
      nir_ball(b, nir_ieq(b, coord, nir_load_var(b, t->coord))));
   if (t->indexed)
      match = nir_iand(b, match, nir_ieq(b, index, nir_load_var(b, t->index)));
   if (t->dim == GLSL_SAMPLER_DIM_MS) {
      match = nir_iand(b, match,
                       nir_ieq(b, intr->src[2].ssa,
                               nir_load_var(b, t->sample)));
   }
   if (t->has_lod) {
      match = nir_iand(b, match,
                       nir_ieq(b, intr->src[3].ssa, nir_load_var(b, t->lod)));
   }

   nir_def *stored = nir_trim_vector(b, nir_load_var(b, t->value),
                                     intr->def.num_components);
   nir_def *result = nir_bcsel(b, match, stored, &intr->def);
   nir_def_rewrite_uses_after(&intr->def, result);
}

static bool
is_image_barrier(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_barrier &&
          (nir_intrinsic_memory_modes(intr) & nir_var_image);
}

static int
tracked_image_index(const struct forward_state *state,
                    nir_intrinsic_instr *intr, nir_def **index_out)
{
   nir_def *index;
   nir_variable *image = image_access_variable(intr, &index);
   if (index_out)
      *index_out = index;
   if (!image)
      return -1;

   for (unsigned i = 0; i < state->count; ++i) {
      if (state->images[i].image == image)
         return (int)i;
   }
   return -1;
}

struct candidate_access {
   nir_intrinsic_instr *intr;
   nir_def *index;
};

/* An SSA def defined outside every loop executes at most once per invocation,
 * so it holds a single runtime value across any store/load pair that uses it
 * (even when the accesses themselves live inside a loop). */
static bool
def_is_loop_invariant(const nir_def *def)
{
   if (nir_def_is_undef(def))
      return false;

   nir_block *block = nir_def_block(def);
   if (!block)
      return false;

   for (const nir_cf_node *node = block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return false;
   }
   return true;
}

static void
decompose_offset_32(nir_scalar s, nir_scalar *base_out, uint32_t *offset_out)
{
   uint32_t off = 0;

   s = nir_scalar_chase_movs(s);
   for (unsigned depth = 0; depth < 4 && nir_scalar_is_alu(s); ++depth) {
      if (s.def->bit_size != 32)
         break;

      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(b)) {
            off += (uint32_t)nir_scalar_as_uint(b);
            s = a;
            continue;
         }
         if (nir_scalar_is_const(a)) {
            off += (uint32_t)nir_scalar_as_uint(a);
            s = b;
            continue;
         }
      } else if (op == nir_op_isub) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(b)) {
            off -= (uint32_t)nir_scalar_as_uint(b);
            s = a;
            continue;
         }
      } else if (op == nir_op_ior) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         nir_scalar other, c_s;
         if (nir_scalar_is_const(b)) {
            other = a;
            c_s = b;
         } else if (nir_scalar_is_const(a)) {
            other = b;
            c_s = a;
         } else {
            break;
         }

         if (nir_scalar_is_alu(other) &&
             nir_scalar_alu_op(other) == nir_op_ishl &&
             other.def->bit_size == 32) {
            nir_scalar sh = nir_scalar_chase_alu_src(other, 1);
            if (nir_scalar_is_const(sh)) {
               uint64_t shift = nir_scalar_as_uint(sh);
               uint32_t c = (uint32_t)nir_scalar_as_uint(c_s);
               if (shift > 0 && shift < 32 &&
                   (c & ~((1u << shift) - 1u)) == 0) {
                  off += c;
                  s = other;
                  continue;
               }
            }
         }
      }
      break;
   }

   *base_out = s;
   *offset_out = off;
}

static bool
scalars_same_loop_invariant(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_equal(a, b))
      return def_is_loop_invariant(a.def);

   if (a.def->bit_size == 32 && b.def->bit_size == 32 &&
       nir_scalar_is_alu(a) && nir_scalar_is_alu(b) &&
       nir_scalar_alu_op(a) == nir_op_ishl &&
       nir_scalar_alu_op(b) == nir_op_ishl) {
      nir_scalar sh_a = nir_scalar_chase_alu_src(a, 1);
      nir_scalar sh_b = nir_scalar_chase_alu_src(b, 1);
      if (nir_scalar_is_const(sh_a) && nir_scalar_is_const(sh_b) &&
          (nir_scalar_as_uint(sh_a) & 31u) ==
             (nir_scalar_as_uint(sh_b) & 31u)) {
         nir_scalar x_a = nir_scalar_chase_alu_src(a, 0);
         nir_scalar x_b = nir_scalar_chase_alu_src(b, 0);
         if (nir_scalar_equal(x_a, x_b) && def_is_loop_invariant(x_a.def))
            return true;
      }
   }

   return false;
}

static bool
scalars_provably_unequal(nir_def *a_def, unsigned a_comp, nir_def *b_def,
                         unsigned b_comp)
{
   nir_scalar base_a, base_b;
   uint32_t off_a, off_b;
   decompose_offset_32(nir_get_scalar(a_def, a_comp), &base_a, &off_a);
   decompose_offset_32(nir_get_scalar(b_def, b_comp), &base_b, &off_b);

   if (nir_scalar_is_const(base_a) && nir_scalar_is_const(base_b)) {
      uint32_t va = (uint32_t)nir_scalar_as_uint(base_a) + off_a;
      uint32_t vb = (uint32_t)nir_scalar_as_uint(base_b) + off_b;
      return va != vb;
   }

   if (off_a != off_b && scalars_same_loop_invariant(base_a, base_b))
      return true;

   return false;
}

static bool
accesses_provably_disjoint(const struct tracked_image *t,
                           const struct candidate_access *store,
                           const struct candidate_access *load)
{
   nir_def *s_coord = store->intr->src[1].ssa;
   nir_def *l_coord = load->intr->src[1].ssa;
   const unsigned n = coordinate_count(t);
   for (unsigned c = 0; c < n; ++c) {
      if (scalars_provably_unequal(s_coord, c, l_coord, c))
         return true;
   }

   if (t->indexed &&
       scalars_provably_unequal(store->index, 0, load->index, 0))
      return true;

   if (t->dim == GLSL_SAMPLER_DIM_MS &&
       scalars_provably_unequal(store->intr->src[2].ssa, 0,
                                load->intr->src[2].ssa, 0))
      return true;

   if (t->has_lod &&
       scalars_provably_unequal(store->intr->src[4].ssa, 0,
                                load->intr->src[3].ssa, 0))
      return true;

   return false;
}

/* Mark only stores and loads that could actually match some opposite-direction
 * access on the same image. A store provably disjoint from every load of its
 * image cannot overwrite any texel read by those loads (and skipping it also
 * avoids evicting a live forwarded record), while a load provably disjoint from
 * every store can never match. */
static void
prune_disjoint_accesses(nir_function_impl *impl,
                        const struct forward_state *state,
                        uint32_t *candidate_mask)
{
   const uint32_t initial_mask = *candidate_mask;
   struct util_dynarray img_stores[MAX_TRACKED_IMAGES];
   struct util_dynarray img_loads[MAX_TRACKED_IMAGES];

   for (unsigned i = 0; i < state->count; ++i) {
      if (!(initial_mask & BITFIELD_BIT(i)))
         continue;
      util_dynarray_init(&img_stores[i], NULL);
      util_dynarray_init(&img_loads[i], NULL);
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_image_deref_store &&
             intr->intrinsic != nir_intrinsic_image_deref_load)
            continue;

         nir_def *index;
         int idx = tracked_image_index(state, intr, &index);
         if (idx < 0 || !(initial_mask & BITFIELD_BIT(idx)))
            continue;

         instr->pass_flags = 0;
         struct candidate_access acc = {
            .intr = intr,
            .index = index,
         };
         if (intr->intrinsic == nir_intrinsic_image_deref_store)
            util_dynarray_append(&img_stores[idx], acc);
         else
            util_dynarray_append(&img_loads[idx], acc);
      }
   }

   for (unsigned i = 0; i < state->count; ++i) {
      if (!(initial_mask & BITFIELD_BIT(i)))
         continue;

      const unsigned n_stores =
         util_dynarray_num_elements(&img_stores[i], struct candidate_access);
      const unsigned n_loads =
         util_dynarray_num_elements(&img_loads[i], struct candidate_access);
      bool any_alias = false;

      if ((uint64_t)n_stores * n_loads > 1024) {
         util_dynarray_foreach(&img_stores[i], struct candidate_access, s)
            s->intr->instr.pass_flags |= ACCESS_MAY_ALIAS;
         util_dynarray_foreach(&img_loads[i], struct candidate_access, l)
            l->intr->instr.pass_flags |= ACCESS_MAY_ALIAS;
         any_alias = n_stores > 0 && n_loads > 0;
      } else {
         util_dynarray_foreach(&img_stores[i], struct candidate_access, s) {
            util_dynarray_foreach(&img_loads[i], struct candidate_access, l) {
               if (!accesses_provably_disjoint(&state->images[i], s, l)) {
                  s->intr->instr.pass_flags |= ACCESS_MAY_ALIAS;
                  l->intr->instr.pass_flags |= ACCESS_MAY_ALIAS;
                  any_alias = true;
               }
            }
         }
      }

      if (!any_alias)
         *candidate_mask &= ~BITFIELD_BIT(i);

      util_dynarray_fini(&img_stores[i]);
      util_dynarray_fini(&img_loads[i]);
   }
}

static bool
forward_impl(nir_function_impl *impl, bool robust_images)
{
   struct forward_state state = {0};

   /* Pass 1: register only images that are written or mutated so arbitrary
    * numbers of read-only storage images never consume tracking slots. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_image_deref_store:
         case nir_intrinsic_image_deref_atomic:
         case nir_intrinsic_image_deref_atomic_swap:
         case nir_intrinsic_image_deref_store_block_agx:
         case nir_intrinsic_image_deref_texel_address:
            gather_access(&state, intr, true);
            break;
         case nir_intrinsic_image_store:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_image_store_block_agx:
         case nir_intrinsic_image_texel_address:
         case nir_intrinsic_bindless_image_store:
         case nir_intrinsic_bindless_image_atomic:
         case nir_intrinsic_bindless_image_atomic_swap:
         case nir_intrinsic_bindless_image_store_block_agx:
         case nir_intrinsic_bindless_image_texel_address:
         case nir_intrinsic_image_heap_store:
         case nir_intrinsic_image_heap_atomic:
         case nir_intrinsic_image_heap_atomic_swap:
         case nir_intrinsic_image_heap_store_block_agx:
         case nir_intrinsic_image_heap_texel_address:
            /* Non-deref image writes or address-taking ops may alias any
             * tracked image variable. */
            return false;
         default:
            break;
         }
      }
   }

   if (state.overflow || state.count == 0)
      return false;

   /* Pass 2: match loads against already-tracked mutated images (still failing
    * closed on unnameable image deref loads). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_image_deref_load)
            gather_access(&state, intr, false);
      }
   }

   if (state.overflow)
      return false;

   /* Distinct variables can alias the same (descriptor_set, binding) (e.g.
    * reinterpreted views or merged RT stages with different image formats).
    * Any write, atomic, block store, or address-taking op through a sibling
    * variable invalidates forwarding for variables sharing that binding. */
   for (unsigned i = 0; i < state.count; ++i) {
      const nir_variable *a = state.images[i].image;
      for (unsigned j = 0; j < state.count; ++j) {
         if (i == j || !state.images[j].mutated)
            continue;
         const nir_variable *b = state.images[j].image;
         if (a->data.descriptor_set == b->data.descriptor_set &&
             a->data.binding == b->data.binding) {
            state.images[i].unsupported = true;
            break;
         }
      }
   }

   STATIC_ASSERT(MAX_TRACKED_IMAGES <= 32);
   uint32_t candidate_mask = 0;
   for (unsigned i = 0; i < state.count; ++i) {
      const struct tracked_image *t = &state.images[i];
      if (!t->unsupported && t->loaded && t->stored)
         candidate_mask |= BITFIELD_BIT(i);
   }
   if (!candidate_mask)
      return false;

   prune_disjoint_accesses(impl, &state, &candidate_mask);
   if (!candidate_mask)
      return false;

   const bool unconditional_store =
      !robust_images &&
      impl->function->shader->info.stage != MESA_SHADER_FRAGMENT;

   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned nblocks = impl->num_blocks;

   uint32_t stack_buf[3 * 64];
   uint32_t *heap_buf = NULL;
   uint32_t *store_out = NULL;
   uint32_t *load_live_in = NULL;
   uint32_t *load_live_out = NULL;
   if (nblocks <= 64) {
      memset(stack_buf, 0, 3 * nblocks * sizeof(*stack_buf));
      store_out = stack_buf;
   } else {
      heap_buf = calloc(3 * nblocks, sizeof(*heap_buf));
      store_out = heap_buf;
   }

   uint32_t reached_mask = 0;
   if (store_out) {
      load_live_in = store_out + nblocks;
      load_live_out = load_live_in + nblocks;

      /* Forward CFG reachability: bit i in store_out[B] means an aliasing
       * image_deref_store to candidate image i can reach the end of block B
       * without crossing a nir_var_image barrier. Because blocks are visited
       * in program order and each block's transfer function is monotonic on a
       * finite bitmask lattice, this converges to the exact least fixed point
       * across branches and loop back-edges. */
      for (bool changed = true; changed;) {
         changed = false;
         nir_foreach_block(block, impl) {
            uint32_t mask = 0;
            nir_foreach_pred(pred, block)
               mask |= store_out[pred->index];

            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (is_image_barrier(intr)) {
                  mask = 0;
               } else if (intr->intrinsic == nir_intrinsic_image_deref_store &&
                          (instr->pass_flags & ACCESS_MAY_ALIAS)) {
                  int idx = tracked_image_index(&state, intr, NULL);
                  if (idx >= 0 && (candidate_mask & BITFIELD_BIT(idx)))
                     mask |= BITFIELD_BIT(idx);
               }
            }

            if (mask != store_out[block->index]) {
               store_out[block->index] = mask;
               changed = true;
            }
         }
      }

      /* Forward an image only if at least one aliasing image_deref_store to it
       * can reach an aliasing image_deref_load of the same image without
       * crossing a nir_var_image barrier (eliminating forwarding boilerplate on
       * pure read-modify-write kernels and mutually exclusive store/load
       * paths). */
      nir_foreach_block(block, impl) {
         uint32_t mask = 0;
         nir_foreach_pred(pred, block)
            mask |= store_out[pred->index];

         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_image_barrier(intr)) {
               mask = 0;
            } else if (intr->intrinsic == nir_intrinsic_image_deref_load &&
                       (instr->pass_flags & ACCESS_MAY_ALIAS)) {
               int idx = tracked_image_index(&state, intr, NULL);
               if (idx >= 0 && (mask & BITFIELD_BIT(idx)))
                  reached_mask |= BITFIELD_BIT(idx);
            } else if (intr->intrinsic == nir_intrinsic_image_deref_store &&
                       (instr->pass_flags & ACCESS_MAY_ALIAS)) {
               int idx = tracked_image_index(&state, intr, NULL);
               if (idx >= 0 && (candidate_mask & BITFIELD_BIT(idx)))
                  mask |= BITFIELD_BIT(idx);
            }
         }
      }

      if (!reached_mask) {
         free(heap_buf);
         return false;
      }

      /* Backward CFG liveness restricted to reached_mask: bit i in
       * load_live_out[B] means a barrier-free CFG path exists from the end of
       * block B to an aliasing image_deref_load of image i without first being
       * unconditionally overwritten. When robust_images or fragment helper
       * masking is active, stores do not kill liveness because a dropped store
       * leaves the earlier recorded value intact. */
      for (bool changed = true; changed;) {
         changed = false;
         nir_foreach_block_reverse(block, impl) {
            uint32_t out = 0;
            for (unsigned s = 0; s < 2; ++s) {
               nir_block *succ = block->successors[s];
               if (succ && succ != impl->end_block)
                  out |= load_live_in[succ->index];
            }

            uint32_t live = out;
            nir_foreach_instr_reverse(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (is_image_barrier(intr)) {
                  live = 0;
               } else if (intr->intrinsic == nir_intrinsic_image_deref_load &&
                          (instr->pass_flags & ACCESS_MAY_ALIAS)) {
                  int idx = tracked_image_index(&state, intr, NULL);
                  if (idx >= 0 && (reached_mask & BITFIELD_BIT(idx)))
                     live |= BITFIELD_BIT(idx);
               } else if (unconditional_store &&
                          intr->intrinsic == nir_intrinsic_image_deref_store &&
                          (instr->pass_flags & ACCESS_MAY_ALIAS)) {
                  int idx = tracked_image_index(&state, intr, NULL);
                  if (idx >= 0 && (reached_mask & BITFIELD_BIT(idx)))
                     live &= ~BITFIELD_BIT(idx);
               }
            }

            if (out != load_live_out[block->index] ||
                live != load_live_in[block->index]) {
               load_live_out[block->index] = out;
               load_live_in[block->index] = live;
               changed = true;
            }
         }
      }
   } else {
      /* Conservative fallback if heap allocation fails: keep G17P correctness
       * by forwarding every candidate image. */
      reached_mask = candidate_mask;
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   for (unsigned i = 0; i < state.count; ++i) {
      if (!(reached_mask & BITFIELD_BIT(i)))
         continue;

      struct tracked_image *t = &state.images[i];
      t->valid = nir_local_variable_create(impl, glsl_bool_type(),
                                           "image_store_valid");
      t->coord = nir_local_variable_create(
         impl, glsl_vector_type(GLSL_TYPE_INT, coordinate_count(t)),
         "image_store_coord");
      t->value = nir_local_variable_create(impl, value_type(t),
                                           "image_store_value");
      if (t->indexed) {
         t->index = nir_local_variable_create(impl, glsl_uint_type(),
                                              "image_store_index");
      }
      if (t->dim == GLSL_SAMPLER_DIM_MS) {
         t->sample = nir_local_variable_create(impl, glsl_uint_type(),
                                               "image_store_sample");
      }
      if (t->has_lod) {
         t->lod = nir_local_variable_create(impl, glsl_uint_type(),
                                            "image_store_lod");
      }
      nir_store_var(&b, t->valid, nir_imm_false(&b), 0x1);
   }

   nir_foreach_block(block, impl) {
      /* Forward within block: emit image-barrier invalidations, note whether
       * each aliasing store may have a prior recorded store, and forward only
       * aliasing loads that a barrier-free store can reach. */
      uint32_t active = reached_mask;
      if (store_out) {
         active = 0;
         nir_foreach_pred(pred, block)
            active |= store_out[pred->index];
         active &= reached_mask;
      }

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         /* An image barrier can publish another invocation's writes, or
          * a write through an aliased descriptor. The remembered value is
          * no longer authoritative. Shared-only barriers leave it intact.
          * Do not invalidate at unrelated image writes: forwarding is a
          * correctness workaround for G17P, not just an optimization. */
         if (is_image_barrier(intr)) {
            if (active) {
               b.cursor = nir_before_instr(instr);
               for (unsigned i = 0; i < state.count; ++i) {
                  if ((active & BITFIELD_BIT(i)) && state.images[i].valid)
                     nir_store_var(&b, state.images[i].valid,
                                   nir_imm_false(&b), 0x1);
               }
            }
            if (store_out)
               active = 0;
            continue;
         }

         if ((intr->intrinsic != nir_intrinsic_image_deref_load &&
              intr->intrinsic != nir_intrinsic_image_deref_store) ||
             !(instr->pass_flags & ACCESS_MAY_ALIAS))
            continue;

         nir_def *index;
         int idx = tracked_image_index(&state, intr, &index);
         if (idx < 0 || !state.images[idx].valid)
            continue;

         if (intr->intrinsic == nir_intrinsic_image_deref_store) {
            if (active & BITFIELD_BIT(idx))
               instr->pass_flags |= STORE_HAD_PRIOR;
            active |= BITFIELD_BIT(idx);
         } else if (active & BITFIELD_BIT(idx)) {
            forward_load(&b, &state.images[idx], intr, index);
         }
      }

      /* Backward within block: record only aliasing stores that can reach a
       * subsequent aliasing load without crossing a barrier or an
       * unconditional overwrite. */
      uint32_t live = store_out ? load_live_out[block->index] : reached_mask;
      nir_foreach_instr_reverse_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_image_barrier(intr)) {
            if (store_out)
               live = 0;
            continue;
         }

         if ((intr->intrinsic != nir_intrinsic_image_deref_load &&
              intr->intrinsic != nir_intrinsic_image_deref_store) ||
             !(instr->pass_flags & ACCESS_MAY_ALIAS))
            continue;

         nir_def *index;
         int idx = tracked_image_index(&state, intr, &index);
         if (idx < 0 || !state.images[idx].valid)
            continue;

         if (intr->intrinsic == nir_intrinsic_image_deref_load) {
            live |= BITFIELD_BIT(idx);
         } else if (live & BITFIELD_BIT(idx)) {
            record_store(&b, &state.images[idx], intr, index, robust_images,
                         (instr->pass_flags & STORE_HAD_PRIOR) != 0);
            if (unconditional_store)
               live &= ~BITFIELD_BIT(idx);
         }
      }
   }

   free(heap_buf);
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

bool
hk_nir_forward_image_stores(nir_shader *nir, bool robust_images)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      if (forward_impl(impl, robust_images))
         progress = true;
      else
         nir_no_progress(impl);
   }

   if (progress)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   return progress;
}
