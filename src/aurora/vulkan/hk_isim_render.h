/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * iSim, an iOS simulator, runs Metal apps on this driver. It compiles their
 * shaders with Apple's own compiler and hands each program to these entry
 * points with a recipe: which registers, uniforms, samplers and tile slots
 * the program expects. Import such a program whole, as one monolithic shader,
 * and never infer its ABI from its code.
 */
#include "hk_isim.h"
/* iSim can also generate static rows, recipes of fixed shaders for one chip
 * (ISIM_CHIP), from compiler output it has inspected. They are optional and
 * untracked; without them every program comes with a recipe of its own. */
#if __has_include("hk_isim_generated.h")
#include "hk_isim_generated.h"
#define ISIM_STATIC_ROWS ARRAY_SIZE(recipes)
#else
#define ISIM_CHIP AGX_CHIP_UNKNOWN
#define ISIM_STATIC_ROWS 0
static const struct isim_recipe recipes[1];
static void
isim_linkage(struct hk_shader *s, unsigned id, bool fs)
{
}
#endif
#include "hk_isim_dynamic.h"
#include "hk_isim_dynamic_link.h"
#include "hk_isim_compute_abi.h"
#include "hk_isim_halves.h"
#include "hk_isim_target.h"
#include "hk_isim_tiles.h"
#include "util/format/u_format.h"
#include "util/log.h"

#define ISIM_STRINGIFY_(x) #x
#define ISIM_STRINGIFY(x) ISIM_STRINGIFY_(x)
/* The static rows' chip, named in the binary for auditing a driver against
 * the device it ships for: strings libvulkan_aurora.so | grep isim-chip. */
PUBLIC extern const char isim_static_rows_chip[];
PUBLIC const char isim_static_rows_chip[] = "isim-chip " ISIM_STRINGIFY(ISIM_CHIP);

/* Published rows are immutable for the lifetime of this ICD. Reserve
 * independent IDs for compiler responses, deduplicated across devices. */
#define ISIM_DYNAMIC_FIRST 32768
static_assert(ISIM_STATIC_ROWS < ISIM_DYNAMIC_FIRST, "native recipe ids");
struct isim_extra {
   struct isim_recipe recipe;
   enum agx_chip chip;
   /* Linkage blob: version 2 is at most 7 + 2 * (32 + 4) bytes. */
   uint8_t link[96], len;
};
static struct isim_extra isim_extra_rows[1024];
static unsigned isim_extra_count;
static simple_mtx_t isim_extra_lock = SIMPLE_MTX_INITIALIZER;

/* Compiler responses carry their own target, so any device of a supported
 * chip can import them. Only the static rows are bound to ISIM_CHIP. */
static unsigned
isim_register_extra(enum agx_chip device_chip, const uint8_t *data, size_t len)
{
   const char *chip = isim_target(device_chip);
   if (!chip || !data || len < 13)
      return 0;
   uint32_t n;
   memcpy(&n, data + 4, sizeof(n));
   struct isim_extra row = {.chip = device_chip};
   if (memcmp(data, chip, 4) || n > len - 13 || len - 8 - n > sizeof(row.link) ||
       !isim_decode_recipe(&row.recipe, data + 8, n))
      return 0;
   row.len = len - 8 - n;
   memcpy(row.link, data + 8 + n, row.len);
   simple_mtx_lock(&isim_extra_lock);
   unsigned i;
   for (i = 0; i < isim_extra_count; i++) {
      if (!memcmp(&row, &isim_extra_rows[i], sizeof(row)))
         break;
   }
   if (i == isim_extra_count && i < ARRAY_SIZE(isim_extra_rows))
      isim_extra_rows[isim_extra_count++] = row;
   simple_mtx_unlock(&isim_extra_lock);
   return i < ARRAY_SIZE(isim_extra_rows) ? ISIM_DYNAMIC_FIRST + i : 0;
}

const struct isim_recipe *
isim_recipe_for(unsigned id)
{
   if (id >= ISIM_DYNAMIC_FIRST && id - ISIM_DYNAMIC_FIRST < ARRAY_SIZE(isim_extra_rows))
      return &isim_extra_rows[id - ISIM_DYNAMIC_FIRST].recipe;
   return id && id <= ISIM_STATIC_ROWS ? &recipes[id - 1] : NULL;
}

/* The chip whose compiler target made recipe id. */
static enum agx_chip
isim_recipe_chip(unsigned id)
{
   return id >= ISIM_DYNAMIC_FIRST
      ? isim_extra_rows[id - ISIM_DYNAMIC_FIRST].chip : ISIM_CHIP;
}

/* Record FUNCTIONS: write each linked function's address, the image address
 * plus its offset, into the relocated immediates of the constant program and
 * main, in the upload and in the copy later links read. The worker left the
 * offset in each low half and 0 in each high half: check that first, so a
 * patch never lands on anything else. */
static bool
isim_link_functions(struct hk_shader *s, const struct isim_functions *f)
{
   uint8_t *map = s->bo ? agx_bo_map(s->bo) : NULL;
   const uint64_t base = map ? hk_shader_code_va(s) : 0;
   const uint32_t size = s->b.info.binary_size;
   uint8_t *code = (uint8_t *)s->b.binary;
   if (!base || !code || size != s->code_size || (base >> 32) != ((base + size - 1) >> 32))
      return false;
   for (unsigned i = 0; i < f->npatch; i++) {
      const struct isim_function_patch *e = &f->patches[i];
      const uint8_t *bits = f->bits[e->bitmap];
      uint32_t old = 0;
      for (unsigned b = 0; b < 32; b++)
         old |= (uint32_t)((code[e->at + bits[b] / 8] >> (bits[b] % 8)) & 1) << b;
      if (old != (e->high ? 0 : f->offsets[e->index]))
         return false;
   }
   for (unsigned i = 0; i < f->npatch; i++) {
      const struct isim_function_patch *e = &f->patches[i];
      const uint8_t *bits = f->bits[e->bitmap];
      const uint32_t value = e->high ? (uint32_t)(base >> 32)
                                     : (uint32_t)(base + f->offsets[e->index]);
      for (unsigned b = 0; b < 32; b++) {
         uint8_t *byte = &code[e->at + bits[b] / 8];
         const uint8_t bit = 1u << (bits[b] % 8);
         *byte = (value >> b) & 1 ? (*byte | bit) : (*byte & ~bit);
      }
   }
   if (code != map + s->bo_offset)
      memcpy(map + s->bo_offset, code, size);
   return true;
}

/* Whether the pass holds Apple's slot for attachment rt at its own slot's
 * offset. Equal footprints do. So does R8 or R8G8 sRGB: the pass keeps it in
 * a 4-byte SRGBA8 slot of encoded sRGB bytes, channel c at byte c, and
 * Apple keeps the 1 or 2 channels in a slot of that many bytes, which its
 * code fills with the same encoded bytes (LLDCOL/LSTCOL move raw bytes and
 * Apple's code encodes and decodes sRGB itself, as for RGBA8 and BGRA8 sRGB,
 * whose 4-byte slots match and are pixel-exact on all four chips). Apple's
 * slot is then the first bytes of the pass's, and the relocator keeps every
 * access inside Apple's size. */
static bool
isim_tile_slot_holds(const struct agx_tilebuffer_layout *tib, unsigned rt,
                     unsigned apple_size)
{
   const enum pipe_format f = tib->logical_format[rt];
   if (f == PIPE_FORMAT_NONE || tib->spilled[rt])
      return false;
   if (agx_tilebuffer_format_size_B(f) == apple_size)
      return true;
   return (f == PIPE_FORMAT_R8_SRGB || f == PIPE_FORMAT_R8G8_SRGB) &&
          apple_size == util_format_get_nr_components(f) &&
          agx_tilebuffer_physical_format(tib, rt) ==
             (enum pipe_format)AIL_ISA_FORMAT_SRGBA8 &&
          agx_tilebuffer_format_size_B(f) == 4;
}

int
isim_link_tiles(const struct hk_shader *s, const struct agx_fs_epilog_key *key,
                struct agx_shader_part *part)
{
   const unsigned id = s->info.isim_recipe;
   const struct isim_recipe *r = isim_recipe_for(id);
   if (r && !r->apple_tiles) {
      /* Placed for its own formats. In a pass with more attachments (an
       * explicit imageblock's) it may not reach tile memory at all. */
      bool more = false;
      for (unsigned rt = r->rt_count; !r->classes && rt < ISIM_MAX_RTS; rt++)
         more |= key->rt_formats[rt] != PIPE_FORMAT_NONE;
      if (!more || s->info.stage != MESA_SHADER_FRAGMENT || !s->b.info.main_size)
         return 0;
      const struct isim_tile_map none = {0};
      const enum agx_chip chip = isim_recipe_chip(id);
      if (!s->b.binary || s->b.info.main_offset > s->b.info.binary_size ||
          s->b.info.main_size > s->b.info.binary_size - s->b.info.main_offset ||
          isim_relocate_tiles(agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX3C,
                              (uint8_t *)s->b.binary + s->b.info.main_offset,
                              s->b.info.main_size, &none)) {
         mesa_loge("isim: recipe %u: a fragment that stores no colour reads one beside "
                   "an explicit imageblock", id);
         return -1;
      }
      return 0;
   }
   if (!r || s->info.stage != MESA_SHADER_FRAGMENT || !s->b.binary ||
       s->b.info.main_offset > s->b.info.binary_size ||
       s->b.info.main_size > s->b.info.binary_size - s->b.info.main_offset)
      return -1;
   const enum agx_chip chip = isim_recipe_chip(id);

   /* Record TILES: TARGETS holds Apple's slots, which the code reaches. */
   const struct agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(key);
   struct isim_tile_map map = {.count = r->rt_count};
   bool apple = false, moved = false;
   for (unsigned rt = 0; rt < r->rt_count; ++rt) {
      map.from[rt] = r->tile_offsets[rt];
      map.size[rt] = r->tile_sizes[rt];
      map.to[rt] = -1;
      if (!map.size[rt])
         continue;
      apple = true;
      if (isim_tile_slot_holds(&tib, rt, map.size[rt]))
         map.to[rt] = agx_tilebuffer_offset_B(&tib, rt);
      moved |= map.to[rt] != map.from[rt];
   }
   if (!apple || !moved)
      return 0;

   uint8_t *code = malloc(s->b.info.binary_size);
   if (!code)
      return -1;
   memcpy(code, s->b.binary, s->b.info.binary_size);
   const int accesses = isim_relocate_tiles(agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX3C,
                                            code + s->b.info.main_offset,
                                            s->b.info.main_size, &map);
   if (accesses < 0) {
      const unsigned rt = -2 - accesses;
      if (accesses == -1)
         mesa_loge("isim: recipe %u: a colour tile access reaches no attachment", id);
      else if (map.to[rt] < 0)
         mesa_loge("isim: recipe %u: the pass has no %u-byte tilebuffer slot for "
                   "attachment %u (%s%s)", id, map.size[rt], rt,
                   util_format_short_name(tib.logical_format[rt]),
                   tib.spilled[rt] ? ", spilled" : "");
      else
         mesa_loge("isim: recipe %u: an access runs past attachment %u's %u-byte slot",
                   id, rt, map.size[rt]);
      free(code);
      return -1;
   }
   *part = s->b;
   part->binary = code;
   return 1;
}

/* The constant program at the start of a stage's code (pre_size bytes, main
 * at entry), as the preamble its loader runs: the uniform inputs it reads
 * from half 64 on (record PREAMBLE, and for a linked fragment its record
 * FUNCTIONS), stored in its thread-private frame. False for a constant
 * program outside the native protocol, and for any on a device that forms
 * none of its own: G15 whose kernel does not report the 27.2 firmware's
 * launch, as isim_create_compute() refuses there too. Shared by the vertex and
 * fragment stages and the mesh and object stages (hk_isim_mesh.h). */
static bool
isim_stage_preamble(const struct hk_device *dev, const struct isim_recipe *r,
                    const struct isim_stage *p, bool fs,
                    struct agx_shader_info *i)
{
   if (!p->pre_size)
      return true;
   if (!agx_chip_g17_m5(dev->dev.chip) &&
       !agx_dev_native_graphics_preamble(&dev->dev)) {
      mesa_loge("isim: shader refused: the GPU's firmware does not take its "
                "constant program (%u bytes)", (unsigned)p->pre_size);
      return false;
   }
   static_assert(ARRAY_SIZE(p->live_high) + 1 == AGX3_CPROG_INPUT_WORDS, "preamble input words");
   uint64_t inputs[AGX3_CPROG_INPUT_WORDS] = {p->live};
   for (unsigned w = 1; w < AGX3_CPROG_INPUT_WORDS; w++)
      inputs[w] = p->live_high[w - 1];
   if (fs)
      inputs[1] |= r->functions.live_high;
   bool live = false;
   for (unsigned w = 0; w < AGX3_CPROG_INPUT_WORDS; w++)
      live |= inputs[w] != 0;
   if (!agx3_cprog_inputs_init(inputs, &i->agx3_preamble_inputs))
      return false;
   i->has_preamble = true;
   i->preamble_size = p->pre_size;
   i->nr_preamble_gprs = p->pre_gprs;
   i->agx3_preamble_staging_known = true;
   i->agx3_preamble_staging_halfs = p->pre_staging;
   i->agx3_preamble_uniform_inputs = i->agx3_preamble_tps_inputs = live;
   i->preamble_scratch_size = MAX2(p->pre_scratch, i->agx3_preamble_inputs.storage_bytes);
   /* Apple's compiler spills behind the inputs, as ours does: the frame's size
    * is all that the launch needs to know, within the bounds of the stage
    * (agx3_cprog_static_spill_info_valid()). */
   if (i->preamble_scratch_size > i->agx3_preamble_inputs.storage_bytes)
      i->agx3_preamble_static_spill_version = agx3_cprog_static_spill_version(i->stage);
   if (!hk_g17p_native_cprog_qualified(i)) {
      mesa_loge("isim: shader refused: its constant program's frame of %u bytes, %u of them inputs",
                (unsigned)i->preamble_scratch_size,
                (unsigned)i->agx3_preamble_inputs.storage_bytes);
      return false;
   }
   return true;
}

/* mesh_link: the row's link blob is a mesh pipeline's (isim_mesh_link()),
 * which shares version 2 with the generic linkage blob but not its layout. */
static VkResult
isim_compiled_stage_linked(struct hk_device *dev, struct hk_shader *s,
                           unsigned id, bool fs, const void *text,
                           const uint8_t *digest, bool mesh_link)
{
   const struct isim_recipe *r = isim_recipe_for(id);
   const struct isim_stage *p = &r->stages[fs];
   const mesa_shader_stage stage = fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
   struct isim_vertex vertex;
   if (!isim_decode_vertex(r, &vertex))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const bool bounded = !fs && vertex.guard;
   VkResult result = hk_init_link_ht(s, stage);
   if (result != VK_SUCCESS)
      return result;

   size_t size = p->size;
   if (r->packed || !size || p->entry >= size || p->pre_size > p->entry ||
       !p->gprs || p->gprs > 256 || p->uniforms > 512 ||
       (bounded && vertex.guard >= size - p->entry))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->b.binary = malloc(size + (bounded ? AGX3_ISEL_MAX_LENGTH : 0));
   if (!s->b.binary)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(s->b.binary, text, size);
   /* A fragment runs once here, also one that is made for two runs. */
   const char *why;
   if (fs && isim_join_halves(agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3C,
                              (uint8_t *)s->b.binary + p->entry, size - p->entry, &why) < 0) {
      mesa_loge("isim: recipe %u: a fragment that may be made for two runs: %s", id, why);
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   if (bounded) {
      /* Apple's stage_in fetch is unchecked. Right after the shader reads its
       * vertex ID, select 0 for an ID at or past the element count every
       * fetched PerVertex buffer holds (load 248), even on GPU-written
       * indices. The worker checked that no branch crosses this point. */
      const struct agx3_isel_desc guard = {
         .dest = vertex.reg, .cmp0 = vertex.reg, .sel_true = vertex.reg,
         .cmp1_uniform = true, .cmp1 = vertex.clamp, .cond = AGX3_ISEL_ICOND_ULT,
         .false_kind = AGX3_ISEL_IMMEDIATE, .wait_mask = 1u << (vertex.slot - 1),
         .explicit_hints = true, .dest_cache = true,
      };
      uint8_t op[AGX3_ISEL_MAX_LENGTH], len;
      if (!agx3_isel_encode(agx_chip_isa_encoding(dev->dev.chip), &guard, op, &len))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      uint8_t *at = (uint8_t *)s->b.binary + p->entry + vertex.guard;
      memmove(at + len, at, size - p->entry - vertex.guard);
      memcpy(at, op, len);
      size += len;
   }
   s->code_ptr = s->b.binary;
   s->code_size = size;
   struct hk_api_shader *obj = container_of(s, struct hk_api_shader, variants[0]);
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, digest, sizeof(blake3_hash));
   s->info.isim_monolithic = true;
   s->info.isim_recipe = id;
   s->info.isim_owns_class_1 = fs && isim_keeps_class_1(r->release);
   s->info.isim_owns_pixel = fs && (r->flags & ISIM_RECIPE_OWNS_PIXEL);
   s->info.stage = stage;
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->info.agx3_root_reads = HK_ROOT_READS_VERTEX_INPUT | HK_ROOT_READS_PUSH |
                             HK_ROOT_READS_ADDRESS;
   s->info.agx3_push_read_dwords = UINT64_MAX;
   s->info.reads_external_memory = true;
   bool heap = false; /* bindless textures are in no texture mask */
   for (unsigned j = 0; j < p->ptr_count && j < ARRAY_SIZE(p->pointers); j++)
      heap |= p->pointers[j] == ISIM_POINTER_TEXTURE_HEAP;
   s->info.reads_images = p->textures != 0 || heap;
   struct agx_shader_info *i = &s->b.info;
   *i = (struct agx_shader_info){
      .stage = stage, .nr_gprs = p->gprs, .scratch_size = p->scratch,
      .binary_size = size, .main_size = size - p->entry, .main_offset = p->entry,
      .agx3_staging_known = true, .agx3_staging_halfs = p->staging,
      .agx3_root_uniform_usage_valid = true, .push_count = p->uniforms,
   };
   if (!isim_stage_preamble(dev, r, p, fs, i))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   if (id >= ISIM_DYNAMIC_FIRST) {
      const struct isim_extra *row = &isim_extra_rows[id - ISIM_DYNAMIC_FIRST];
      if (!(mesh_link ? isim_mesh_link(s, fs, row->link, row->len)
                      : isim_dynamic_link(s, fs, row->link, row->len)))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   } else {
      isim_linkage(s, id, fs);
   }
   if (fs) {
      s->info.fs.g17p_samples = r->samples;
      /* Apple's fragment writes depth and stencil itself (DEPTHF), after
       * clamping a depth to the viewport range (ISIM_LOAD_DEPTH_RANGE). */
      s->info.fs.epilog_key.write_z = !!(r->flags & ISIM_RECIPE_WRITES_DEPTH);
      s->info.fs.epilog_key.write_s = !!(r->flags & ISIM_RECIPE_WRITES_STENCIL);
      /* Its alpha-to-coverage is a coverage update in the program itself. */
      s->info.fs.a2c_in_main = !!(r->flags & ISIM_RECIPE_ALPHA_TO_COVERAGE);
      i->depth_layout = (r->flags & ISIM_RECIPE_WRITES_DEPTH) ? FRAG_DEPTH_LAYOUT_ANY
                                                             : FRAG_DEPTH_LAYOUT_UNCHANGED;
      for (unsigned j = 0; j < p->ptr_count; j++)
         s->info.isim_depth_range |= p->pointers[j] == ISIM_LOAD_DEPTH_RANGE;
      for (unsigned j = 0; j < r->functions.ptr_count; j++)
         s->info.isim_depth_range |= r->functions.bindings[j] == ISIM_LOAD_DEPTH_RANGE;
      /* Loader partitions come from Apple's release mask; the written
       * attachments (classes) may differ (read-only [[color(n)]],
       * raster_order_group). */
      if (r->flags & ISIM_RECIPE_OWNS_PIXEL) {
         /* Release 0: the loader releases no colour partition, so the
          * fragment orders all three (its gate wait takes every class). */
         i->agx3_colour_link.colour_classes = 7u;
      } else if (r->classes) {
         i->agx3_colour_link.colour_classes = isim_release_partitions(r->release);
         if (!i->agx3_colour_link.colour_classes)
            return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      } else {
         i->agx3_colour_link.colour_classes = 0;
      }
      i->color_rts_written = r->classes;
      s->info.fs.epilog_key.loc_written = r->classes;
      i->outputs = (uint64_t)r->classes << FRAG_RESULT_DATA0;
      i->reads_tib = true;
      /* Class 0 belongs to shaders with coverage writes; some also own class 1. */
      i->writes_sample_mask = !(r->release & 1);
      /* A fragment that stores to device buffers makes the draw write
       * memory (barriers, render packing). Its tests run where Apple's depth
       * mode puts them: late (ANY) unless the recipe keeps them early
       * (UNCHANGED, ISIM_RECIPE_EARLY_TESTS), as for a fragment that stores
       * nothing, so that only fragments that pass store. */
      const bool late_stores = (r->flags & ISIM_RECIPE_WRITES_MEMORY) &&
                               !(r->flags & ISIM_RECIPE_EARLY_TESTS);
      if (r->flags & ISIM_RECIPE_WRITES_MEMORY) {
         s->info.fs.writes_memory = late_stores;
         s->info.writes_external_memory = true;
      }
      /* A fragment that writes textures (record IMAGES): its draws take an
       * image a pass or a resolve left compressed out of that form first, as
       * for a compiled shader with storage images. */
      s->info.writes_images = r->images != 0;
      i->early_fragment_tests = !i->writes_sample_mask && !late_stores;
      i->needs_quad_derivatives = i->disable_tri_merging = p->textures != 0;
      i->g17p_sampled_fragment =
         p->textures && agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3B;
   } else {
      /* The layer is 0 unless Metal's vertex program writes it. */
      s->info.default_layer_zero = !(s->b.info.outputs & VARYING_BIT_LAYER);
      /* As a compiled vertex shader that stores: its draws write memory
       * (barriers, render packing), and it runs without rasterization too
       * (hk_native_vertex_template_enabled()). */
      s->info.writes_external_memory = !!(r->flags & ISIM_RECIPE_VERTEX_WRITES_MEMORY);
      for (unsigned j = 0; j < p->ptr_count; j++)
         i->uses_base_param |= p->pointers[j] == 45;
      for (unsigned j = 0; j < p->load_count; j++)
         i->uses_base_param |= p->loads[j].binding == 45;
      struct hk_agx3_g17p_vertex_compile_info info;
      hk_g17p_vertex_compile_info_init(s, i->has_preamble, &info);
      if (!hk_agx3_g17p_vertex_program_info(dev->dev.chip, &info, &s->agx3_vdm_state_update))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   result = hk_upload_shader(dev, s);
   if (result == VK_SUCCESS && fs && r->functions.count &&
       !isim_link_functions(s, &r->functions))
      result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->compiled = result == VK_SUCCESS;
   return result;
}

/* The address of each linked function of an imported fragment (record
 * FUNCTIONS), in request order: the entry a visible function table holds. */
PUBLIC VkResult
isim_shader_functions(VkShaderEXT shader, uint32_t count, uint64_t *out);

PUBLIC VkResult
isim_shader_functions(VkShaderEXT shader, uint32_t count, uint64_t *out)
{
   struct vk_shader *v = vk_shader_from_handle(shader);
   if (!v || v->ops != &hk_shader_ops || v->stage != MESA_SHADER_FRAGMENT || !out)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const struct hk_shader *s = &container_of(v, struct hk_api_shader, vk)->variants[0];
   const struct isim_recipe *r =
      s->info.isim_monolithic ? isim_recipe_for(s->info.isim_recipe) : NULL;
   if (!r || !s->compiled || !s->bo || !r->functions.count || count != r->functions.count)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   for (unsigned i = 0; i < count; i++)
      out[i] = hk_shader_code_va(s) + r->functions.offsets[i];
   return VK_SUCCESS;
}

static VkResult
isim_compiled_stage(struct hk_device *dev, struct hk_shader *s, unsigned id,
                    bool fs, const void *text, const uint8_t *digest)
{
   return isim_compiled_stage_linked(dev, s, id, fs, text, digest, false);
}

static VkResult
isim_import_pair(VkDevice device, const void *vs, size_t vs_size,
                 const void *fs, size_t fs_size, VkShaderEXT *out, unsigned id)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const struct isim_recipe *r = isim_recipe_for(id);
   if (!r)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const enum agx_chip chip = isim_recipe_chip(id);
   /* A fragment stage exists exactly when the recipe has a pixel release; it
    * may write no colour slot (isim_decode_core()). */
   if (dev->dev.chip != chip || dev->vk.shader_ops != &hk_device_shader_ops ||
       !out || !vs || (isim_recipe_fragment(r) && !fs) ||
       vs_size != r->stages[0].size || fs_size != r->stages[1].size)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const unsigned count = isim_recipe_fragment(r) ? 2 : 1;
   blake3_hash digests[2];
   for (unsigned i = 0; i < count; ++i) {
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(i ? fs : vs, i ? fs_size : vs_size, digests[i]);
      _mesa_blake3_format(hex, digests[i]);
      if (strcmp(hex, r->stages[i].digest))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   struct hk_api_shader *obj[2] = {NULL, NULL};
   for (unsigned i = 0; i < count; ++i) {
      const mesa_shader_stage stage = i ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
      obj[i] = vk_shader_zalloc(&dev->vk, &hk_shader_ops, stage, NULL,
                                hk_api_shader_size(stage, 0));
      VkResult result = obj[i] ? isim_compiled_stage(dev, &obj[i]->variants[0], id,
                                                      i, i ? fs : vs, digests[i])
                               : VK_ERROR_OUT_OF_HOST_MEMORY;
      if (result != VK_SUCCESS) {
         for (unsigned j = 0; j <= i; ++j)
            if (obj[j])
               hk_api_shader_destroy(&dev->vk, &obj[j]->vk, NULL);
         return result;
      }
   }
   out[0] = vk_shader_to_handle(&obj[0]->vk);
   out[1] = obj[1] ? vk_shader_to_handle(&obj[1]->vk) : VK_NULL_HANDLE;
   return VK_SUCCESS;
}

PUBLIC VkResult
isim_import_compiled(VkDevice device, const void *vs, size_t vs_size,
                     const void *fs, size_t fs_size, VkShaderEXT *out, unsigned id);

PUBLIC VkResult
isim_import_compiled(VkDevice device, const void *vs, size_t vs_size,
                     const void *fs, size_t fs_size, VkShaderEXT *out, unsigned id)
{
   if (id >= ISIM_DYNAMIC_FIRST)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   return isim_import_pair(device, vs, vs_size, fs, fs_size, out, id);
}

/* The recipe containers, ISR2 record tags (hex) and linkage blob versions
 * past 1 (L<n>) this driver decodes and honours. The runtime frames this
 * string after every native compile request, so a worker answers only in a form
 * this driver takes, or refuses by name.
 * Add a tag here in the commit that teaches isim_decode_recipe to honour it,
 * and to the names in tests/test-hk-isim-accept.c.
 * IH: fragment texture and information heaps indexed by bound textures.
 * TQ: DISPATCH v2 with a four-vertex triangle strip. TQ3: on AGX3C as well.
 * MCP: a gen1 mesh stage with a constant program (isim_mesh_stage()).
 * TC: DISPATCH v2 flag 2, and passes that resume with the private imageblock
 * word loaded: a tile function with barriers runs as a kernel between two
 * passes.
 * TR: a tile function that only reads tile memory, or writes the private
 * imageblock word.
 * TMS: DISPATCH v1 with 2, 4 or 8 samples a pixel. TM1: that draw runs the
 * function once for each pixel, wherever the hardware cuts its triangle.
 * TDA: struct isim_tile_dispatch_area, a dispatch over the tiles of the pass's
 * area and not of its attachments (hk_isim_tile.h).
 * TLA: DISPATCH flag 4, an instance of the draw for each layer of the pass.
 * IB: record 15 of any size up to 64 bytes, fragments that only read it or use
 * raster order groups, and helpers that see its attachments as colours.
 * OT1: object threadgroups of one and two threads (isim_object_stage()).
 * BC: the barycentric codes of a version 2 linkage blob.
 * VW: ISIM_RECIPE_VERTEX_WRITES_MEMORY.
 * OE: ISIM_RECIPE_EARLY_TESTS with ISIM_RECIPE_OWNS_PIXEL.
 * IMT: record 32 of version 2, writes to arrays, cubes and 3D textures.
 * OBS: an object function as a kernel on gen1 (hk_isim_object_kernel.h).
 * OGS: ISIM_LOAD_MESH_GRID in M5's object stage, with its two offsets.
 * MZ: a mesh stage whose fragment stage writes no colour, or without one
 * (isim_import_mesh()).
 * MPS: a mesh stage that writes a point size, and the point coordinate behind
 * it (isim_mesh_link()).
 * MCD: a mesh stage that writes clip distances.
 * MLV: a mesh stage whose vertices carry a layer/viewport word.
 * MP512: a mesh stage of up to 512 primitives a threadgroup, not 256.
 * MC5: M5 mesh and object stages with a constant program.
 * PC1: a fragment that keeps pixel classes 0 and 1 and orders several colour
 * partitions, or another than the first (isim_keeps_class_1()).
 * FTZ: the viewport depth ranges in the pointer table of record FUNCTIONS.
 * CSP: a constant program that spills (isim_stage_preamble()).
 * CO: Z behind other bindings in a version 2 linkage blob. */
#define ISIM_RECIPE_ACCEPT                                                     \
   "ISR1 ISR2 01 03 10 11 12 13 14 15 20 21 30 31 32 38 39 L2 "                \
   "FZ FW FD RC UL LD VA PO SW TA MCP TQ IH TC TR IB IBC OT1 "                 \
   "TQ3 BC VW OE IMT OBS OGS MZ MPS MCD MLV MP512 MC5 PC1 FTZ "                \
   "CSP TMS TLA CO TM1 TDA"
static const char isim_recipe_accept_text[] =
   "isim-accept " ISIM_RECIPE_ACCEPT " " ISIM_COMPUTE_ACCEPT;

PUBLIC const char *
isim_recipe_accept(void);

PUBLIC const char *
isim_recipe_accept(void)
{
   return isim_recipe_accept_text + sizeof("isim-accept ") - 1;
}

PUBLIC VkResult
isim_import_dynamic(VkDevice device, const void *vs, size_t vs_size,
                    const void *fs, size_t fs_size, VkShaderEXT *out,
                    const uint8_t *data, size_t len);

PUBLIC VkResult
isim_import_dynamic(VkDevice device, const void *vs, size_t vs_size,
                    const void *fs, size_t fs_size, VkShaderEXT *out,
                    const uint8_t *data, size_t len)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   return isim_import_pair(device, vs, vs_size, fs, fs_size, out,
                           dev ? isim_register_extra(dev->dev.chip, data, len) : 0);
}
