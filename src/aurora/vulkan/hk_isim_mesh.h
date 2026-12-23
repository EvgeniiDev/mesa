/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Apple-compiled Metal mesh render pipelines: a [[mesh]] program and its
 * fragment program, imported as a MESA_SHADER_MESH stage. Keep in sync with
 * iSim's tests/metal/native/mesh.py; the ABI is in mesh_tess.md there.
 *
 * Apple compiles a mesh function as a compute-class program that writes its
 * vertices and primitives with allocate_uvb/uvst and its per-primitive record
 * fields to the hardware per-primitive storage (SR 64/65), as Borealis' own
 * native mesh programs do. Mesh pipelines without an object function launch
 * through the same driver objects as Borealis' mesh-only pipelines: the
 * predicated object (gen1) or Apple's three-thread passthrough object (M5),
 * which publish the API grid as the mesh child grid, so the program's
 * threadgroup_position_in_grid is exact. On M5 the passthrough object reads
 * the grid from memory and publishes it whole as one launch at any size, so
 * every grid Vulkan allows and every indirect grid is exact. Gen1 splits
 * Borealis' own mesh grids past HK_MESH_LAUNCH_WGS into launches whose rows
 * only Borealis' programs rebuild, so an imported program's draw is one
 * launch instead (hk_build_predicated_mesh_object() with one_launch): the
 * object publishes the grid as it is when it fits one gen1 launch
 * (HK_MESH_ONE_LAUNCH_WGS, y within HK_MESH_LAUNCH_MAX_Y) and nothing
 * otherwise. A larger direct grid is refused at the draw
 * (isim_mesh_grid_ok()); an indirect grid past that draws nothing.
 *
 * An Apple object ([[object]]) function is imported on M5 as the
 * native task (object) stage Borealis' own M5 task shaders run as
 * (agx_nir_lower_m5_task()): the hardware launches it, it writes its payload
 * at the payload address (SR 62/63), after the 16-byte child-grid record
 * where the mesh function reads the grid, and
 * _agc.object.write_childcount publishes the child grid from lanes 0..2 with
 * UVSW, a count each. A threadgroup of one or two threads, which Metal
 * allows, runs the same program at its own size, as under Apple's driver.
 * The slot is Borealis' grid-record layout
 * (AGX_M5_TASK_RECORD_PAYLOAD_BYTES), backed by the kernel's task mesh
 * storage (hk_m5_task_record()). Gen1 runs task stages in software, as
 * kernels ahead of the render, and so an object function the worker made one
 * (hk_isim_object_kernel.h).
 */
#pragma once

#include "hk_isim.h"
#include "hk_isim_object.h"

#define ISIM_MESH_MAGIC "MSH1"
#define ISIM_OBJECT_MAGIC "OBJ1"
/* The object row's link: version 2, no varyings (mesh.py OBJECT_LINK). */
static const uint8_t isim_object_link[5] = {2, 0, 4, 0, 0};

struct isim_mesh {
   uint32_t max_vertices, max_primitives, topology, words, shared, total;
   uint32_t primitive_bytes, storage, address, threads;
};

/* The rows of the driver blob after the ISR1 recipe and its link. */
static bool
isim_mesh_trailer(const uint8_t *data, size_t len, struct isim_mesh *m, size_t *rest)
{
   const size_t size = 4 + sizeof(*m);
   if (!data || len < size + 13 || memcmp(data + len - size, ISIM_MESH_MAGIC, 4))
      return false;
   memcpy(m, data + len - size + 4, sizeof(*m));
   *rest = len - size;
   return m->max_vertices >= 1 && m->max_vertices <= 256 &&
          m->max_primitives >= 1 &&
          m->max_primitives <= AGX_VDM_MESH_MAX_PRIMITIVES &&
          m->topology <= 2 && m->words >= 4 && m->words <= 128 &&
          m->shared % 16 == 0 && m->total > m->shared && m->total <= 32768 &&
          m->primitive_bytes % 4 == 0 && m->primitive_bytes <= 0x1000 &&
          m->storage == m->primitive_bytes * m->max_primitives &&
          m->storage <= 4u * 0x1fff && m->address == (m->primitive_bytes != 0) &&
          m->threads >= 1 && m->threads <= 1024;
}

/* The OBJ1 section at the end of an object pipeline's driver blob (mesh.py
 * object_section()): the object row as a driver blob (chip, u32 recipe bytes,
 * recipe, isim_object_link), its program image, then the magic and these
 * words. */
struct isim_object {
   uint32_t payload, threads, shared, recipe, image;
};

static bool
isim_object_section(const uint8_t *data, size_t len, struct isim_object *o,
                    const uint8_t **row, size_t *row_len, const uint8_t **image,
                    size_t *rest)
{
   const size_t size = 4 + sizeof(*o);
   if (!data || len < size || memcmp(data + len - size, ISIM_OBJECT_MAGIC, 4))
      return false;
   memcpy(o, data + len - size + 4, sizeof(*o));
   const uint64_t row_size = 8ull + o->recipe + sizeof(isim_object_link);
   const uint64_t section = row_size + o->image + size;
   if (!o->recipe || !o->image || section > len)
      return false;
   *row = data + len - section;
   *row_len = row_size;
   *image = *row + row_size;
   *rest = len - section;
   return !memcmp(*image - sizeof(isim_object_link), isim_object_link,
                  sizeof(isim_object_link)) &&
          o->payload >= AGX_M5_TASK_RECORD_PAYLOAD_BYTES && o->payload % 4 == 0 &&
          o->threads >= 1 && o->threads <= 1024 && o->shared % 16 == 0 &&
          o->shared <= 32768;
}

#include "hk_isim_object_kernel.h"

/* The driver objects of a mesh-only pipeline, as hk_compile_shader builds
 * them for a Vulkan mesh shader without a task shader; with task_kernel, the
 * gen1 one behind a task kernel. */
static VkResult
isim_mesh_objects(struct hk_device *dev, struct hk_api_shader *obj, bool task_kernel)
{
   const struct vk_pipeline_robustness_state robustness = {0};
   const enum hk_feature_key features = hk_make_feature_key(
      dev->dev.chip, NULL, NULL, VK_SHADER_STAGE_MESH_BIT_EXT, 0);
   if (!agx_chip_gen1_mesh(dev->dev.chip)) {
      struct hk_shader *object = &obj->variants[HK_MESH_VARIANT_RAST];
      uint8_t body[64], size;
      if (!agx3_mesh_passthrough_object(0, body, &size))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      object->b.binary = malloc(size);
      if (!object->b.binary)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      memcpy(object->b.binary, body, size);
      object->code_ptr = object->b.binary;
      object->code_size = size;
      object->info.stage = MESA_SHADER_TASK;
      object->b.info.stage = MESA_SHADER_TASK;
      object->b.info.binary_size = size;
      object->b.info.main_size = size;
      object->b.info.nr_gprs = 8;
      object->b.info.workgroup_size[0] = 3;
      object->b.info.workgroup_size[1] = object->b.info.workgroup_size[2] = 1;
      VkResult result = hk_init_link_ht(object, MESA_SHADER_TASK);
      if (result == VK_SUCCESS)
         result = hk_upload_shader(dev, object);
      if (result != VK_SUCCESS)
         return result;
      hk_m5_mesh_passthrough_linked(object);
      object->compiled = true;
   }
   nir_shader *object_nir = task_kernel
      ? hk_build_task_mesh_object(dev->dev.chip)
      : hk_build_predicated_mesh_object(dev->dev.chip, true);
   if (!object_nir)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   struct hk_shader *predicated = &obj->variants[HK_MESH_VARIANT_PREDICATED_OBJECT];
   VkResult result = hk_compile_nir(dev, NULL, object_nir, 0, &robustness, NULL,
                                    features, predicated, MESA_SHADER_TASK,
                                    true, NULL, 0, 0);
   if (result == VK_SUCCESS)
      predicated->info.writes_external_memory = false;
   return result;
}

static VkResult
isim_mesh_stage(struct hk_device *dev, struct hk_api_shader *obj, unsigned id,
                const struct isim_mesh *m, const uint32_t threads[3],
                const void *text, const uint8_t *digest)
{
   const struct isim_recipe *r = isim_recipe_for(id);
   const struct isim_stage *p = &r->stages[0];
   struct hk_shader *s = hk_main_mesh_variant(obj);
   const uint64_t total = (uint64_t)threads[0] * threads[1] * threads[2];
   /* A mesh function that samples a texture or computes with its constants
    * keeps a constant program ahead of entry, which its loader runs
    * (hk_upload_native_mesh_program()). The mesh state has no known place for
    * a staging footprint of it; Apple's compiler has given none so far. */
   if (!p->size || p->entry >= p->size || p->pre_size > p->entry ||
       (p->pre_size && p->pre_staging) || !p->gprs ||
       p->gprs > 256 || p->uniforms > 512 || r->packed || !total || total > m->threads ||
       threads[0] > 1024 || threads[1] > 1024 || threads[2] > 64)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->b.binary = malloc(p->size);
   if (!s->b.binary)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(s->b.binary, text, p->size);
   s->code_ptr = s->b.binary;
   s->code_size = p->size;
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, digest, sizeof(blake3_hash));
   s->info.isim_monolithic = true;
   s->info.isim_recipe = id;
   s->info.stage = MESA_SHADER_MESH;
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->info.agx3_root_reads = HK_ROOT_READS_PUSH | HK_ROOT_READS_ADDRESS;
   s->info.agx3_push_read_dwords = UINT64_MAX;
   s->info.reads_external_memory = true;
   s->info.writes_external_memory = !!(r->flags & ISIM_RECIPE_VERTEX_WRITES_MEMORY);
   /* Its dense texture and sampler tables (pointers 49 and 53) come from the
    * stage's pushed resource IDs like a vertex stage's
    * (isim_graphics_ranges()). */
   bool heap = false;
   for (unsigned j = 0; j < p->ptr_count && j < ARRAY_SIZE(p->pointers); j++)
      heap |= p->pointers[j] == ISIM_POINTER_TEXTURE_HEAP;
   s->info.reads_images = p->textures != 0 || heap;
   struct agx_shader_info *i = &s->b.info;
   *i = (struct agx_shader_info){
      .stage = MESA_SHADER_MESH, .nr_gprs = p->gprs, .scratch_size = p->scratch,
      .binary_size = p->size, .main_size = p->size - p->entry,
      .main_offset = p->entry, .agx3_staging_known = true,
      .agx3_staging_halfs = p->staging,
      .agx3_root_uniform_usage_valid = true, .push_count = p->uniforms,
      /* M5 programs take threadgroup memory in 64-byte units
       * (agx3_g17g_mesh_program_generate()). */
      .local_size = agx_chip_gen1_mesh(dev->dev.chip) ? m->total
                                                      : ALIGN_POT(m->total, 64),
      .workgroup_size = {threads[0], threads[1], threads[2]},
   };
   if (!isim_stage_preamble(dev, r, p, false, i))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const struct isim_extra *row = &isim_extra_rows[id - ISIM_DYNAMIC_FIRST];
   if (!isim_mesh_link(s, false, row->link, row->len) || s->info.uvs.size != m->words)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->info.default_layer_zero = !(s->b.info.outputs & VARYING_BIT_LAYER);
   /* A point has the size its mesh function writes, and nothing else has one. */
   if ((m->topology == 0) != (s->info.uvs.components[VARYING_SLOT_PSIZ] != 0))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->info.uvs.mesh_primitive_page = m->address;
   struct hk_mesh_info *mesh = &s->info.mesh;
   mesh->max_vertices = m->max_vertices;
   mesh->max_primitives = m->max_primitives;
   mesh->prim = m->topology == 0 ? MESA_PRIM_POINTS :
                m->topology == 1 ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
   mesh->primitive_stride_B = m->primitive_bytes;
   mesh->g17p_storage_B = m->storage;
   for (unsigned k = 0; k < 3; ++k)
      mesh->local_size[k] = threads[k];
   mesh->vertex_outputs = s->b.info.outputs;
   VkResult result = hk_upload_shader(dev, s);
   s->compiled = result == VK_SUCCESS;
   return result;
}

/* A mesh pipeline: out[0] is the mesh stage, out[1] the fragment stage, or
 * null for a recipe without one (accept form MZ), which draws with the empty
 * fragment a pipeline without a fragment stage has: depth, stencil and
 * visibility come from rasterization alone. The Metal
 * threadsPerMeshThreadgroup is a draw-time size that Borealis bakes into the
 * mesh state, so each distinct size is its own import. */
PUBLIC VkResult
isim_import_mesh(VkDevice device, const void *ms, size_t ms_size,
                 const void *fs, size_t fs_size, const uint32_t *threads,
                 VkShaderEXT *out, const uint8_t *data, size_t len);

/* task_kernel: the pipeline has an object function that runs as a kernel. */
static VkResult
isim_import_mesh_stages(struct hk_device *dev, const void *ms, size_t ms_size,
                        const void *fs, size_t fs_size, const uint32_t *threads,
                        bool task_kernel, VkShaderEXT *out, const uint8_t *data,
                        size_t len)
{
   struct isim_mesh m;
   size_t rest;
   if (!out || !ms || !threads || !isim_mesh_trailer(data, len, &m, &rest) ||
       dev->vk.shader_ops != &hk_device_shader_ops ||
       (!agx_chip_gen1_mesh(dev->dev.chip) &&
        (!agx_chip_g17_m5(dev->dev.chip) ||
         !(dev->dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2))))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   /* A device without mesh shaders binds no mesh stage at all, and says so only
    * in a debug build. */
   if (!hk_device_physical(dev)->vk.supported_features.meshShader) {
      mesa_loge("isim: mesh function refused on %s: the kernel does not protect "
                "the output of mesh renders",
                isim_target(dev->dev.chip) ?: "this chip");
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   /* The row names its chip; isim_register_extra() takes only the device's own. */
   const unsigned id = isim_register_extra(dev->dev.chip, data, rest);
   const struct isim_recipe *r = isim_recipe_for(id);
   if (!id || !r || (isim_recipe_fragment(r) && !fs) ||
       ms_size != r->stages[0].size || fs_size != r->stages[1].size ||
       isim_extra_rows[id - ISIM_DYNAMIC_FIRST].link[0] != 2)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   /* As in isim_import_pair(): the fragment stage may write no colour, and
    * there is none where the recipe names none. */
   const unsigned count = isim_recipe_fragment(r) ? 2 : 1;
   blake3_hash digests[2];
   for (unsigned i = 0; i < count; ++i) {
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(i ? fs : ms, i ? fs_size : ms_size, digests[i]);
      _mesa_blake3_format(hex, digests[i]);
      if (strcmp(hex, r->stages[i].digest))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   /* The size is part of the mesh object's identity. */
   {
      struct mesa_blake3 ctx;
      _mesa_blake3_init(&ctx);
      _mesa_blake3_update(&ctx, ms, ms_size);
      _mesa_blake3_update(&ctx, threads, 3 * sizeof(uint32_t));
      _mesa_blake3_final(&ctx, digests[0]);
   }
   struct hk_api_shader *obj[2] = {NULL, NULL};
   VkResult result = VK_SUCCESS;
   for (unsigned i = 0; i < count; ++i) {
      const mesa_shader_stage stage = i ? MESA_SHADER_FRAGMENT : MESA_SHADER_MESH;
      obj[i] = vk_shader_zalloc(&dev->vk, &hk_shader_ops, stage, NULL,
                                hk_api_shader_size(stage, 0));
      if (!obj[i])
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (result == VK_SUCCESS)
      result = isim_mesh_stage(dev, obj[0], id, &m, threads, ms, digests[0]);
   if (result == VK_SUCCESS)
      result = isim_mesh_objects(dev, obj[0], task_kernel);
   if (result == VK_SUCCESS && obj[1])
      result = isim_compiled_stage_linked(dev, &obj[1]->variants[0], id, true, fs,
                                            digests[1], true);
   if (result != VK_SUCCESS) {
      for (unsigned j = 0; j < 2; ++j)
         if (obj[j])
            hk_api_shader_destroy(&dev->vk, &obj[j]->vk, NULL);
      return result;
   }
   out[0] = vk_shader_to_handle(&obj[0]->vk);
   out[1] = obj[1] ? vk_shader_to_handle(&obj[1]->vk) : VK_NULL_HANDLE;
   return VK_SUCCESS;
}

PUBLIC VkResult
isim_import_mesh(VkDevice device, const void *ms, size_t ms_size,
                 const void *fs, size_t fs_size, const uint32_t *threads,
                 VkShaderEXT *out, const uint8_t *data, size_t len)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   return isim_import_mesh_stages(dev, ms, ms_size, fs, fs_size, threads, false,
                                  out, data, len);
}

/* The task stage of an object pipeline from Apple's object program. threads
 * is the draw's threadsPerObjectThreadgroup, at most what Apple compiled
 * for. */
static VkResult
isim_object_stage(struct hk_device *dev, struct hk_api_shader *obj, unsigned id,
                  const struct isim_object *o, const uint32_t threads[3],
                  const void *text, const uint8_t *digest)
{
   const struct isim_recipe *r = isim_recipe_for(id);
   const struct isim_stage *p = &r->stages[0];
   struct hk_shader *s = &obj->variants[0];
   const uint64_t total = (uint64_t)threads[0] * threads[1] * threads[2];
   if (!p->size || p->size != o->image || p->entry >= p->size ||
       p->pre_size > p->entry ||
       (p->pre_size && (p->pre_staging || !agx_chip_g17_m5(dev->dev.chip))) ||
       !p->gprs || p->gprs > 256 || p->uniforms > 512 || p->textures ||
       p->samplers || r->packed || r->classes || !total || total > o->threads ||
       threads[0] > 1024 || threads[1] > 1024 || threads[2] > 64 ||
       o->payload - AGX_M5_TASK_RECORD_PAYLOAD_BYTES >
          hk_m5_task_payload_limit(dev->dev.params.features))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->b.binary = malloc(p->size);
   if (!s->b.binary)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(s->b.binary, text, p->size);
   s->code_ptr = s->b.binary;
   s->code_size = p->size;
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, digest, sizeof(blake3_hash));
   s->info.isim_monolithic = true;
   s->info.isim_recipe = id;
   s->info.stage = MESA_SHADER_TASK;
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->info.agx3_root_reads = HK_ROOT_READS_PUSH | HK_ROOT_READS_ADDRESS;
   s->info.agx3_push_read_dwords = UINT64_MAX;
   s->info.reads_external_memory = true;
   s->info.writes_external_memory = true;
   s->b.info = (struct agx_shader_info){
      .stage = MESA_SHADER_TASK, .nr_gprs = p->gprs, .scratch_size = p->scratch,
      .binary_size = p->size, .main_size = p->size - p->entry,
      .main_offset = p->entry, .agx3_staging_known = true,
      .agx3_staging_halfs = p->staging,
      .agx3_root_uniform_usage_valid = true, .push_count = p->uniforms,
      .local_size = agx_chip_gen1_mesh(dev->dev.chip) ? o->shared
                                                      : ALIGN_POT(o->shared, 64),
      .workgroup_size = {threads[0], threads[1], threads[2]},
   };
   if (!isim_stage_preamble(dev, r, p, false, &s->b.info))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   /* The record and payload slot (agx_vdm_m5_mesh_set_task_payload()). Apple's
    * object writes the record only for a mesh function that reads the grid,
    * and its payload then starts after it, else at the slot's start. */
   struct hk_mesh_info *mesh = &s->info.mesh;
   mesh->payload_size_B = o->payload;
   mesh->m5_no_grid_record = false;
   for (unsigned k = 0; k < 3; ++k)
      mesh->local_size[k] = threads[k];
   VkResult result = hk_init_link_ht(s, MESA_SHADER_TASK);
   if (result == VK_SUCCESS)
      result = hk_upload_shader(dev, s);
   s->compiled = result == VK_SUCCESS && s->only_linked;
   return s->compiled ? VK_SUCCESS : result != VK_SUCCESS ? result
                                    : VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
}

/* The most payload bytes of an object function on this device, or why it runs
 * none (hk_isim_object.h). Known before any shader is imported. */
PUBLIC int32_t
isim_object_payload_limit(VkDevice device);

PUBLIC int32_t
isim_object_payload_limit(VkDevice device)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   return isim_object_payload_max(dev->dev.chip, dev->dev.params.features);
}

/* An object pipeline: out[0] is the task (object) stage, out[1] the mesh and
 * out[2] the fragment stage, null for a recipe without one, for
 * isim_create_graphics_pipeline(). threads are
 * threadsPerMeshThreadgroup, object_threads threadsPerObjectThreadgroup: both
 * are baked into the imported stages. */
PUBLIC VkResult
isim_import_object_mesh(VkDevice device, const void *ms, size_t ms_size,
                        const void *fs, size_t fs_size, const uint32_t *threads,
                        const uint32_t *object_threads, VkShaderEXT *out,
                        const uint8_t *data, size_t len);

PUBLIC VkResult
isim_import_object_mesh(VkDevice device, const void *ms, size_t ms_size,
                        const void *fs, size_t fs_size, const uint32_t *threads,
                        const uint32_t *object_threads, VkShaderEXT *out,
                        const uint8_t *data, size_t len)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct isim_object o;
   const uint8_t *row, *image;
   size_t row_len, rest;
   if (!out || !object_threads ||
       !isim_object_section(data, len, &o, &row, &row_len, &image, &rest) ||
       dev->vk.shader_ops != &hk_device_shader_ops)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const int32_t payload =
      isim_object_payload_max(dev->dev.chip, dev->dev.params.features);
   if (payload < 0) {
      mesa_loge("isim: object function refused on %s: %s",
                isim_target(dev->dev.chip) ?: "this chip",
                payload == ISIM_OBJECT_UNSUPPORTED
                   ? "no form of the object stage runs on this chip"
                   : "the kernel binds no task mesh storage "
                     "(DRM_ASAHI_FEATURE_TASK_MESH_STORAGE)");
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   /* A row is a driver blob: the chip and the recipe's size come first. */
   const uint8_t *recipe = row + 8;
   const bool kernel = isim_object_is_kernel(recipe, o.recipe);
   if (kernel != agx_chip_gen1_mesh(dev->dev.chip) ||
       o.payload - AGX_M5_TASK_RECORD_PAYLOAD_BYTES > (uint32_t)payload) {
      mesa_loge("isim: object function refused: the hardware's form for a kernel's, or the "
                "reverse, or a payload past %d bytes", payload);
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   unsigned id = 0;
   blake3_hash own, digest;
   _mesa_blake3_compute(image, o.image, own);
   if (!kernel) {
      id = isim_register_extra(dev->dev.chip, row, row_len);
      const struct isim_recipe *r = isim_recipe_for(id);
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_format(hex, own);
      if (!id || !r || r->classes || strcmp(hex, r->stages[0].digest))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   {
      /* The draw's object threadgroup is part of the stage's identity. */
      struct mesa_blake3 ctx;
      _mesa_blake3_init(&ctx);
      _mesa_blake3_update(&ctx, image, o.image);
      _mesa_blake3_update(&ctx, object_threads, 3 * sizeof(uint32_t));
      if (kernel) {
         _mesa_blake3_update(&ctx, recipe, o.recipe);
         _mesa_blake3_update(&ctx, &o, sizeof(o));
      }
      _mesa_blake3_final(&ctx, digest);
   }
   VkResult result = isim_import_mesh_stages(dev, ms, ms_size, fs, fs_size, threads,
                                             kernel, out + 1, data, rest);
   if (result != VK_SUCCESS)
      return result;
   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, MESA_SHADER_TASK, NULL,
                       hk_api_shader_size(MESA_SHADER_TASK, 0));
   result = !obj     ? VK_ERROR_OUT_OF_HOST_MEMORY
            : kernel ? isim_object_kernel_stage(dev, obj, recipe, &o, object_threads,
                                                image, own, digest)
                     : isim_object_stage(dev, obj, id, &o, object_threads, image, digest);
   if (result != VK_SUCCESS) {
      if (obj)
         hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
      for (unsigned j = 1; j < 3; ++j)
         if (out[j])
            vk_shader_unref(&dev->vk, vk_shader_from_handle(out[j]));
      return result;
   }
   out[0] = vk_shader_to_handle(&obj->vk);
   return VK_SUCCESS;
}

/* Whether a mesh draw of this grid launches it as the one grid Apple's
 * program reads. An empty grid (0, 0, 0) asks about an indirect draw, whose
 * grid only the GPU knows. On M5 the passthrough object publishes the grid
 * from memory in one dispatch (hk_draw_mesh_native()): any grid within the
 * device's mesh workgroup limits, and any indirect grid. Gen1 publishes the
 * API grid unchanged in one launch (hk_draw_mesh_g17p()): a grid that fits
 * one launch (hk_mesh_launch_fits() at HK_MESH_ONE_LAUNCH_WGS), and any
 * indirect grid, one past that drawing nothing. Callers refuse other
 * draws. */
PUBLIC bool
isim_mesh_grid_ok(VkDevice device, uint32_t x, uint32_t y, uint32_t z);

PUBLIC bool
isim_mesh_grid_ok(VkDevice device, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (agx_chip_g17_m5(dev->dev.chip)) {
      const struct vk_properties *limits = &hk_device_physical(dev)->vk.properties;
      if (!x && !y && !z)
         return true;
      return x && y && z && x <= limits->maxMeshWorkGroupCount[0] &&
             y <= limits->maxMeshWorkGroupCount[1] &&
             z <= limits->maxMeshWorkGroupCount[2] &&
             (uint64_t)x * y * z <= limits->maxMeshWorkGroupTotalCount;
   }
   if (!x && !y && !z)
      return true;
   return x && y && z && hk_mesh_launch_fits(x, y, z, HK_MESH_ONE_LAUNCH_WGS);
}

/* Whether an object draw of this grid runs: isim_mesh_grid_ok() for the grid
 * of a pipeline with an object function, whose own threadgroups it counts. An
 * empty grid (0, 0, 0) asks about an indirect draw. Gen1 runs both, in the
 * task limits (hk_draw_mesh_sw_task()). M5 patches an indirect launch with a
 * predicate that only Borealis' own task shaders read
 * (hk_m5_task_predicate), so not that one. */
PUBLIC bool
isim_object_grid_ok(VkDevice device, uint32_t x, uint32_t y, uint32_t z);

PUBLIC bool
isim_object_grid_ok(VkDevice device, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const bool gen1 = agx_chip_gen1_mesh(dev->dev.chip);
   const struct vk_properties *limits = &hk_device_physical(dev)->vk.properties;
   if (!x && !y && !z)
      return gen1;
   return (gen1 || agx_chip_g17_m5(dev->dev.chip)) && x && y && z &&
          x <= limits->maxTaskWorkGroupCount[0] &&
          y <= limits->maxTaskWorkGroupCount[1] &&
          z <= limits->maxTaskWorkGroupCount[2] &&
          (uint64_t)x * y * z <= limits->maxTaskWorkGroupTotalCount;
}

/* isim_object_grid_ok() for a draw with this object function, a task stage of
 * isim_import_object_mesh(). Gen1 keeps an entry with the payload of each
 * object threadgroup. It allocates those of a known grid with the recording
 * up to a limit, and more would have to fit the geometry heap: not that
 * draw. */
PUBLIC bool
isim_object_draw_ok(VkDevice device, VkShaderEXT object, uint32_t x,
                    uint32_t y, uint32_t z);

PUBLIC bool
isim_object_draw_ok(VkDevice device, VkShaderEXT object, uint32_t x,
                    uint32_t y, uint32_t z)
{
   struct hk_api_shader *task =
      container_of(vk_shader_from_handle(object), struct hk_api_shader, vk);
   if (!object || !isim_object_grid_ok(device, x, y, z))
      return false;
   const struct hk_shader *s = &task->variants[0];
   return !s->info.isim_compute ||
          hk_task_entries_in_pool((uint64_t)x * y * z,
                                  s->info.mesh.payload_size_B);
}
