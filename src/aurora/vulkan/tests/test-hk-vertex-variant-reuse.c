/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A vertex or tessellation evaluation shader that lowers to the NIR and key
 * of an earlier one is built from that compile's result:
 *  1. It equals a fresh compile byte for byte, on every ISA, including the
 *     transform feedback layout and the hoistable constant program's NIR.
 *  2. State the backend does not read shares the compile; the NIR, the
 *     robustness and the set count do not.
 *  3. Threads compiling the shader at once run the backend for it once.
 *  4. Another device finds it in the disk cache.
 *  5. A damaged entry is compiled again.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "c11/threads.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/simple_mtx.h"
#include "vk_graphics_state.h"
#include "vk_pipeline_cache.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* Shader code goes to host memory. */
struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i)
      free(fake_code_storage[i].bo._map);
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   const unsigned i = p_atomic_inc_return(&fake_code_next) - 1;
   CHECK(i < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[i];
   memset(slot, 0, sizeof(*slot));
   slot->va.addr = dev->shader_base + (i + 1) * UINT64_C(0x100000);
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = calloc(1, alloc_size);
   CHECK(slot->bo._map);
   /* Hold a reference until free_fake_bos() releases the storage. */
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

/* Backend compiles */
static unsigned backend_compiles;

bool __real_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);
bool __wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);

bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   p_atomic_inc(&backend_compiles);
   return __real_agx_compile_shader_nir(nir, key, out);
}

bool __real_agx_compile_shader_nir_capture_ex(
   nir_shader *nir, struct agx_shader_key *key, struct agx_shader_part *out,
   struct blob *pre_preamble_blob, nir_shader **post_opt_nir);
bool __wrap_agx_compile_shader_nir_capture_ex(
   nir_shader *nir, struct agx_shader_key *key, struct agx_shader_part *out,
   struct blob *pre_preamble_blob, nir_shader **post_opt_nir);

bool
__wrap_agx_compile_shader_nir_capture_ex(nir_shader *nir,
                                         struct agx_shader_key *key,
                                         struct agx_shader_part *out,
                                         struct blob *pre_preamble_blob,
                                         nir_shader **post_opt_nir)
{
   p_atomic_inc(&backend_compiles);
   return __real_agx_compile_shader_nir_capture_ex(
      nir, key, out, pre_preamble_blob, post_opt_nir);
}

/* A disk cache of a few entries, outliving the devices that use it */
static struct {
   simple_mtx_t lock;
   struct {
      cache_key key;
      void *data;
      size_t size;
   } entries[64];
   unsigned count, hits;
} fake_disk = {.lock = SIMPLE_MTX_INITIALIZER};

void __wrap_disk_cache_compute_key(struct disk_cache *, const void *, size_t,
                                   cache_key);
void *__wrap_disk_cache_get(struct disk_cache *, const cache_key, size_t *);
void __wrap_disk_cache_put(struct disk_cache *, const cache_key, const void *,
                           size_t, struct cache_item_metadata *);

void
__wrap_disk_cache_compute_key(struct disk_cache *cache, const void *data,
                              size_t size, cache_key key)
{
   blake3_hash hash;
   _mesa_blake3_compute(data, size, hash);
   STATIC_ASSERT(sizeof(hash) >= sizeof(cache_key));
   memcpy(key, hash, sizeof(cache_key));
}

void *
__wrap_disk_cache_get(struct disk_cache *cache, const cache_key key,
                      size_t *size)
{
   void *copy = NULL;
   simple_mtx_lock(&fake_disk.lock);
   for (unsigned i = 0; i < fake_disk.count; ++i) {
      if (memcmp(fake_disk.entries[i].key, key, sizeof(cache_key)))
         continue;
      *size = fake_disk.entries[i].size;
      copy = malloc(*size);
      CHECK(copy);
      memcpy(copy, fake_disk.entries[i].data, *size);
      ++fake_disk.hits;
   }
   simple_mtx_unlock(&fake_disk.lock);
   return copy;
}

void
__wrap_disk_cache_put(struct disk_cache *cache, const cache_key key,
                      const void *data, size_t size,
                      struct cache_item_metadata *metadata)
{
   simple_mtx_lock(&fake_disk.lock);
   CHECK(fake_disk.count < ARRAY_SIZE(fake_disk.entries));
   const unsigned i = fake_disk.count++;
   memcpy(fake_disk.entries[i].key, key, sizeof(cache_key));
   fake_disk.entries[i].data = malloc(size);
   CHECK(fake_disk.entries[i].data);
   memcpy(fake_disk.entries[i].data, data, size);
   fake_disk.entries[i].size = size;
   simple_mtx_unlock(&fake_disk.lock);
}

static void
fake_disk_clear(void)
{
   for (unsigned i = 0; i < fake_disk.count; ++i)
      free(fake_disk.entries[i].data);
   fake_disk.count = fake_disk.hits = 0;
}

static VKAPI_ATTR void VKAPI_CALL
get_properties(VkPhysicalDevice pdev, VkPhysicalDeviceProperties *properties)
{
   memset(properties, 0, sizeof(*properties));
}

struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct vk_pipeline_cache *cache;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip, bool disk)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   CHECK(f->instance && f->pdev && f->dev);

   struct hk_instance *instance = f->instance;
   struct hk_physical_device *pdev = f->pdev;
   struct hk_device *dev = f->dev;

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->vk.dispatch_table.GetPhysicalDeviceProperties = get_properties;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));
   /* Only its address matters: every access is wrapped. */
   if (disk)
      pdev->vk.disk_cache = (struct disk_cache *)&fake_disk;

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->dev = pdev->dev;
   u_rwlock_init(&dev->shader_binary_cache.lock);

   f->cache = vk_pipeline_cache_create(
      &dev->vk,
      &(struct vk_pipeline_cache_create_info){
         .force_enable = true,
         .weak_ref = true,
         .intermediate_lru_bytes = 16 * 1024 * 1024,
         .skip_disk_cache = !disk,
      },
      NULL);
   CHECK(f->cache);
   dev->vk.mem_cache = f->cache;
}

static void
fixture_fini(struct fixture *f)
{
   vk_pipeline_cache_trim(f->cache);
   hk_shader_binary_cache_finish(f->dev);
   vk_pipeline_cache_destroy(f->cache, NULL);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

enum {
   VS_XFB = 1 << 0,
   VS_OTHER = 1 << 1,
};

/* Position from an input, scaled by a product of push constants that the
 * constant program computes, and one varying. */
static nir_shader *
build_vs(unsigned flags)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex variant reuse vs");
   b.shader->info.internal = false;

   nir_def *in = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                                .dest_type = nir_type_float32,
                                .io_semantics = {
                                   .location = VERT_ATTRIB_GENERIC0,
                                   .num_slots = 1,
                                });
   nir_def *push = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                          .base = 0, .range = 16);
   nir_def *scale = nir_fmul(&b, nir_fmul(&b, push, push),
                             nir_channel(&b, push, 3));
   if (flags & VS_OTHER)
      scale = nir_fadd_imm(&b, scale, 0.5);

   nir_store_output(&b, nir_fmul(&b, in, scale), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_io_xfb xfb = {0};
   if (flags & VS_XFB) {
      xfb.out[0].num_components = 4;
      xfb.out[0].buffer = 1;
      xfb.out[0].offset = 2;
   }
   nir_store_output(&b, in, nir_imm_int(&b, 0), .base = 1, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1},
                    .io_xfb = xfb);
   if (flags & VS_XFB) {
      b.shader->info.has_transform_feedback_varyings = true;
      b.shader->info.xfb_stride[1] = 8;
      nir_gather_xfb_info_from_intrinsics(b.shader);
      CHECK(b.shader->xfb_info && b.shader->xfb_info->output_count == 1);
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_tes(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TESS_EVAL, &agx_nir_options, "vertex variant reuse tes");
   b.shader->info.internal = false;
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   b.shader->info.tess.tcs_vertices_out = 3;

   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *push = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .base = 0, .range = 4);
   nir_def *pos = nir_vec4(&b, nir_channel(&b, coord, 0),
                           nir_fmul(&b, nir_channel(&b, coord, 1), push),
                           nir_imm_float(&b, 0), nir_imm_float(&b, 1));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_api_shader *
compile(struct fixture *f, nir_shader *nir,
        const struct vk_graphics_pipeline_state *state,
        const struct vk_pipeline_robustness_state *robustness,
        unsigned set_count)
{
   struct vk_descriptor_set_layout *layouts[4] = {0};
   CHECK(set_count <= ARRAY_SIZE(layouts));
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .nir = nir,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .robustness = robustness ? robustness : &vk_robustness_disabled,
      .set_layout_count = set_count,
      .set_layouts = layouts,
   };
   struct hk_api_shader *shader = NULL;
   CHECK(hk_compile_shader(f->dev, &info, state, &f->dev->vk.enabled_features,
                           &f->dev->vk.alloc, &shader) == VK_SUCCESS);
   CHECK(shader);
   return shader;
}

static void
destroy(struct fixture *f, struct hk_api_shader *shader)
{
   hk_api_shader_destroy(&f->dev->vk, &shader->vk, &f->dev->vk.alloc);
}

/* Compile without the memory cache, as every shader was before */
static struct hk_api_shader *
compile_fresh(struct fixture *f, nir_shader *nir)
{
   f->dev->vk.mem_cache = NULL;
   struct hk_api_shader *shader = compile(f, nir, NULL, NULL, 0);
   f->dev->vk.mem_cache = f->cache;
   return shader;
}

static void
serialize(struct fixture *f, struct hk_api_shader *shader, struct blob *blob)
{
   blob_init(blob);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, blob));
   CHECK(!blob->out_of_memory);
}

static void
check_same(struct fixture *f, struct hk_api_shader *a, struct hk_api_shader *b)
{
   struct blob blobs[2];
   serialize(f, a, &blobs[0]);
   serialize(f, b, &blobs[1]);
   CHECK(blobs[0].size == blobs[1].size);
   CHECK(!memcmp(blobs[0].data, blobs[1].data, blobs[0].size));
   blob_finish(&blobs[0]);
   blob_finish(&blobs[1]);

   CHECK(hk_api_num_variants(a) == hk_api_num_variants(b));
   for (unsigned v = 0; v < hk_api_num_variants(a); ++v) {
      const struct hk_shader *x = &a->variants[v], *y = &b->variants[v];
      CHECK(x->compiled == y->compiled);
      CHECK((x->bo != NULL) == (y->bo != NULL));
      CHECK((x->preamble_addr != 0) == (y->preamble_addr != 0));
      CHECK((x->only_linked != NULL) == (y->only_linked != NULL));
      CHECK(!memcmp(&x->counts, &y->counts, sizeof(x->counts)));
      CHECK(x->preamble_nir_size == y->preamble_nir_size);
      CHECK(!x->preamble_nir_size ||
            !memcmp(x->preamble_nir, y->preamble_nir, x->preamble_nir_size));
      /* Each shader has its own render-to-compute snapshot. */
      CHECK(x->fs2cs_nir_size == y->fs2cs_nir_size);
      CHECK(!x->fs2cs_nir || (x->fs2cs_nir != y->fs2cs_nir &&
                              x->fs2cs_id && y->fs2cs_id &&
                              x->fs2cs_id != y->fs2cs_id));
   }
}

static bool saw_preamble_nir, saw_fs2cs_nir;

static void
check_equal(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip, false);

   for (unsigned i = 0; i < 3; ++i) {
      nir_shader *nir[3];
      for (unsigned j = 0; j < ARRAY_SIZE(nir); ++j)
         nir[j] = i == 2 ? build_tes() : build_vs(i ? VS_XFB : 0);

      backend_compiles = 0;
      struct hk_api_shader *fresh = compile_fresh(&f, nir[0]);
      const unsigned expected = backend_compiles;
      CHECK(expected);

      struct hk_api_shader *first = compile(&f, nir[1], NULL, NULL, 0);
      CHECK(backend_compiles == 2 * expected);
      struct hk_api_shader *again = compile(&f, nir[2], NULL, NULL, 0);
      CHECK(backend_compiles == 2 * expected);

      check_same(&f, fresh, first);
      check_same(&f, fresh, again);
      if (i == 1) {
         const struct hk_shader *vs = &again->variants[HK_VS_VARIANT_HW];
         const struct hk_shader *sw = &again->variants[HK_VS_VARIANT_SW];
         CHECK((vs->compiled && vs->info.xfb_info.output_count == 1) ||
               (sw->compiled && sw->info.xfb_info.output_count == 1));
      }
      for (unsigned v = 0; v < hk_api_num_variants(again); ++v) {
         saw_preamble_nir |= again->variants[v].preamble_nir != NULL;
         saw_fs2cs_nir |= again->variants[v].fs2cs_nir != NULL;
      }

      /* The result outlives the shaders it came from. */
      destroy(&f, first);
      destroy(&f, again);
      again = compile(&f, i == 2 ? build_tes() : build_vs(i ? VS_XFB : 0),
                      NULL, NULL, 0);
      CHECK(backend_compiles == 2 * expected);
      check_same(&f, fresh, again);
      destroy(&f, again);
      destroy(&f, fresh);
   }
   fixture_fini(&f);
}

static void
check_key(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip, false);

   struct vk_input_assembly_state ia = {
      .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   struct vk_rasterization_state rs[2] = {
      {.cull_mode = VK_CULL_MODE_NONE},
      {.cull_mode = VK_CULL_MODE_BACK_BIT, .depth_bias = {.enable = true}},
   };
   struct vk_graphics_pipeline_state state[2] = {
      {.ia = &ia, .rs = &rs[0]},
      {.ia = &ia, .rs = &rs[1]},
   };
   struct vk_pipeline_robustness_state robust = vk_robustness_disabled;
   robust.uniform_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;

   struct hk_api_shader *shaders[5];
   backend_compiles = 0;
   shaders[0] = compile(&f, build_vs(0), &state[0], NULL, 0);
   unsigned compiles = backend_compiles;
   CHECK(compiles);

   /* The culling and the depth bias are not the vertex shader's. */
   shaders[1] = compile(&f, build_vs(0), &state[1], NULL, 0);
   CHECK(backend_compiles == compiles);

   shaders[2] = compile(&f, build_vs(VS_OTHER), &state[0], NULL, 0);
   CHECK(backend_compiles > compiles);
   compiles = backend_compiles;

   shaders[3] = compile(&f, build_vs(0), &state[0], &robust, 0);
   CHECK(backend_compiles > compiles);
   compiles = backend_compiles;

   shaders[4] = compile(&f, build_vs(0), &state[0], NULL, 3);
   CHECK(backend_compiles > compiles);

   for (unsigned i = 0; i < ARRAY_SIZE(shaders); ++i)
      destroy(&f, shaders[i]);
   fixture_fini(&f);
}

struct thread_job {
   struct fixture *f;
   nir_shader *nir;
   struct hk_api_shader *shader;
   unsigned *waiting;
};

static int
compile_thread(void *data)
{
   struct thread_job *job = data;
   p_atomic_dec(job->waiting);
   while (p_atomic_read(job->waiting))
      thrd_yield();
   job->shader = compile(job->f, job->nir, NULL, NULL, 0);
   return 0;
}

static void
check_threads(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip, false);

   backend_compiles = 0;
   struct hk_api_shader *fresh = compile_fresh(&f, build_vs(0));
   const unsigned expected = backend_compiles;

   thrd_t threads[8];
   struct thread_job jobs[ARRAY_SIZE(threads)];
   unsigned waiting = ARRAY_SIZE(threads);
   backend_compiles = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i) {
      jobs[i] = (struct thread_job){
         .f = &f,
         .nir = build_vs(0),
         .waiting = &waiting,
      };
   }
   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i)
      CHECK(thrd_create(&threads[i], compile_thread, &jobs[i]) ==
            thrd_success);
   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i)
      thrd_join(threads[i], NULL);
   CHECK(backend_compiles == expected);
   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i) {
      check_same(&f, fresh, jobs[i].shader);
      destroy(&f, jobs[i].shader);
   }
   destroy(&f, fresh);
   fixture_fini(&f);
}

static void
check_disk(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip, true);
   backend_compiles = 0;
   destroy(&f, compile(&f, build_vs(0), NULL, NULL, 0));
   const unsigned compiles = backend_compiles;
   CHECK(compiles && fake_disk.count && !fake_disk.hits);
   fixture_fini(&f);

   /* The next run of the application */
   fixture_init(&f, chip, true);
   struct hk_api_shader *fresh = compile_fresh(&f, build_vs(0));
   CHECK(backend_compiles == 2 * compiles);
   struct hk_api_shader *shader = compile(&f, build_vs(0), NULL, NULL, 0);
   CHECK(backend_compiles == 2 * compiles && fake_disk.hits);
   check_same(&f, fresh, shader);
   destroy(&f, shader);
   destroy(&f, fresh);
   fixture_fini(&f);

   /* Cut entries short, at several points, and lengthen them. */
   for (unsigned i = 0; i < 6; ++i) {
      for (unsigned e = 0; e < fake_disk.count; ++e) {
         const size_t size = fake_disk.entries[e].size;
         const size_t sizes[] = {1, 64, size / 2, size - 4, size - 1, size + 1};
         uint8_t *data = calloc(1, sizes[i]);
         CHECK(data);
         memcpy(data, fake_disk.entries[e].data, MIN2(size, sizes[i]));
         free(fake_disk.entries[e].data);
         fake_disk.entries[e].data = data;
         fake_disk.entries[e].size = sizes[i];
      }

      fixture_init(&f, chip, true);
      fresh = compile_fresh(&f, build_vs(0));
      backend_compiles = fake_disk.hits = 0;
      shader = compile(&f, build_vs(0), NULL, NULL, 0);
      CHECK(fake_disk.hits && backend_compiles == compiles);
      check_same(&f, fresh, shader);
      destroy(&f, shader);
      destroy(&f, fresh);
      fixture_fini(&f);
      fake_disk_clear();

      /* Store good entries again. */
      fixture_init(&f, chip, true);
      destroy(&f, compile(&f, build_vs(0), NULL, NULL, 0));
      fixture_fini(&f);
   }
   fake_disk_clear();
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      check_equal(chips[i]);
      check_key(chips[i]);
      check_threads(chips[i]);
      check_disk(chips[i]);
   }
   CHECK(saw_preamble_nir && saw_fs2cs_nir);
   glsl_type_singleton_decref();
   puts("hk vertex variant reuse: ok");
   return 0;
}
