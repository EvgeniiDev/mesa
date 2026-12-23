/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Draw into multisampled targets with and without multisampling
 * (GL_MULTISAMPLE), and check the sample positions of each render on its way to
 * the kernel. They hold for a whole render, so a draw that needs others has to
 * start a new one, which loads what the last one stored. Then check that lines
 * choose whole pixels without multisampling, and that the fragment shader
 * doesn't notice the samples. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx_hal200_draw_state.h"
#include "aurora/lib/agx_ppp.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

static const char *context = "";
static unsigned samples;

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %ux, %s: %s\n", __FILE__, __LINE__, samples,  \
                 context, #expr);                                              \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE    64
#define TARGETS (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH)

/* What happens to the targets: 'm' draws with multisampling, 's' without it,
 * and 'c' clears. 'M' and 'S' are draws that don't get as far as the pixels
 * (GL_RASTERIZER_DISCARD). renders: 'm' or 's' for each render that has to come
 * out. If there is one sample, a single one always does. */
static const struct {
   const char *steps, *renders;
} passes[] = {
   {"m", "m"},        {"s", "s"},     {"cm", "m"},    {"cs", "s"},
   {"ss", "s"},       {"scs", "s"},   {"mcm", "m"},   {"ms", "ms"},
   {"sm", "sm"},      {"msm", "msm"}, {"mmss", "ms"}, {"mcs", "ms"},
   {"cssmms", "sms"}, {"mSm", "m"},   {"sMs", "s"},   {"Ms", "s"},
};

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static struct agx_context *drawing;
static struct {
   struct drm_asahi_cmd_render cmd;
   bool stores_color;
} renders[8];
static unsigned num_renders;

static int
capture_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   struct drm_asahi_cmd_header h;
   for (size_t i = 0; i + sizeof(h) <= submit->cmdbuf_size;
        i += sizeof(h) + h.size) {
      memcpy(&h, data + i, sizeof(h));
      if (h.size > submit->cmdbuf_size - i - sizeof(h))
         break;
      if (h.cmd_type != DRM_ASAHI_CMD_RENDER)
         continue;
      CHECK(num_renders < ARRAY_SIZE(renders));
      struct drm_asahi_cmd_render *r = &renders[num_renders].cmd;
      memset(r, 0, sizeof(*r));
      memcpy(r, data + i + sizeof(h), MIN2(h.size, sizeof(*r)));

      const struct agx_batch *batch = NULL;
      for (unsigned b = 0; b < ARRAY_SIZE(drawing->batches.slots); ++b) {
         const struct agx_batch *slot = &drawing->batches.slots[b];
         if (!slot->vdm.bo)
            continue;
         /* Some chips read the stream through a second mapping. */
         const uint64_t stream = slot->vdm.g17p_vdm_alias
                                    ? slot->vdm.g17p_vdm_alias
                                    : slot->vdm.bo->va->addr;
         if (stream == r->vdm_ctrl_stream_base)
            batch = slot;
      }
      CHECK(batch);
      renders[num_renders++].stores_color = batch->resolve & PIPE_CLEAR_COLOR0;
   }
   return real_submit(dev, submit, virt);
}

/* The "Primitive MSAA" bit that the last draw has sent. M3 and later get their
 * state from these two functions. */
static bool whole_pixels;

bool __real_agx_hal200_draw_state_pack_bind_group(
   enum agx_chip chip, const struct agx_hal200_draw_state *state,
   struct agx_hal200_draw_state_packed *out);
bool __wrap_agx_hal200_draw_state_pack_bind_group(
   enum agx_chip chip, const struct agx_hal200_draw_state *state,
   struct agx_hal200_draw_state_packed *out);

bool
__wrap_agx_hal200_draw_state_pack_bind_group(
   enum agx_chip chip, const struct agx_hal200_draw_state *state,
   struct agx_hal200_draw_state_packed *out)
{
   whole_pixels = state->bresenham_lines;
   return __real_agx_hal200_draw_state_pack_bind_group(chip, state, out);
}

bool __real_agx_ppp_hal300_graphics_core_pack(
   enum agx_chip chip, const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *out);
bool __wrap_agx_ppp_hal300_graphics_core_pack(
   enum agx_chip chip, const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *out);

bool
__wrap_agx_ppp_hal300_graphics_core_pack(
   enum agx_chip chip, const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *out)
{
   whole_pixels = fields->primitive_msaa;
   return __real_agx_ppp_hal300_graphics_core_pack(chip, fields, out);
}

static const uint8_t *
batch_data(struct agx_batch *batch, uint64_t address, size_t size)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo) {
      const uint64_t base = (*bo)->va->addr;
      if (address >= base && address - base <= (*bo)->size &&
          size <= (*bo)->size - (address - base))
         return (const uint8_t *)agx_bo_map(*bo) + (address - base);
   }
   CHECK(!"the batch owns its state");
   return NULL;
}

/* On M1 and M2, the bit is in one of the records that the stream points to. A
 * draw leaves out those that stay the same. */
static void
read_records(struct agx_batch *batch, const uint8_t *cur)
{
   bool any = false;
   while (cur < batch->vdm.current) {
      uint32_t word;
      memcpy(&word, cur, sizeof(word));
      if (word >> 29 == AGX_VDM_BLOCK_TYPE_BARRIER) {
         cur += AGX_VDM_BARRIER_LENGTH;
         continue;
      }
      if (word >> 29 == AGX_VDM_BLOCK_TYPE_VDM_STATE_UPDATE) {
         /* The vertex shader, filled up to 8 bytes */
         cur += ALIGN_POT(AGX_VDM_STATE_LENGTH +
                             AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH +
                             AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH +
                             AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH +
                             AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH,
                          8);
         continue;
      }
      if (word >> 29 != AGX_VDM_BLOCK_TYPE_PPP_STATE_UPDATE)
         break;

      agx_unpack(stderr, cur, PPP_STATE, state);
      cur += AGX_PPP_STATE_LENGTH;
      const uint8_t *records = batch_data(
         batch, ((uint64_t)state.pointer_hi << 32) | state.pointer_lo,
         state.size_words * 4);
      agx_unpack(stderr, records, PPP_HEADER, header);
      CHECK(agx_ppp_update_size(&header) == state.size_words * 4);
      any = true;
      if (!header.cull)
         continue;

      /* What comes before it */
      header.cull = header.cull_2 = header.fragment_shader = false;
      header.occlusion_query = header.occlusion_query_2 = false;
      header.output_unknown = header.output_size = false;
      header.varying_word_2 = false;
      agx_unpack(stderr, records + agx_ppp_update_size(&header), CULL, cull);
      whole_pixels = cull.primitive_msaa;
   }
   CHECK(any);
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos =
      nir_vec4(&b, nir_fmul_imm(&b, x, 0.7), nir_fmul_imm(&b, y, 0.6),
               nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

/* Each shader that notices the samples is followed by what has to be left of it
 * without multisampling. */
enum fs {
   FS_MASK_OUT, /* gl_SampleMask[0] = 1 */
   FS_ONE_COLOR,
   FS_ID, /* a color from gl_SampleID */
   FS_ID_ZERO,
   FS_MASK_IN, /* a color from gl_SampleMaskIn[0] */
   FS_COVERED, /* what gl_SampleMaskIn[0] is with one sample */
   FS_ALL,     /* all three */
   FS_ALL_COVERED,
   FS_COUNT,
};

static nir_shader *
build_fs(enum fs fs, enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs%u", fs);
   nir_def *value = nir_imm_int(&b, 0);
   switch (fs) {
   case FS_ID:
      value = nir_load_sample_id(&b);
      break;
   case FS_MASK_IN:
      value = nir_load_sample_mask_in(&b);
      break;
   case FS_ALL:
      value = nir_iadd(&b, nir_load_sample_id(&b), nir_load_sample_mask_in(&b));
      break;
   case FS_COVERED:
   case FS_ALL_COVERED:
      value = nir_b2i32(&b, nir_inot(&b, nir_load_helper_invocation(&b, 1)));
      /* M6 adds masks to a shader that runs once per sample only later, so
       * there are none left to add. */
      if (fs == FS_ALL_COVERED && agx_chip_is_agx3d(chip))
         break;
      value = nir_iand(&b, value,
                       nir_u2u32(&b, nir_load_api_sample_mask_agx(&b)));
      /* The other chips have masked out the other samples of the pixel. Once
       * per pixel, none is left out. */
      if (fs == FS_ALL_COVERED)
         value = nir_iand_imm(&b, value, 0xff);
      break;
   default:
      break;
   }
   b.shader->info.fs.uses_sample_shading = fs == FS_ID || fs == FS_ALL;

   nir_def *red = nir_fmul_imm(&b, nir_u2f32(&b, value), 0.0625);
   nir_store_output(&b,
                    nir_vec4(&b, red, nir_imm_float(&b, 0.5),
                             nir_imm_float(&b, 0.75), nir_imm_float(&b, 1.0)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   if (fs == FS_MASK_OUT || fs == FS_ALL) {
      nir_store_output(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 1, .src_type = nir_type_int32,
                       .io_semantics = {
                          .location = FRAG_RESULT_SAMPLE_MASK,
                          .num_slots = 1,
                       });
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct pipe_surface
create_target(struct pipe_screen *screen, enum pipe_format format)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW | (util_format_is_depth_or_stencil(format)
                                           ? PIPE_BIND_DEPTH_STENCIL
                                           : PIPE_BIND_RENDER_TARGET),
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   agx_resource_set_valid(agx_resource(image), 0);
   return (struct pipe_surface){.texture = image, .format = format};
}

/* All samples in the center of the pixel, or where they normally are */
static uint32_t
positions(char render, bool can_move)
{
   if (samples == 1)
      return 0x88;
   if (render == 's' && can_move)
      return samples == 2 ? 0x8888 : 0x88888888;
   return samples == 2 ? 0x44cc : 0xeaa26e26;
}

static struct pipe_framebuffer_state
bind_targets(struct pipe_context *pctx)
{
   const struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = create_target(pctx->screen, PIPE_FORMAT_R8G8B8A8_UNORM),
      .zsbuf = create_target(pctx->screen, PIPE_FORMAT_Z32_FLOAT),
   };
   pctx->set_framebuffer_state(pctx, &fb);
   return fb;
}

static void
release_targets(struct pipe_context *pctx, struct pipe_framebuffer_state *fb)
{
   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&fb->cbufs[0].texture, NULL);
   pipe_resource_reference(&fb->zsbuf.texture, NULL);
}

static void
draw(struct pipe_context *pctx, enum mesa_prim mode)
{
   const struct pipe_draw_info info = {.mode = mode, .instance_count = 1};
   const struct pipe_draw_start_count_bias draw = {
      .count = mode == MESA_PRIM_LINES ? 2 : 3,
   };
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
}

/* Rasterizer states: with multisampling, without any pixels, and with only the
 * edges of triangles (GL_LINE) */
#define RS_MULTISAMPLE 1
#define RS_DISCARD     2
#define RS_EDGES       4
#define RS_COUNT       8

static void
check_pass(struct pipe_context *pctx, const char *steps, const char *want,
           bool can_move, void *rs[RS_COUNT])
{
   struct agx_context *ctx = agx_context(pctx);
   context = steps;
   struct pipe_framebuffer_state fb = bind_targets(pctx);
   num_renders = 0;

   for (const char *step = steps; *step; ++step) {
      if (*step == 'c') {
         const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};
         pctx->clear(pctx, TARGETS, ~0u, 0xff, NULL, &color, 1.0, 0);
      } else {
         const bool discard = *step == 'M' || *step == 'S';
         const bool multisample = *step == 'M' || *step == 'm';
         pctx->bind_rasterizer_state(
            pctx, rs[multisample * RS_MULTISAMPLE + discard * RS_DISCARD]);
         draw(pctx, MESA_PRIM_TRIANGLES);
         if (discard)
            continue;
      }

      const struct agx_batch *batch = agx_get_batch(ctx);
      CHECK(batch && !batch->native_rejected && !batch->draws_refused);
      CHECK(*step == 'c' || batch->draws);
      /* Nothing that was there before gets lost. */
      CHECK(((batch->load | batch->clear) & TARGETS) == TARGETS);
   }
   pctx->flush(pctx, NULL, 0);

   const unsigned count = samples > 1 && can_move ? strlen(want) : 1;
   printf("%ux %-6s %u render%s:", samples, steps, num_renders,
          num_renders == 1 ? "" : "s");
   for (unsigned i = 0; i < num_renders; ++i)
      printf(" %#llx", (unsigned long long)renders[i].cmd.ppp_multisamplectl);
   printf("\n");
   CHECK(num_renders == count);
   for (unsigned i = 0; i < count; ++i) {
      const struct drm_asahi_cmd_render *r = &renders[i].cmd;
      CHECK(r->samples == samples);
      CHECK(r->ppp_multisamplectl == positions(want[i], can_move));

      /* What one render stores, the next one loads. */
      agx_unpack(NULL, &r->zls_ctrl, ZLS_CONTROL, zls);
      CHECK(renders[i].stores_color && zls.z_store);
      CHECK(i == 0 || zls.z_load);
   }

   release_targets(pctx, &fb);
}

/* Lines and other primitives in turns, all in one render */
static void
check_lines(struct pipe_context *pctx, bool multisample, void *rs[RS_COUNT])
{
   static const struct {
      const char *name;
      enum mesa_prim mode;
      unsigned rs;
      bool lines;
   } draws[] = {
      {"triangle", MESA_PRIM_TRIANGLES, 0, false},
      {"line", MESA_PRIM_LINES, 0, true},
      {"triangle after a line", MESA_PRIM_TRIANGLES, 0, false},
      {"edges of a triangle", MESA_PRIM_TRIANGLES, RS_EDGES, true},
      {"triangle after edges", MESA_PRIM_TRIANGLES, 0, false},
      {"line strip", MESA_PRIM_LINE_STRIP, 0, true},
   };
   struct agx_context *ctx = agx_context(pctx);
   const enum agx_chip chip = agx_device(pctx->screen)->chip;
   struct pipe_framebuffer_state fb = bind_targets(pctx);

   printf("%ux, multisampling %s, whole pixels:", samples,
          multisample ? "on" : "off");
   whole_pixels = false;
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      context = draws[i].name;
      /* M5 and M6 don't draw these at all. */
      if ((draws[i].rs & RS_EDGES) && agx_chip_hal300_path(chip))
         continue;

      pctx->bind_rasterizer_state(
         pctx, rs[draws[i].rs | (multisample ? RS_MULTISAMPLE : 0)]);
      struct agx_batch *batch = agx_get_batch(ctx);
      const unsigned before = batch->draws;
      const uint8_t *state = batch->vdm.current;
      draw(pctx, draws[i].mode);
      CHECK(ctx->batch == batch && batch->draws == before + 1);
      CHECK(!batch->native_rejected && !batch->draws_refused);
      if (!agx_chip_native_agx3(chip) && !agx_chip_hal300_path(chip))
         read_records(batch, state);

      printf(" %u", whole_pixels);
      CHECK(whole_pixels == (draws[i].lines && !multisample && samples > 1));
   }
   printf("\n");
   pctx->flush(pctx, NULL, 0);
   num_renders = 0;
   release_targets(pctx, &fb);
}

/* The bound fragment shader, as compiled for a draw */
static const struct agx_compiled_shader *
compiled(struct pipe_context *pctx, void *rs)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_framebuffer_state fb = bind_targets(pctx);
   pctx->bind_rasterizer_state(pctx, rs);
   draw(pctx, MESA_PRIM_TRIANGLES);

   const struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch && !batch->native_rejected && !batch->draws_refused);
   const struct agx_compiled_shader *fs = ctx->fs;
   CHECK(fs && !fs->failed && fs->b.info.binary_size);
   pctx->flush(pctx, NULL, 0);
   num_renders = 0;
   release_targets(pctx, &fb);
   return fs;
}

static bool
same_size(const struct agx_compiled_shader *a,
          const struct agx_compiled_shader *b)
{
   return a->epilog_key.sample_shading == b->epilog_key.sample_shading &&
          a->b.info.binary_size == b->b.info.binary_size;
}

static bool
same_program(const struct agx_compiled_shader *a,
             const struct agx_compiled_shader *b)
{
   return same_size(a, b) &&
          !memcmp(a->b.binary, b->b.binary, a->b.info.binary_size);
}

static void
check_shaders(struct pipe_context *pctx, void *fs[FS_COUNT], void *rs[RS_COUNT])
{
   static const char *names[] = {"gl_SampleMask", "gl_SampleID",
                                 "gl_SampleMaskIn", "all three"};
   const bool m6 = agx_chip_is_agx3d(agx_device(pctx->screen)->chip);
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      context = names[i];
      pctx->bind_fs_state(pctx, fs[2 * i]);
      /* M6 refuses a gl_SampleMask from a shader that runs once per sample. */
      const struct agx_compiled_shader *on =
         m6 && 2 * i == FS_ALL ? NULL : compiled(pctx, rs[RS_MULTISAMPLE]);
      const struct agx_compiled_shader *off = compiled(pctx, rs[0]);
      pctx->bind_fs_state(pctx, fs[2 * i + 1]);
      const struct agx_compiled_shader *want = compiled(pctx, rs[0]);

      printf("%ux %s: %u bytes, without multisampling %u, expected %u\n",
             samples, names[i], on ? on->b.info.binary_size : 0,
             off->b.info.binary_size, want->b.info.binary_size);
      CHECK(!on || !same_program(on, want));

      /* With gl_SampleMaskIn the instructions are the same, but the compiler
       * may order them differently or choose other registers. */
      if (2 * i >= FS_MASK_IN)
         CHECK(same_size(off, want) && (!on || !same_program(off, on)));
      else
         CHECK(same_program(off, want));
   }
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   drawing = agx_context(pctx);
   struct agx_device *dev = agx_device(screen);
   real_submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   void *vs = pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()});
   void *fs[FS_COUNT];
   for (unsigned i = 0; i < FS_COUNT; ++i) {
      fs[i] = pctx->create_fs_state(
         pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                           .ir.nir = build_fs(i, dev->chip)});
      CHECK(fs[i]);
   }
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *rs[RS_COUNT];
   for (unsigned i = 0; i < RS_COUNT; ++i) {
      const unsigned fill =
         i & RS_EDGES ? PIPE_POLYGON_MODE_LINE : PIPE_POLYGON_MODE_FILL;
      rs[i] = pctx->create_rasterizer_state(
         pctx, &(struct pipe_rasterizer_state){
                  .fill_front = fill,
                  .fill_back = fill,
                  .cull_face = PIPE_FACE_NONE,
                  .multisample = !!(i & RS_MULTISAMPLE),
                  .rasterizer_discard = !!(i & RS_DISCARD),
                  .half_pixel_center = true,
                  .line_width = 1,
                  .depth_clip_near = true,
                  .depth_clip_far = true,
               });
      CHECK(rs[i]);
   }
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.rt[0].colormask = PIPE_MASK_RGBA});
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){
               .depth_enabled = true,
               .depth_writemask = true,
               .depth_func = PIPE_FUNC_LEQUAL,
            });
   CHECK(vs && ve && blend && zsa);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs[FS_ONE_COLOR]);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_blend_state(pctx, blend);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->set_viewport_states(pctx, 0, 1,
                             &(struct pipe_viewport_state){
                                .scale = {SIZE / 2, SIZE / 2, 0.5},
                                .translate = {SIZE / 2, SIZE / 2, 0.5},
                             });
   pctx->set_sample_mask(pctx, ~0);

   /* Real M6 kernels have this feature. The simulated one doesn't say so. */
   const uint64_t features = dev->params.features;
   if (agx_chip_is_agx3d(dev->chip))
      dev->params.features |= DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS;

   for (samples = 1; samples <= 4; samples *= 2) {
      for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i)
         check_pass(pctx, passes[i].steps, passes[i].renders, true, rs);
      check_lines(pctx, true, rs);
      check_lines(pctx, false, rs);
   }

   /* Without it, a kernel refuses other positions. The draws still arrive. */
   if (agx_chip_is_agx3d(dev->chip)) {
      printf("kernel without other sample positions\n");
      dev->params.features = features & ~DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS;
      samples = 4;
      for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i)
         check_pass(pctx, passes[i].steps, passes[i].renders, false, rs);
      check_lines(pctx, true, rs);
      check_lines(pctx, false, rs);
   }
   dev->params.features = features;

   for (samples = 2; samples <= 4; samples *= 2)
      check_shaders(pctx, fs, rs);

   dev->ops.submit = real_submit;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   for (unsigned i = 0; i < FS_COUNT; ++i)
      pctx->delete_fs_state(pctx, fs[i]);
   pctx->delete_vertex_elements_state(pctx, ve);
   for (unsigned i = 0; i < RS_COUNT; ++i)
      pctx->delete_rasterizer_state(pctx, rs[i]);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   return 0;
}
