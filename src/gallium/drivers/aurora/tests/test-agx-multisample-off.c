/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Draw into multisampled targets with and without multisampling
 * (GL_MULTISAMPLE), and check the sample positions of each render on its way to
 * the kernel. They hold for a whole render, so a draw that needs others has to
 * start a new one, which loads what the last one stored. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

#define SIZE     64
#define TARGETS  (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH)

/* What happens to the targets: 'm' draws with multisampling, 's' without it,
 * and 'c' clears. renders: 'm' or 's' for each render that has to come out. If
 * there is one sample, a single one always does. */
static const struct {
   const char *steps, *renders;
} passes[] = {
   {"m", "m"},     {"s", "s"},     {"cm", "m"},    {"cs", "s"},
   {"ss", "s"},    {"scs", "s"},   {"mcm", "m"},   {"ms", "ms"},
   {"sm", "sm"},   {"msm", "msm"}, {"mmss", "ms"}, {"mcs", "ms"},
   {"cssmms", "sms"},
};

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static struct drm_asahi_cmd_render renders[8];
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
      struct drm_asahi_cmd_render *r = &renders[num_renders++];
      memset(r, 0, sizeof(*r));
      memcpy(r, data + i + sizeof(h), MIN2(h.size, sizeof(*r)));
   }
   return real_submit(dev, submit, virt);
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos = nir_vec4(&b, nir_fmul_imm(&b, x, 0.7),
                           nir_fmul_imm(&b, y, 0.6), nir_imm_float(&b, 0.0),
                           nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "one-color");
   nir_store_output(&b, nir_imm_vec4(&b, 0.25, 0.5, 0.75, 1.0),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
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
      .bind = PIPE_BIND_SAMPLER_VIEW |
              (util_format_is_depth_or_stencil(format)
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

static void
check_pass(struct pipe_context *pctx, const char *steps, const char *want,
           bool can_move, void *rs[2])
{
   struct agx_context *ctx = agx_context(pctx);
   context = steps;
   struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = create_target(pctx->screen, PIPE_FORMAT_R8G8B8A8_UNORM),
      .zsbuf = create_target(pctx->screen, PIPE_FORMAT_Z32_FLOAT),
   };
   pctx->set_framebuffer_state(pctx, &fb);
   num_renders = 0;

   for (const char *step = steps; *step; ++step) {
      if (*step == 'c') {
         const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};
         pctx->clear(pctx, TARGETS, ~0u, 0xff, NULL, &color, 1.0, 0);
      } else {
         pctx->bind_rasterizer_state(pctx, rs[*step == 'm']);
         const struct pipe_draw_info info = {
            .mode = MESA_PRIM_TRIANGLES,
            .instance_count = 1,
         };
         const struct pipe_draw_start_count_bias draw = {.count = 3};
         pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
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
      printf(" %#llx", (unsigned long long)renders[i].ppp_multisamplectl);
   printf("\n");
   CHECK(num_renders == count);
   for (unsigned i = 0; i < count; ++i) {
      CHECK(renders[i].samples == samples);
      CHECK(renders[i].ppp_multisamplectl == positions(want[i], can_move));
   }

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&fb.cbufs[0].texture, NULL);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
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
   struct agx_device *dev = agx_device(screen);
   real_submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   void *vs = pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()});
   void *fs = pctx->create_fs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_fs()});
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *rs[2];
   for (unsigned i = 0; i < 2; ++i) {
      rs[i] = pctx->create_rasterizer_state(
         pctx, &(struct pipe_rasterizer_state){
                  .fill_front = PIPE_POLYGON_MODE_FILL,
                  .fill_back = PIPE_POLYGON_MODE_FILL,
                  .cull_face = PIPE_FACE_NONE,
                  .multisample = i,
                  .half_pixel_center = true,
                  .depth_clip_near = true,
                  .depth_clip_far = true,
               });
   }
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.rt[0].colormask = PIPE_MASK_RGBA});
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){
               .depth_enabled = true,
               .depth_writemask = true,
               .depth_func = PIPE_FUNC_LEQUAL,
            });
   CHECK(vs && fs && ve && rs[0] && rs[1] && blend && zsa);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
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
   }

   /* Without it, a kernel refuses other positions. The draws still arrive. */
   if (agx_chip_is_agx3d(dev->chip)) {
      printf("kernel without other sample positions\n");
      dev->params.features = features & ~DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS;
      samples = 4;
      for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i)
         check_pass(pctx, passes[i].steps, passes[i].renders, false, rs);
   }
   dev->params.features = features;

   dev->ops.submit = real_submit;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs[0]);
   pctx->delete_rasterizer_state(pctx, rs[1]);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   return 0;
}
