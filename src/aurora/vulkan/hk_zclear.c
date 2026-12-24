/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "aurora/lib/agx_chip.h"
#include "util/os_misc.h"
#include "util/set.h"
#include "util/u_atomic.h"

#include "agx_pack.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

static once_flag hk_zclear_env_once = ONCE_FLAG_INIT;
static const char *hk_zclear_stats_path;
static uint32_t hk_zclear_stats_every;

/* HK_ZCLEAR_STATS=<file>: append the counters to the file every
 * HK_ZCLEAR_STATS_EVERY submissions (1024 unless given). */
static void
hk_zclear_env_init(void)
{
   const char *every = os_get_option("HK_ZCLEAR_STATS_EVERY");
   hk_zclear_stats_every = every ? MAX2(atoi(every), 1) : 1024;
   hk_zclear_stats_path = os_get_option("HK_ZCLEAR_STATS");
   hk_zclear_stats_enabled = hk_zclear_stats_path != NULL;
}

static void
hk_zclear_init_stats_once(void)
{
   call_once(&hk_zclear_env_once, hk_zclear_env_init);
}

/* Depth layers that hold one value (struct hk_zclear_state). Only for chips
 * whose draws run the invalidation hook in hk_m5_note_render_resources(). */
bool
hk_zclear_device_enabled(const struct hk_device *dev)
{
   hk_zclear_init_stats_once();
   return agx_chip_zclear_depth_load(dev->dev.chip);
}

static inline bool
hk_zclear_overlaps(const struct hk_zclear_range *r, uint64_t lo, uint64_t hi)
{
   return r->lo < hi && lo < r->hi;
}

void
hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled || lo >= hi)
      return;

   unsigned kept = 0;
   for (unsigned i = 0; i < z->layer_count; ++i) {
      if (hk_zclear_overlaps(&z->layers[i].data, lo, hi) ||
          hk_zclear_overlaps(&z->layers[i].meta, lo, hi))
         continue;
      if (kept != i)
         z->layers[kept] = z->layers[i];
      kept++;
   }
   z->layer_count = kept;

   if (z->wrote_unknown)
      return;
   for (unsigned i = 0; i < z->range_count; ++i) {
      if (z->ranges[i].lo <= lo && hi <= z->ranges[i].hi)
         return;
   }
   if (z->range_count == HK_ZCLEAR_RANGES) {
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_ALL_RANGES);
      z->wrote_unknown = true;
      return;
   }
   z->ranges[z->range_count++] = (struct hk_zclear_range){lo, hi};
}

void
hk_zclear_write_image(struct hk_cmd_buffer *cmd, const struct hk_image *image)
{
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_zclear_write(cmd, lo, hi);
}

/* The texel and metadata ranges of `count` layers of a plane. */
static void
hk_zclear_layer_ranges(const struct hk_image *image, unsigned plane,
                       unsigned first, unsigned count,
                       struct hk_zclear_range *data,
                       struct hk_zclear_range *meta)
{
   const struct ail_layout *layout = &image->planes[plane].layout;
   const uint64_t base = hk_image_base_address(image, plane);

   *meta = (struct hk_zclear_range){0, 0};
   /* A single layer has no layer stride: the whole plane, texels and
    * metadata, as one range. */
   if (layout->depth_px == 1) {
      data->lo = base;
      data->hi = base + layout->size_B;
      return;
   }

   data->lo = base + (uint64_t)first * layout->layer_stride_B;
   data->hi = data->lo + (uint64_t)count * layout->layer_stride_B;
   if (layout->compressed) {
      meta->lo = base + layout->metadata_offset_B +
                 (uint64_t)first * layout->compression_layer_stride_B;
      meta->hi =
         meta->lo + (uint64_t)count * layout->compression_layer_stride_B;
   }
}

void
hk_zclear_write_layers(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                       unsigned plane, unsigned first, unsigned count)
{
   if (!cmd->zclear.enabled || plane >= image->plane_count)
      return;

   const struct hk_image_plane *p = &image->planes[plane];
   if (!p->addr)
      return;

   /* Only a plain two-dimensional array is laid out layer by layer the way
    * hk_zclear_layer_ranges() assumes; anything else is written whole. */
   if (image->vk.image_type != VK_IMAGE_TYPE_2D ||
       p->layout.depth_px != image->vk.array_layers ||
       p->layout.sparse_residency || !count ||
       first > image->vk.array_layers ||
       count > image->vk.array_layers - first) {
      hk_zclear_write(cmd, p->addr, p->addr + p->layout.size_B);
      return;
   }

   struct hk_zclear_range data, meta;
   hk_zclear_layer_ranges(image, plane, first, count, &data, &meta);
   hk_zclear_write(cmd, data.lo, data.hi);
   hk_zclear_write(cmd, meta.lo, meta.hi);
}

static void
hk_zclear_write_view(struct hk_cmd_buffer *cmd, VkImageView _view)
{
   VK_FROM_HANDLE(hk_image_view, view, _view);
   if (!view)
      return;

   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   for (unsigned p = 0; p < image->plane_count; ++p) {
      hk_zclear_write_layers(cmd, image, p, view->vk.base_array_layer,
                             view->vk.layer_count);
   }
}

/* Whether a layer of the plane can be tracked: a single-sample depth plane, or
 * the stencil plane next to one, without mip levels, bound to a memory object
 * and not sparse. */
static bool
hk_zclear_plane_ok(const struct hk_image *image, unsigned plane)
{
   if (plane >= image->plane_count || image->plane_count > 2)
      return false;

   const struct ail_layout *layout = &image->planes[plane].layout;
   return image->vk.image_type == VK_IMAGE_TYPE_2D &&
          image->vk.mip_levels == 1 &&
          image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          !(image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) &&
          image->planes[plane].addr && image->planes[plane].mem &&
          !image->planes[plane].va && layout->compressed &&
          layout->depth_px == image->vk.array_layers &&
          !layout->sparse_residency && layout->sample_count_sa == 1 &&
          (plane ? layout->format == PIPE_FORMAT_S8_UINT
                 : layout->format == PIPE_FORMAT_Z16_UNORM ||
                      layout->format == PIPE_FORMAT_Z32_FLOAT);
}

static void
hk_zclear_describe(const struct hk_image *image, unsigned plane, unsigned layer,
                   struct hk_zclear_layer *out)
{
   const struct ail_layout *layout = &image->planes[plane].layout;
   *out = (struct hk_zclear_layer){
      .width_px = layout->width_px,
      .height_px = layout->height_px,
      .format = layout->format,
      .mem = image->planes[plane].mem,
   };
   hk_zclear_layer_ranges(image, plane, layer, 1, &out->data, &out->meta);
}

/* Whether the layer's value can be relied on when its work is submitted:
 * every GPU write its bytes can get was one a recording noted
 * (hk_device_memory_writes_are_recorded()). */
static bool
hk_zclear_layer_intact(const struct hk_zclear_layer *layer, bool exposed)
{
   const uint64_t base = hk_device_memory_addr(layer->mem);
   if (layer->data.lo < base)
      return false;

   bool intact = hk_device_memory_writes_are_recorded(
      layer->mem, layer->data.lo - base, layer->data.hi - base, exposed);
   if (intact && layer->meta.lo < layer->meta.hi) {
      intact = layer->meta.lo >= base &&
               hk_device_memory_writes_are_recorded(
                  layer->mem, layer->meta.lo - base, layer->meta.hi - base,
                  exposed);
   }
   if (!intact)
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_SUBMIT_REACHED);
   return intact;
}

static bool
hk_zclear_same_layer(const struct hk_zclear_layer *a,
                     const struct hk_zclear_layer *b)
{
   return a->data.lo == b->data.lo && a->data.hi == b->data.hi &&
          a->meta.lo == b->meta.lo && a->meta.hi == b->meta.hi &&
          a->width_px == b->width_px && a->height_px == b->height_px &&
          a->format == b->format;
}

static const struct hk_zclear_layer *
hk_zclear_find(const struct hk_zclear_layer *layers, unsigned count,
               const struct hk_zclear_layer *want)
{
   for (unsigned i = 0; i < count; ++i) {
      if (hk_zclear_same_layer(&layers[i], want))
         return &layers[i];
   }
   return NULL;
}

/* Whether the command buffer wrote some of the layer, while its writes are
 * known (!wrote_unknown). */
static bool
hk_zclear_layer_written(const struct hk_zclear_state *z,
                        const struct hk_zclear_layer *layer)
{
   for (unsigned i = 0; i < z->range_count; ++i) {
      if (hk_zclear_overlaps(&layer->data, z->ranges[i].lo, z->ranges[i].hi) ||
          hk_zclear_overlaps(&layer->meta, z->ranges[i].lo, z->ranges[i].hi))
         return true;
   }
   return false;
}

static void
hk_zclear_add(struct hk_zclear_layer *layers, uint8_t *count,
              const struct hk_zclear_layer *layer)
{
   for (unsigned i = 0; i < *count; ++i) {
      if (hk_zclear_same_layer(&layers[i], layer)) {
         layers[i] = *layer;
         return;
      }
   }
   if (*count == HK_ZCLEAR_LAYERS) {
      memmove(&layers[0], &layers[1],
              (HK_ZCLEAR_LAYERS - 1) * sizeof(layers[0]));
      (*count)--;
   }
   layers[(*count)++] = *layer;
}

void
hk_zclear_set(struct hk_cmd_buffer *cmd, const struct hk_image *image,
              unsigned plane, unsigned first, unsigned count, uint32_t value)
{
   struct hk_zclear_state *z = &cmd->zclear;

   /* Only a clear recorded on its own (or flushed at vkEndCommandBuffer(),
    * where no later command in this buffer can overwrite it): one that runs
    * inside other work (a deferred clear flushed by work that follows it, a
    * clear a meta operation makes on the way, or a layout-transition metadata
    * init) may be followed by writes that were noted before it. */
   if (!z->enabled || z->internal_depth != 1 || cmd->sync.xfer_depth > 1 ||
       (cmd->state.deferred_clear_flushing &&
        !cmd->state.deferred_clear_flushing_at_end) ||
       cmd->in_meta || cmd->sync.brl_transition_active)
      return;
   /* Nor a clear recorded while a pass is open (the load-op clears of a
    * stream that ended empty in the middle of its pass, hk_optimize_empty_vdm()):
    * the draws that follow in the pass write the layer, and the pass was
    * noted when it began. A pass that ends empty has no such draws. */
   if (z->pass_depth)
      return;
   /* Nor one recorded under conditional rendering, whatever the kind of
    * clear: the state must not depend on which work the condition skips. */
   if (cmd->state.conditional.active)
      return;
   /* Nor while a write queued earlier is still to be emitted
    * (hk_dispatch_imm_writes()): it may land after the fill. */
   const struct hk_cs *open[] = {cmd->current_cs.cs, cmd->current_cs.pre_gfx,
                                 cmd->current_cs.post_gfx};
   for (unsigned i = 0; i < ARRAY_SIZE(open); ++i) {
      if (open[i] && open[i]->imm_writes.size)
         return;
   }
   if (!hk_zclear_plane_ok(image, plane) || !count ||
       count > HK_ZCLEAR_LAYERS || first > image->vk.array_layers ||
       count > image->vk.array_layers - first)
      return;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_zclear_layer layer;
      hk_zclear_describe(image, plane, first + i, &layer);
      layer.value = value;
      hk_zclear_add(z->layers, &z->layer_count, &layer);
   }
   hk_zclear_stat_inc(HK_ZCLEAR_STAT_SET);
}

/* Whether a pass loads and stores one whole layer through the attachment. The
 * image is the one of the attachment's view, and the plane one of its planes. */
static bool
hk_zclear_whole_layer(const VkRenderingInfo *info,
                      const VkRenderingAttachmentInfo *att, unsigned plane)
{
   if (att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
       att->storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
       att->resolveMode != VK_RESOLVE_MODE_NONE)
      return false;

   VK_FROM_HANDLE(hk_image_view, view, att->imageView);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);

   return hk_zclear_plane_ok(image, plane) && view->vk.layer_count == 1 &&
          view->vk.base_mip_level == 0 &&
          view->vk.base_array_layer < image->vk.array_layers &&
          view->vk.format == image->vk.format &&
          info->renderArea.offset.x == 0 && info->renderArea.offset.y == 0 &&
          info->renderArea.extent.width == image->vk.extent.width &&
          info->renderArea.extent.height == image->vk.extent.height;
}

/* A pass begins: decide whether its depth and stencil tiles may start from the
 * values their layers hold, then note what its attachments write. */
void
hk_zclear_begin_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled)
      return;
   z->pending = (struct hk_zclear_pass){0};
   if (z->pass_depth != UINT8_MAX)
      z->pass_depth++;

   const VkRenderingAttachmentInfo *depth = info->pDepthAttachment;
   const VkRenderingAttachmentInfo *stencil = info->pStencilAttachment;

   const bool has_stencil = stencil && stencil->imageView != VK_NULL_HANDLE;

   /* A whole pass of its own that loads and stores one whole depth layer, and
    * the stencil layer next to it if it has a stencil attachment. The colour
    * attachments do not matter: they load as recorded, and the depth and
    * stencil tiles start as those of a pass that clears them. */
   if (!cmd->in_meta && !cmd->sync.xfer_depth && !z->internal_depth &&
       !info->flags && !info->viewMask && info->layerCount == 1 && depth &&
       depth->imageView != VK_NULL_HANDLE &&
       hk_zclear_whole_layer(info, depth, 0)) {
      VK_FROM_HANDLE(hk_image_view, view, depth->imageView);
      const struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);
      bool whole = true;

      if (has_stencil) {
         VK_FROM_HANDLE(hk_image_view, s_view, stencil->imageView);
         whole = s_view->vk.image == view->vk.image &&
                 s_view->vk.base_array_layer == view->vk.base_array_layer &&
                 hk_zclear_whole_layer(info, stencil, 1);
      }

      if (whole) {
         struct hk_zclear_layer want, want_s;
         hk_zclear_describe(image, 0, view->vk.base_array_layer, &want);
         if (has_stencil)
            hk_zclear_describe(image, 1, view->vk.base_array_layer, &want_s);

         const struct hk_zclear_layer *held =
            hk_zclear_find(z->layers, z->layer_count, &want);
         const struct hk_zclear_layer *held_s =
            has_stencil ? hk_zclear_find(z->layers, z->layer_count, &want_s)
                        : NULL;

         if (held && (!has_stencil || held_s)) {
            z->pending.use = HK_ZCLEAR_USE_LOCAL;
            z->pending.layer = *held;
            if (has_stencil)
               z->pending.stencil = *held_s;
         } else if (!z->wrote_unknown && !hk_zclear_layer_written(z, &want) &&
                    (!has_stencil || !hk_zclear_layer_written(z, &want_s))) {
            z->pending.use = HK_ZCLEAR_USE_ENTRY;
            z->pending.layer = want;
            z->pending.layer.exposed = z->wrote_shader;
            if (has_stencil) {
               z->pending.stencil = want_s;
               z->pending.stencil.exposed = z->wrote_shader;
            }
         }
         z->pending.has_stencil = z->pending.use && has_stencil;

         hk_zclear_stat_inc(
            z->pending.use == HK_ZCLEAR_USE_LOCAL   ? HK_ZCLEAR_STAT_PASS_LOCAL
            : z->pending.use == HK_ZCLEAR_USE_ENTRY ? HK_ZCLEAR_STAT_PASS_ENTRY
                                                    : HK_ZCLEAR_STAT_PASS_NONE);
      }
   }

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      hk_zclear_write_view(cmd, info->pColorAttachments[i].imageView);
      if (info->pColorAttachments[i].resolveMode != VK_RESOLVE_MODE_NONE) {
         hk_zclear_write_view(cmd,
                              info->pColorAttachments[i].resolveImageView);
      }
   }
   if (depth) {
      hk_zclear_write_view(cmd, depth->imageView);
      if (depth->resolveMode != VK_RESOLVE_MODE_NONE)
         hk_zclear_write_view(cmd, depth->resolveImageView);
   }
   if (stencil) {
      hk_zclear_write_view(cmd, stencil->imageView);
      if (stencil->resolveMode != VK_RESOLVE_MODE_NONE)
         hk_zclear_write_view(cmd, stencil->resolveImageView);
   }
}

/* Programs a stream that starts its tiles from the values its layers hold
 * (hk_zclear_stream_starts()). Only the load bits and the background depth and
 * stencil change, to what a pass that clears both has. A stencil plane that the
 * stream loads or stores must start from its value too, or nothing changes. */
bool
hk_zclear_start_tiles(const struct hk_cs *cs,
                      struct agx_zls_control_packed *zls, uint32_t *bgobjdepth,
                      uint32_t *bgobjvals)
{
   agx_unpack(NULL, zls, ZLS_CONTROL, control);
   const bool stencil = control.s_load && hk_zclear_stencil_starts(cs);
   if (!control.z_load || (!stencil && (control.s_load || control.s_store)))
      return false;

   control.z_load = false;
   *bgobjdepth = cs->zclear.value;
   if (stencil) {
      control.s_load = false;
      *bgobjvals =
         (*bgobjvals & ~UINT32_C(0xff)) | (cs->zclear.stencil_value & 0xff);
   }
   agx_pack(zls, ZLS_CONTROL, cfg) {
      cfg = control;
   }
   return true;
}

/* Whether a layer that a pass loads holds one value when the pass runs, and
 * which. `live` are the layers filled where the pass's command buffer starts in
 * its submission. */
static bool
hk_zclear_layer_value(uint8_t use, const struct hk_zclear_layer *layer,
                      const struct hk_zclear_layer *live, unsigned live_count,
                      uint32_t *value)
{
   bool exposed = layer->exposed;
   if (use != HK_ZCLEAR_USE_LOCAL) {
      const struct hk_zclear_layer *held =
         hk_zclear_find(live, live_count, layer);
      if (!held)
         return false;
      exposed |= held->exposed;
      *value = held->value;
   } else {
      *value = layer->value;
   }
   return hk_zclear_layer_intact(layer, exposed);
}

/* Decides, for one submission, which passes start their depth and stencil tiles
 * from a value: the layers a command buffer leaves filled reach the passes of
 * the command buffers after it that nothing wrote in between. Every noted stream
 * gets a decision each time, so one from an earlier submission of the same
 * command buffer is never reused. */
void
hk_zclear_resolve_mode(struct hk_device *dev,
                       struct vk_command_buffer *const *cmds, unsigned count,
                       bool enabled)
{
   if (!agx_chip_zclear_depth_load(dev->dev.chip))
      return;

   /* A sparse binding can map the same memory at another address. */
   const bool allowed = enabled && p_atomic_read(&dev->sparse_used) == 0;
   struct hk_zclear_layer live[HK_ZCLEAR_LAYERS];
   uint8_t live_count = 0;

   /* For large submissions, detect duplicate command buffers in O(n) via
    * pointer sets instead of an O(n^2) scan; typical batches (<= 16) stay
    * allocation-free on the stack. */
   struct set *seen = NULL;
   struct set *dups = NULL;
   if (unlikely(allowed && count > 16)) {
      seen = _mesa_pointer_set_create(NULL);
      dups = _mesa_pointer_set_create(NULL);
      if (seen && dups) {
         for (unsigned c = 0; c < count; ++c) {
            if (_mesa_set_search(seen, cmds[c]))
               _mesa_set_add(dups, cmds[c]);
            else
               _mesa_set_add(seen, cmds[c]);
         }
      }
   }

   for (unsigned c = 0; c < count; ++c) {
      struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)cmds[c];
      struct hk_zclear_state *z = &cmd->zclear;

      /* Events can synchronize with the host inside a submission. */
      if (cmd->state.uses_events)
         live_count = 0;

      if (z->has_passes) {
         /* One decision per stream: a command buffer submitted twice at
          * once gets none. */
         bool once = allowed && z->enabled && !cmd->state.uses_events;
         if (once && count > 1) {
            if (unlikely(count > 16)) {
               once = (seen && dups) ? !_mesa_set_search(dups, cmds[c]) : false;
            } else {
               for (unsigned o = 0; o < count && once; ++o)
                  once = o == c || cmds[o] != cmds[c];
            }
         }

         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type != HK_CS_VDM || !cs->zclear.use)
               continue;

            cs->zclear.start_from_value = false;
            if (!once)
               continue;
            struct hk_zclear_pass *pass = &cs->zclear;
            pass->start_from_value =
               hk_zclear_layer_value(pass->use, &pass->layer, live, live_count,
                                     &pass->value) &&
               (!pass->has_stencil ||
                hk_zclear_layer_value(pass->use, &pass->stencil, live,
                                      live_count, &pass->stencil_value));
            hk_zclear_stat_inc(cs->zclear.start_from_value
                                  ? HK_ZCLEAR_STAT_SUBMIT_VALUE
                                  : HK_ZCLEAR_STAT_SUBMIT_LOAD);
         }
      }

      if (!z->enabled || z->wrote_unknown || cmd->state.uses_events) {
         live_count = 0;
      } else {
         unsigned kept = 0;
         for (unsigned i = 0; i < live_count; ++i) {
            if (hk_zclear_layer_written(z, &live[i]))
               continue;
            if (kept != i)
               live[kept] = live[i];
            /* Wherever in the command buffer its dispatches are. */
            live[kept].exposed |= z->wrote_shader;
            kept++;
         }
         live_count = kept;
      }

      if (z->enabled && !cmd->state.uses_events) {
         for (unsigned i = 0; i < z->layer_count; ++i)
            hk_zclear_add(live, &live_count, &z->layers[i]);
      }
   }

   if (seen)
      _mesa_set_destroy(seen, NULL);
   if (dups)
      _mesa_set_destroy(dups, NULL);

   call_once(&hk_zclear_env_once, hk_zclear_env_init);
   if (unlikely(hk_zclear_stats_path)) {
      static uint32_t calls;
      if ((p_atomic_inc_return(&calls) % hk_zclear_stats_every) == 0) {
         FILE *f = fopen(hk_zclear_stats_path, "a");
         if (f) {
            static const char *const names[HK_ZCLEAR_STAT_COUNT] = {
               "set", "pass_local", "pass_entry", "pass_none", "submit_value",
               "submit_load", "all_compute", "all_pre_gfx", "all_post_gfx",
               "all_shader", "all_secondary", "all_ranges", "shader",
               "submit_reached",
            };
            for (unsigned i = 0; i < HK_ZCLEAR_STAT_COUNT; ++i) {
               fprintf(f, "%s=%u%c", names[i],
                       p_atomic_read(&hk_zclear_stats[i]),
                       i + 1 == HK_ZCLEAR_STAT_COUNT ? '\n' : ' ');
            }
            fclose(f);
         }
      }
   }
}

void
hk_zclear_resolve(struct hk_device *dev, struct vk_command_buffer *const *cmds,
                  unsigned count)
{
   hk_zclear_init_stats_once();
   hk_zclear_resolve_mode(dev, cmds, count, true);
}
