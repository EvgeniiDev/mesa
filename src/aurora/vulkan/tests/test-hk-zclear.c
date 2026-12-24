/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "agx_pack.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>

struct test_fixture {
   struct hk_device dev;
   struct agx_va mem_va;
   struct agx_bo mem_bo;
   struct hk_device_memory mem;
   struct hk_image img;
   struct hk_image_view views[4];
};

static void
init_fixture(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.dev.chip = AGX_CHIP_G17C;

   f->mem_va.addr = UINT64_C(0x100000000);
   f->mem_bo.va = &f->mem_va;
   f->mem_bo.size = UINT64_C(0x10000000); /* 256 MiB */
   f->mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   f->mem.bo = &f->mem_bo;
   simple_mtx_init(&f->mem.shader_reach.lock, mtx_plain);

   /* Compressed 4096x4096x4 Z16_UNORM shadow cascade array at BO offset 0:
    * 4 layers x 32 MiB texels = 128 MiB; metadata at +128 MiB, 4 x 512 KiB. */
   f->img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   f->img.vk.image_type = VK_IMAGE_TYPE_2D;
   f->img.vk.format = VK_FORMAT_D16_UNORM;
   f->img.vk.extent = (VkExtent3D){4096, 4096, 1};
   f->img.vk.mip_levels = 1;
   f->img.vk.array_layers = 4;
   f->img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   f->img.plane_count = 1;
   f->img.planes[0].mem = &f->mem;
   f->img.planes[0].addr = f->mem_va.addr;
   f->img.planes[0].bo_offset_B = 0;
   f->img.planes[0].layout = (struct ail_layout){
      .width_px = 4096,
      .height_px = 4096,
      .depth_px = 4,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z16_UNORM,
      .compressed = true,
      .layer_stride_B = UINT64_C(0x2000000),
      .metadata_offset_B = UINT64_C(0x8000000),
      .compression_layer_stride_B = UINT64_C(0x80000),
      .size_B = UINT64_C(0x8200000),
   };

   for (unsigned i = 0; i < 4; ++i) {
      f->views[i].vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      f->views[i].vk.image = &f->img.vk;
      f->views[i].vk.format = VK_FORMAT_D16_UNORM;
      f->views[i].vk.base_mip_level = 0;
      f->views[i].vk.level_count = 1;
      f->views[i].vk.base_array_layer = i;
      f->views[i].vk.layer_count = 1;
   }
}

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_device *dev, bool enabled)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   cmd->zclear.enabled = enabled;
}

static void
attach_vdm_pass(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                const struct test_fixture *f, unsigned layer)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->cr.depth.buffer =
      f->img.planes[0].addr + (uint64_t)layer * f->img.planes[0].layout.layer_stride_B;
   cs->cr.depth.meta =
      f->img.planes[0].addr + f->img.planes[0].layout.metadata_offset_B +
      (uint64_t)layer * f->img.planes[0].layout.compression_layer_stride_B;
   if (cmd->zclear.pending.use) {
      cs->zclear = cmd->zclear.pending;
      cmd->zclear.has_passes = true;
   }
   cmd->zclear.pending.use = HK_ZCLEAR_USE_NONE;
   list_addtail(&cs->node, &cmd->control_streams);
}

static VkRenderingInfo
make_depth_rendering_info(VkRenderingAttachmentInfo *depth_att,
                          struct hk_image_view *view, uint32_t w, uint32_t h)
{
   *depth_att = (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .resolveMode = VK_RESOLVE_MODE_NONE,
   };
   return (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .pDepthAttachment = depth_att,
   };
}

static void
record_fast_clear(struct hk_cmd_buffer *cmd, const struct hk_image *img,
                  unsigned first, unsigned count, uint32_t word)
{
   hk_zclear_internal_begin(cmd);
   hk_zclear_write_layers(cmd, img, 0, first, count);
   hk_zclear_set(cmd, img, 0, first, count, word);
   hk_zclear_internal_end(cmd);
}

static void
test_cross_cb_cascades_and_shader_reach(void)
{
   struct test_fixture f;
   init_fixture(&f);

   /* Non-overlapping buffer on the same 256 MiB heap (like placed buffers at
    * +0x8200000 after the shadow array). */
   hk_device_memory_note_binding(&f.mem, UINT64_C(0x8200000),
                                 UINT64_C(0xa000000), false);

   struct hk_cmd_buffer cbs[5];
   struct hk_cs passes[4];
   struct vk_command_buffer *submit[5];
   for (unsigned i = 0; i < 5; ++i) {
      init_cmd(&cbs[i], &f.dev, true);
      submit[i] = &cbs[i].vk;
   }

   /* CB0 clears all 4 cascade layers to 1.0 (0xffff). */
   record_fast_clear(&cbs[0], &f.img, 0, 4, 0xffff);
   assert(cbs[0].zclear.layer_count == 4);

   /* CB1..CB4 each run an application compute shader (exposing the layers)
    * before rendering layer 0..3, with internal pre/post helper work. */
   for (unsigned i = 0; i < 4; ++i) {
      hk_zclear_write_shader(&cbs[i + 1]);
      VkRenderingAttachmentInfo z_att;
      VkRenderingInfo info =
         make_depth_rendering_info(&z_att, &f.views[i], 4096, 4096);
      hk_zclear_begin_rendering(&cbs[i + 1], &info);
      assert(cbs[i + 1].zclear.pending.use == HK_ZCLEAR_USE_ENTRY);
      assert(cbs[i + 1].zclear.pending.layer.exposed);
      attach_vdm_pass(&cbs[i + 1], &passes[i], &f, i);
      cbs[i + 1].zclear.pass_depth--;
   }

   hk_zclear_resolve_mode(&f.dev, submit, 5, true);
   for (unsigned i = 0; i < 4; ++i) {
      assert(passes[i].zclear.start_from_value);
      assert(passes[i].zclear.value == 0xffff);
      assert(hk_zclear_stream_starts(&passes[i]));
   }

   /* Now bind a buffer overlapping layer 2's metadata: layer 2 must fall back
    * to load while keeping layers 0, 1, 3 enabled. */
   const uint64_t l2_meta_off =
      f.img.planes[0].layout.metadata_offset_B +
      2 * f.img.planes[0].layout.compression_layer_stride_B;
   hk_device_memory_note_binding(&f.mem, l2_meta_off, l2_meta_off + 4096,
                                 false);

   hk_zclear_resolve_mode(&f.dev, submit, 5, true);
   assert(passes[0].zclear.start_from_value);
   assert(passes[1].zclear.start_from_value);
   assert(!passes[2].zclear.start_from_value);
   assert(passes[3].zclear.start_from_value);

   /* Disabling must clear any previous submission's start_from_value. */
   hk_zclear_resolve_mode(&f.dev, submit, 5, false);
   for (unsigned i = 0; i < 4; ++i)
      assert(!passes[i].zclear.start_from_value);
}

static void
test_other_address_and_shared_memory_rejected(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb;
   struct hk_cs pass;
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);

   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb, &info);
   assert(cb.zclear.pending.use == HK_ZCLEAR_USE_LOCAL);
   assert(!cb.zclear.pending.layer.exposed);
   attach_vdm_pass(&cb, &pass, &f, 0);
   cb.zclear.pass_depth--;

   struct vk_command_buffer *submit[1] = {&cb.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(pass.zclear.start_from_value);

   /* Any binding with a separate GPU VA (even non-storage, even unexposed)
    * must reject. */
   hk_device_memory_note_binding(&f.mem, 0, 0, true);
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(!pass.zclear.start_from_value);

   /* Shared / exported / imported BOs must also reject. */
   init_fixture(&f);
   f.mem_bo.flags = AGX_BO_SHARED;
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(!pass.zclear.start_from_value);
}

static void
test_second_pass_and_transfer_invalidation(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs p0, p1;
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);

   record_fast_clear(&cb0, &f.img, 0, 2, 0x1234);

   /* Transfer targeting layer 1's VA range drops layer 1, keeps layer 0. */
   const uint64_t l1_lo =
      f.img.planes[0].addr + f.img.planes[0].layout.layer_stride_B;
   hk_sync_xfer_begin_dst_bloom(&cb0, l1_lo, l1_lo + 4096, false, 0);
   hk_sync_xfer_end(&cb0);
   assert(cb0.zclear.layer_count == 1);

   /* First pass on layer 0 takes USE_ENTRY; second pass on layer 0 in the same
    * CB sees the first pass's attachment write and gets USE_NONE. */
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info0 =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info0);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_ENTRY);
   attach_vdm_pass(&cb1, &p0, &f, 0);
   cb1.zclear.pass_depth--;

   hk_zclear_begin_rendering(&cb1, &info0);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_NONE);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;

   struct vk_command_buffer *submit[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(p0.zclear.start_from_value);
   assert(p0.zclear.value == 0x1234);
   assert(!p1.zclear.start_from_value);
}

static void
test_pre_gfx_and_stream_starts_guards(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb;
   struct hk_cs pass;
   init_cmd(&cb, &f.dev, true);

   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb, &info);
   attach_vdm_pass(&cb, &pass, &f, 0);
   cb.current_cs.gfx = &pass;

   /* Unknown pre_gfx write while pass is open must cancel pass->zclear.use. */
   hk_zclear_write_all(&cb, HK_ZCLEAR_STAT_ALL_PRE_GFX);
   assert(pass.zclear.use == HK_ZCLEAR_USE_NONE);
   cb.current_cs.gfx = NULL;
   cb.zclear.pass_depth--;

   struct vk_command_buffer *submit[1] = {&cb.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(!pass.zclear.start_from_value);

   /* Verify hk_zclear_stream_starts() guards. */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   hk_zclear_begin_rendering(&cb, &info);
   attach_vdm_pass(&cb, &pass, &f, 0);
   cb.zclear.pass_depth--;
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(hk_zclear_stream_starts(&pass));

   pass.m5_continued_pass = true;
   assert(!hk_zclear_stream_starts(&pass));
   pass.m5_continued_pass = false;

   pass.m5_shader_writes_memory = true;
   assert(!hk_zclear_stream_starts(&pass));
   pass.m5_shader_writes_memory = false;

   pass.g17p_pass_begins = false;
   assert(!hk_zclear_stream_starts(&pass));
   pass.g17p_pass_begins = true;

   pass.cr.depth.meta ^= 0x1000;
   assert(!hk_zclear_stream_starts(&pass));
}

static void
test_set_guards_events_duplicates_and_sparse(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs pass;
   init_cmd(&cb0, &f.dev, true);

   /* hk_zclear_set must ignore clears during open pass, conditional render,
    * deferred clear flush, meta, and brl transition. */
   cb0.zclear.pass_depth = 1;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.zclear.pass_depth = 0;

   cb0.state.conditional.active = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.state.conditional.active = false;

   cb0.state.deferred_clear_flushing = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.state.deferred_clear_flushing = false;

   cb0.in_meta = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.in_meta = false;

   cb0.sync.brl_transition_active = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.sync.brl_transition_active = false;

   /* Re-clearing the same layer updates in-place without duplicating. */
   record_fast_clear(&cb0, &f.img, 0, 1, 0x1111);
   record_fast_clear(&cb0, &f.img, 0, 1, 0x2222);
   assert(cb0.zclear.layer_count == 1);
   assert(cb0.zclear.layers[0].value == 0x2222);

   init_cmd(&cb1, &f.dev, true);
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &pass, &f, 0);
   cb1.zclear.pass_depth--;

   /* Duplicate CB in one submission must disable start_from_value. */
   struct vk_command_buffer *dup[3] = {&cb0.vk, &cb1.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, dup, 3, true);
   assert(!pass.zclear.start_from_value);

   /* Normal 2-CB submission works. */
   struct vk_command_buffer *ok[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(pass.zclear.start_from_value);
   assert(pass.zclear.value == 0x2222);

   /* Events on CB1 disable start_from_value. */
   cb1.state.uses_events = true;
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(!pass.zclear.start_from_value);
   cb1.state.uses_events = false;

   /* Active sparse bindings disable start_from_value. */
   p_atomic_set(&f.dev.sparse_used, 1);
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(!pass.zclear.start_from_value);
   p_atomic_set(&f.dev.sparse_used, 0);

   /* Large batch (> 16 CBs) duplicate detection via pointer set. */
   struct hk_cmd_buffer extra[18];
   struct vk_command_buffer *large[20];
   large[0] = &cb0.vk;
   large[1] = &cb1.vk;
   for (unsigned i = 0; i < 18; ++i) {
      init_cmd(&extra[i], &f.dev, true);
      large[2 + i] = &extra[i].vk;
   }
   hk_zclear_resolve_mode(&f.dev, large, 20, true);
   assert(pass.zclear.start_from_value);

   large[19] = &cb1.vk;
   hk_zclear_resolve_mode(&f.dev, large, 20, true);
   assert(!pass.zclear.start_from_value);

   /* Enabled on all AGX3 path chips (native AGX3, M5, and G18G); AGX2 stays disabled. */
   f.dev.dev.chip = AGX_CHIP_G15G;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G15S;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G16G;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17P;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G13G;
   assert(!hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17G;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17S;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17C;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17D;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G18G;
   assert(hk_zclear_device_enabled(&f.dev));

   /* Mid-recording deferred-clear flushes stay excluded from hk_zclear_set(),
    * while flushes at vkEndCommandBuffer() (deferred_clear_flushing_at_end)
    * record the layer for cross-CB passes in the same submission. */
   struct hk_cmd_buffer cb_defer;
   init_cmd(&cb_defer, &f.dev, true);
   cb_defer.state.deferred_clear_flushing = true;
   record_fast_clear(&cb_defer, &f.img, 0, 1, 0x3f800000u);
   assert(cb_defer.zclear.layer_count == 0);
   cb_defer.state.deferred_clear_flushing_at_end = true;
   record_fast_clear(&cb_defer, &f.img, 0, 1, 0x3f800000u);
   assert(cb_defer.zclear.layer_count == 1);
   assert(cb_defer.zclear.layers[0].value == 0x3f800000u);
}

static void
test_non_qualifying_render_passes_rejected(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb;
   VkRenderingAttachmentInfo z_att;

   /* Partial renderArea */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo partial =
      make_depth_rendering_info(&z_att, &f.views[0], 2048, 4096);
   hk_zclear_begin_rendering(&cb, &partial);
   assert(cb.zclear.pending.use == HK_ZCLEAR_USE_NONE);

   /* Non-zero flags (resuming/suspending) */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo flags =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   flags.flags = VK_RENDERING_RESUMING_BIT;
   hk_zclear_begin_rendering(&cb, &flags);
   assert(cb.zclear.pending.use == HK_ZCLEAR_USE_NONE);

   /* Stencil attachment present */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo with_stencil =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   with_stencil.pStencilAttachment = &z_att;
   hk_zclear_begin_rendering(&cb, &with_stencil);
   assert(cb.zclear.pending.use == HK_ZCLEAR_USE_NONE);

   /* StoreOp != STORE */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo no_store =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   z_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   hk_zclear_begin_rendering(&cb, &no_store);
   assert(cb.zclear.pending.use == HK_ZCLEAR_USE_NONE);
}

/* Turn the fixture's image into a combined 3024x1964 D32_SFLOAT_S8_UINT one:
 * the depth plane at offset 0 and the stencil plane at 32 MiB. */
static void
make_depth_stencil(struct test_fixture *f)
{
   f->img.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   f->img.vk.extent = (VkExtent3D){3024, 1964, 1};
   f->img.vk.array_layers = 1;
   f->img.plane_count = 2;
   f->img.planes[0].layout = (struct ail_layout){
      .width_px = 3024,
      .height_px = 1964,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .compressed = true,
      .layer_stride_B = UINT64_C(0x1800000),
      .metadata_offset_B = UINT64_C(0x1800000),
      .compression_layer_stride_B = UINT64_C(0x40000),
      .size_B = UINT64_C(0x1840000),
   };
   f->img.planes[1] = f->img.planes[0];
   f->img.planes[1].bo_offset_B = UINT64_C(0x2000000);
   f->img.planes[1].addr = f->mem_va.addr + f->img.planes[1].bo_offset_B;
   f->img.planes[1].layout.format = PIPE_FORMAT_S8_UINT;
   f->img.planes[1].layout.layer_stride_B = UINT64_C(0x600000);
   f->img.planes[1].layout.metadata_offset_B = UINT64_C(0x600000);
   f->img.planes[1].layout.size_B = UINT64_C(0x640000);
   f->views[0].vk.format = f->img.vk.format;
}

static void
record_plane_clear(struct hk_cmd_buffer *cmd, const struct hk_image *img,
                   unsigned plane, uint32_t word)
{
   hk_zclear_internal_begin(cmd);
   hk_zclear_write_layers(cmd, img, plane, 0, 1);
   hk_zclear_set(cmd, img, plane, 0, 1, word);
   hk_zclear_internal_end(cmd);
}

static void
attach_depth_stencil_pass(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          const struct test_fixture *f)
{
   attach_vdm_pass(cmd, cs, f, 0);
   cs->cr.stencil.buffer = f->img.planes[1].addr;
   cs->cr.stencil.meta =
      f->img.planes[1].addr + f->img.planes[1].layout.metadata_offset_B;
   cmd->zclear.pass_depth--;
}

/* What hk_zclear_start_tiles() does to a stream that loads and stores depth
 * and, as asked, stencil. */
struct started {
   bool changed, z_load, z_store, s_load, s_store;
   uint32_t depth, vals;
};

static struct started
start_tiles(const struct hk_cs *cs, bool s_load, bool s_store)
{
   struct agx_zls_control_packed word;
   agx_pack(&word, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = true;
      cfg.s_load = s_load;
      cfg.s_store = s_store;
   }
   struct started r = {.depth = 0x3f800000, .vals = 0x300};
   r.changed = hk_zclear_start_tiles(cs, &word, &r.depth, &r.vals);
   agx_unpack(NULL, &word, ZLS_CONTROL, out);
   r.z_load = out.z_load;
   r.z_store = out.z_store;
   r.s_load = out.s_load;
   r.s_store = out.s_store;
   return r;
}

/* A command buffer that ends with the clear of a depth/stencil image, and the
 * next one that loads both planes. */
static void
test_depth_stencil_planes(void)
{
   struct test_fixture f;
   init_fixture(&f);
   make_depth_stencil(&f);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs pass;
   struct vk_command_buffer *submit[2] = {&cb0.vk, &cb1.vk};
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 3024, 1964);
   info.pStencilAttachment = &z_att;

   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   record_plane_clear(&cb0, &f.img, 0, 0);
   record_plane_clear(&cb0, &f.img, 1, 0x5a);
   assert(cb0.zclear.layer_count == 2);

   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_ENTRY);
   assert(cb1.zclear.pending.has_stencil);
   attach_depth_stencil_pass(&cb1, &pass, &f);
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(pass.zclear.start_from_value);
   assert(pass.zclear.value == 0);
   assert(pass.zclear.stencil_value == 0x5a);
   assert(hk_zclear_stream_starts(&pass) && hk_zclear_stencil_starts(&pass));

   /* Both planes start from their values and are stored as recorded. */
   struct started r = start_tiles(&pass, true, true);
   assert(r.changed && !r.z_load && r.z_store && !r.s_load && r.s_store);
   assert(r.depth == 0 && r.vals == 0x35a);

   /* A stencil plane that the pass turned out not to use has no buffer. */
   const uint64_t s_buffer = pass.cr.stencil.buffer;
   pass.cr.stencil.buffer = 0;
   r = start_tiles(&pass, false, false);
   assert(r.changed && !r.z_load && r.z_store && !r.s_load && !r.s_store);
   assert(r.depth == 0 && r.vals == 0x300);

   /* One that cannot start from its value keeps both loads. */
   r = start_tiles(&pass, true, true);
   assert(!r.changed && r.z_load && r.s_load);
   assert(r.depth == 0x3f800000 && r.vals == 0x300);
   pass.cr.stencil.buffer = s_buffer;

   /* Nor does one whose load was dropped because it held nothing. */
   r = start_tiles(&pass, false, true);
   assert(!r.changed && r.z_load && !r.s_load);

   /* A buffer bound over the stencil plane, and a shader that may write it. */
   cb1.zclear.wrote_shader = true;
   pass.zclear.stencil.exposed = true;
   hk_device_memory_note_binding(&f.mem, f.img.planes[1].bo_offset_B,
                                 f.img.planes[1].bo_offset_B + 4096, false);
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(!pass.zclear.start_from_value);

   /* Only one of the planes is cleared. */
   for (unsigned plane = 0; plane < 2; ++plane) {
      init_fixture(&f);
      make_depth_stencil(&f);
      init_cmd(&cb0, &f.dev, true);
      init_cmd(&cb1, &f.dev, true);
      record_plane_clear(&cb0, &f.img, plane, 0);
      hk_zclear_begin_rendering(&cb1, &info);
      attach_depth_stencil_pass(&cb1, &pass, &f);
      hk_zclear_resolve_mode(&f.dev, submit, 2, true);
      assert(!pass.zclear.start_from_value);
   }

   /* Something writes the stencil plane after the clear. */
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   record_plane_clear(&cb0, &f.img, 0, 0);
   record_plane_clear(&cb0, &f.img, 1, 0);
   hk_sync_xfer_begin_dst_bloom(&cb0, f.img.planes[1].addr,
                                f.img.planes[1].addr + 4096, false, 0);
   hk_sync_xfer_end(&cb0);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_depth_stencil_pass(&cb1, &pass, &f);
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(!pass.zclear.start_from_value);

   /* Cleared in the command buffer of the pass; one plane is not enough. */
   init_cmd(&cb1, &f.dev, true);
   record_plane_clear(&cb1, &f.img, 0, 0);
   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_NONE);
   assert(!cb1.zclear.pending.has_stencil);
   init_cmd(&cb1, &f.dev, true);
   record_plane_clear(&cb1, &f.img, 0, 0);
   record_plane_clear(&cb1, &f.img, 1, 7);
   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_LOCAL);
   attach_depth_stencil_pass(&cb1, &pass, &f);
   hk_zclear_resolve_mode(&f.dev, &submit[1], 1, true);
   assert(pass.zclear.start_from_value && pass.zclear.stencil_value == 7);

   /* A stencil attachment that clears, or does not store, is not tracked. */
   VkRenderingAttachmentInfo s_att = z_att;
   info.pStencilAttachment = &s_att;
   s_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_NONE);

   /* Without a stencil attachment the depth plane alone decides. */
   info.pStencilAttachment = NULL;
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   record_plane_clear(&cb0, &f.img, 0, 0x3f800000);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &pass, &f, 0);
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(pass.zclear.start_from_value && !pass.zclear.has_stencil);
   r = start_tiles(&pass, false, false);
   assert(r.changed && !r.z_load && r.depth == 0x3f800000 && r.vals == 0x300);
}

/* The attachments of a pass can name different layers of a depth/stencil image.
 * Only one layer for both planes is tracked. */
static void
test_depth_stencil_layers(void)
{
   struct test_fixture f;
   init_fixture(&f);
   make_depth_stencil(&f);
   f.img.vk.array_layers = 2;
   f.img.planes[1].bo_offset_B = UINT64_C(0x4000000);
   f.img.planes[1].addr = f.mem_va.addr + f.img.planes[1].bo_offset_B;
   for (unsigned plane = 0; plane < 2; ++plane) {
      struct ail_layout *layout = &f.img.planes[plane].layout;
      layout->depth_px = 2;
      layout->metadata_offset_B = 2 * layout->layer_stride_B;
      layout->size_B =
         layout->metadata_offset_B + 2 * layout->compression_layer_stride_B;
   }
   f.views[1].vk.format = f.img.vk.format;

   VkRenderingAttachmentInfo z_att, s_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 3024, 1964);
   s_att = z_att;
   info.pStencilAttachment = &s_att;

   /* Both layers of both planes hold a value. */
   for (unsigned s_layer = 0; s_layer < 2; ++s_layer) {
      struct hk_cmd_buffer cb;
      init_cmd(&cb, &f.dev, true);
      hk_zclear_internal_begin(&cb);
      for (unsigned plane = 0; plane < 2; ++plane) {
         hk_zclear_write_layers(&cb, &f.img, plane, 0, 2);
         hk_zclear_set(&cb, &f.img, plane, 0, 2, 0);
      }
      hk_zclear_internal_end(&cb);
      assert(cb.zclear.layer_count == 4);

      s_att.imageView = hk_image_view_to_handle(&f.views[s_layer]);
      hk_zclear_begin_rendering(&cb, &info);
      assert(cb.zclear.pending.use ==
             (s_layer ? HK_ZCLEAR_USE_NONE : HK_ZCLEAR_USE_LOCAL));
   }
}

/* Colour attachments are loaded as recorded and do not keep the depth tiles
 * from starting from their value. */
static void
test_color_attachments(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_image color = {0};
   struct hk_image_view color_view = {0};
   color.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   color.vk.image_type = VK_IMAGE_TYPE_2D;
   color.vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   color.vk.extent = (VkExtent3D){4096, 4096, 1};
   color.vk.mip_levels = 1;
   color.vk.array_layers = 1;
   color.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   color.plane_count = 1;
   color.planes[0].mem = &f.mem;
   color.planes[0].bo_offset_B = UINT64_C(0x9000000);
   color.planes[0].addr = f.mem_va.addr + color.planes[0].bo_offset_B;
   color.planes[0].layout = (struct ail_layout){
      .width_px = 4096,
      .height_px = 4096,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_R11G11B10_FLOAT,
      .size_B = UINT64_C(0x4000000),
   };
   color_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   color_view.vk.image = &color.vk;
   color_view.vk.format = color.vk.format;
   color_view.vk.level_count = 1;
   color_view.vk.layer_count = 1;

   VkRenderingAttachmentInfo z_att,
      c_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&color_view),
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .resolveMode = VK_RESOLVE_MODE_NONE,
      };
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   info.colorAttachmentCount = 1;
   info.pColorAttachments = &c_att;

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs first, second;
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   record_fast_clear(&cb0, &f.img, 0, 1, 0);

   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_ENTRY);
   attach_vdm_pass(&cb1, &first, &f, 0);
   cb1.zclear.pass_depth--;
   /* The first pass wrote the layer. */
   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_NONE);
   attach_vdm_pass(&cb1, &second, &f, 0);
   cb1.zclear.pass_depth--;

   struct vk_command_buffer *submit[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(first.zclear.start_from_value && first.zclear.value == 0);
   assert(!second.zclear.start_from_value);

   /* A colour attachment that aliases the layer writes it. */
   color.planes[0].addr = f.img.planes[0].addr;
   init_cmd(&cb1, &f.dev, true);
   VkRenderingInfo color_only = info;
   color_only.pDepthAttachment = NULL;
   hk_zclear_begin_rendering(&cb1, &color_only);
   cb1.zclear.pass_depth--;
   hk_zclear_begin_rendering(&cb1, &info);
   assert(cb1.zclear.pending.use == HK_ZCLEAR_USE_NONE);
}

int
main(void)
{
   test_cross_cb_cascades_and_shader_reach();
   test_other_address_and_shared_memory_rejected();
   test_second_pass_and_transfer_invalidation();
   test_pre_gfx_and_stream_starts_guards();
   test_set_guards_events_duplicates_and_sparse();
   test_non_qualifying_render_passes_rejected();
   test_depth_stencil_planes();
   test_depth_stencil_layers();
   test_color_attachments();
   printf("test-hk-zclear: PASS\n");
   return 0;
}
