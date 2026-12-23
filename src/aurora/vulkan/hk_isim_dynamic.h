/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The recipe's wire format. See tests/metal/native/dynamic.py.
 * Decode fields explicitly to keep the ABI independent of structure padding,
 * alignment and the driver's pipe_format numbering.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "hk_isim.h"
#include "hk_isim_tile_size.h"
#include "util/bitscan.h"
#include "util/format/u_formats.h"
#include "util/simple_mtx.h"

struct isim_reader {
   const uint8_t *data;
   size_t left;
};

/* Load bytes past a literal (isim_load.data): one copy per content, kept for
 * the process like the dynamic rows that point at it, so equal responses
 * still decode to equal rows (isim_register_extra() compares rows whole). */
#define ISIM_LOAD_DATA_COPIES 4096
#define ISIM_LOAD_DATA_BYTES (32u << 20)

static const uint8_t *
isim_intern_load_data(const uint8_t *p, size_t n)
{
   static struct {
      const uint8_t *data;
      size_t size;
   } copies[ISIM_LOAD_DATA_COPIES];
   static unsigned count;
   static size_t bytes;
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   const uint8_t *out = NULL;
   simple_mtx_lock(&lock);
   for (unsigned i = 0; i < count && !out; i++) {
      if (copies[i].size == n && !memcmp(copies[i].data, p, n))
         out = copies[i].data;
   }
   if (!out && count < ARRAY_SIZE(copies) && n <= ISIM_LOAD_DATA_BYTES - bytes) {
      uint8_t *copy = malloc(n);
      if (copy) {
         memcpy(copy, p, n);
         copies[count].data = copy;
         copies[count].size = n;
         count++;
         bytes += n;
         out = copy;
      }
   }
   simple_mtx_unlock(&lock);
   return out;
}

/* A literal or constant data load's n bytes: in the literal up to its size,
 * else interned. */
static bool
isim_load_data(struct isim_load *op, const uint8_t *p, size_t n)
{
   if (n <= sizeof(op->literal)) {
      memcpy(op->literal, p, n);
      return true;
   }
   op->data = isim_intern_load_data(p, n);
   return op->data != NULL;
}

static const uint8_t *
isim_take(struct isim_reader *reader, size_t n)
{
   if (n > reader->left)
      return NULL;
   const uint8_t *p = reader->data;
   reader->data += n;
   reader->left -= n;
   return p;
}

static uint16_t
isim_u16(const uint8_t *p)
{
   return p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t
isim_u32(const uint8_t *p)
{
   return isim_u16(p) | ((uint32_t)isim_u16(p + 2) << 16);
}

static uint64_t
isim_u64(const uint8_t *p)
{
   return isim_u32(p) | ((uint64_t)isim_u32(p + 4) << 32);
}

/* A DMA range is dword aligned and may not overwrite another input. */
static bool
isim_reserve_uniforms(bool used[512], unsigned limit, unsigned start, unsigned count)
{
   if (!count || ((start | count) & 1) || start + count > limit)
      return false;
   for (unsigned i = start; i < start + count; i++) {
      if (used[i])
         return false;
      used[i] = true;
   }
   return true;
}

static bool
isim_decode_stage(struct isim_reader *reader, struct isim_stage *s,
                  unsigned buffers, unsigned first, bool vertex)
{
   /* <32s5I5HQII5B followed by pointer slots, sampler constants and loads. */
   const uint8_t *p = isim_take(reader, 83);
   if (!p)
      return false;

   static const char hex[] = "0123456789abcdef";
   for (unsigned i = 0; i < 32; i++) {
      s->digest[2 * i] = hex[p[i] >> 4];
      s->digest[2 * i + 1] = hex[p[i] & 15];
   }
   s->size = isim_u32(p + 32);
   s->entry = isim_u32(p + 36);
   s->pre_size = isim_u32(p + 40);
   s->scratch = isim_u32(p + 44);
   s->pre_scratch = isim_u32(p + 48);
   s->gprs = isim_u16(p + 52);
   s->staging = isim_u16(p + 54);
   s->pre_gprs = isim_u16(p + 56);
   s->pre_staging = isim_u16(p + 58);
   s->uniforms = isim_u16(p + 60);
   s->live = isim_u64(p + 62);
   s->textures = isim_u32(p + 70);
   s->samplers = isim_u32(p + 74);
   s->first = p[78];
   s->constant_count = p[79];
   s->ptr_base = p[80];
   s->ptr_count = p[81];
   s->load_count = p[82];

   const unsigned nt = __builtin_popcount(s->textures);
   const unsigned ns = __builtin_popcount(s->samplers);
   if (s->entry >= s->size || s->pre_size > s->entry ||
       ((s->size | s->entry | s->pre_size | s->uniforms) & 1) ||
       (!!s->entry != !!s->pre_size) || (s->live && !s->pre_size) ||
       !s->gprs || s->gprs > 256 || s->pre_gprs > 256 ||
       (s->pre_size && !s->pre_gprs) || s->scratch > 4096 ||
       s->pre_scratch > 4096 || s->uniforms > 512 ||
       (s->samplers >> ISIM_STAGE_SAMPLERS) || first != s->first ||
       first + nt + ns > ISIM_RESOURCE_WORDS ||
       s->constant_count > ISIM_STAGE_CONSTANT_SAMPLERS || s->ptr_count > ISIM_MAX_POINTERS ||
       s->load_count > ISIM_MAX_LOADS || (!s->ptr_count && s->ptr_base))
      return false;

   bool used[512] = {0};
   if (s->ptr_count) {
      p = isim_take(reader, s->ptr_count);
      if (!p || !isim_reserve_uniforms(used, s->uniforms, s->ptr_base, 4 * s->ptr_count))
         return false;
      for (unsigned i = 0; i < s->ptr_count; i++) {
         unsigned b = p[i];
         /* A pushed buffer code is checked against record BUFFERS in
          * isim_validate_recipe. */
         if (b >= buffers && b != 255 && !(vertex && b == 45) && !(b == 49 && nt) &&
             !(!vertex && b == ISIM_POINTER_IMAGES && nt) &&
             !(!vertex && b == ISIM_POINTER_INFO_HEAP && nt) &&
             !(b == 53 && (ns || s->constant_count)) &&
             !(!vertex && b == ISIM_LOAD_DEPTH_RANGE) && b != ISIM_POINTER_TEXTURE_HEAP &&
             b != ISIM_POINTER_SAMPLER_HEAP && b != ISIM_POINTER_CALL_RECORD &&
             !(b >= ISIM_POINTER_PUSHED_BUFFER &&
               b - ISIM_POINTER_PUSHED_BUFFER < ISIM_MAX_PUSHED_BUFFERS))
            return false;
         s->pointers[i] = b;
      }
   }

   for (unsigned i = 0; i < s->constant_count; i++) {
      p = isim_take(reader, 8);
      if (!p)
         return false;
      s->constants[i] = isim_u64(p);
   }

   for (unsigned i = 0; i < s->load_count; i++) {
      p = isim_take(reader, 9);
      if (!p)
         return false;
      struct isim_load *op = &s->loads[i];
      op->start = isim_u16(p);
      op->count = isim_u16(p + 2);
      op->binding = p[4];
      op->offset = isim_u32(p + 5);
      if (!isim_reserve_uniforms(used, s->uniforms, op->start, op->count))
         return false;
      op->data = NULL;
      if (op->binding == 255) {
         /* Up to the stage's uniforms (isim_reserve_uniforms() above). */
         size_t n = 2 * op->count;
         if (op->offset || !(p = isim_take(reader, n)) || !isim_load_data(op, p, n))
            return false;
      } else if (op->binding == ISIM_LOAD_TEXTURE_INDEX) {
         /* One byte per 32-bit word: a position in this stage's dense
          * texture table, or ISIM_NULL_TEXTURE for the sentinel. */
         size_t n = op->count / 2;
         if (op->offset || (op->count & 1) || n > sizeof(op->literal) ||
             !(p = isim_take(reader, n)))
            return false;
         for (unsigned k = 0; k < n; k++) {
            if (p[k] != ISIM_NULL_TEXTURE && p[k] >= nt)
               return false;
         }
         memcpy(op->literal, p, n);
      } else if (op->binding == ISIM_LOAD_ATTRIBUTE_STRIDE) {
         /* One byte per 32-bit word: a dense vertex binding (a Vulkan
          * binding, whose stride is dynamic state) or 255 for zero. */
         size_t n = op->count / 2;
         if (!vertex || op->offset || (op->count & 1) || n > sizeof(op->literal) ||
             !(p = isim_take(reader, n)))
            return false;
         for (unsigned k = 0; k < n; k++) {
            if (p[k] != 255 && (p[k] >= buffers || p[k] >= ISIM_MAX_BUFFERS))
               return false;
         }
         memcpy(op->literal, p, n);
      } else if (op->binding == ISIM_LOAD_HEAP_INDEX) {
         /* One byte per 32-bit word: dense texture k, ISIM_HEAP_SAMPLER +
          * dense sampler k, or 255 for zero. */
         size_t n = op->count / 2;
         if (op->offset || (op->count & 1) || n > sizeof(op->literal) ||
             !(p = isim_take(reader, n)))
            return false;
         for (unsigned k = 0; k < n; k++) {
            if (p[k] != 255 && p[k] >= nt &&
                !(p[k] >= ISIM_HEAP_SAMPLER && p[k] - ISIM_HEAP_SAMPLER < ns))
               return false;
         }
         memcpy(op->literal, p, n);
      } else if (op->binding == ISIM_LOAD_CONSTANT_DATA) {
         /* A pointer to `offset` inline bytes of constant data. */
         if (op->count != 4 || !op->offset || op->offset > ISIM_MAX_LOAD_DATA ||
             (op->offset & 3) || !(p = isim_take(reader, op->offset)) ||
             !isim_load_data(op, p, op->offset))
            return false;
      } else if (op->binding == 45 || op->binding == ISIM_LOAD_VERTEX_COUNT) {
         if (!vertex || op->offset || op->count != 2)
            return false;
      } else if (op->binding == ISIM_LOAD_MESH_GRID) {
         if (!vertex || (op->offset && op->offset != ISIM_MESH_GRID_THREADS) ||
             op->count != 4)
            return false;
      } else if (op->binding == ISIM_LOAD_BLEND_CONSTANT) {
         /* The four blend-colour floats, filled at draw time. */
         if (vertex || op->offset || op->count != 8)
            return false;
      } else if (op->binding >= buffers || (op->offset & 3)) {
         return false;
      }
   }
   /* A live input no CORE range writes may still be bound by a later
    * record (FUNCTIONS: a linked fragment's table replaces the CORE pointer
    * table); isim_validate_recipe() refuses whatever is left unbound. */
   s->unbound = 0;
   for (unsigned i = 0; i < 64; i++) {
      if (((s->live >> i) & 1) && !used[i])
         s->unbound |= BITFIELD64_BIT(i);
   }
   return true;
}

/* Whether a uniform half lies in one of the stage's bound ranges: its
 * pointer table or a load. */
static bool
isim_stage_binds(const struct isim_stage *s, unsigned half)
{
   if (s->ptr_count && half >= s->ptr_base && half < s->ptr_base + 4u * s->ptr_count)
      return true;
   for (unsigned i = 0; i < s->load_count; i++) {
      if (half >= s->loads[i].start && half < s->loads[i].start + s->loads[i].count)
         return true;
   }
   return false;
}

/* Record PREAMBLE: per stage (vertex, fragment), seven
 * u64 words of constant program input halves 64..511, which CORE's 64-bit
 * live mask cannot name (a dynamic library call record's pointer). Every
 * input half is bound and the stage has a constant program; the record is
 * present exactly when some stage reads such a half. */
static bool
isim_decode_preamble(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 2 * sizeof(out->stages[0].live_high))
      return false;
   bool any = false;
   for (unsigned s = 0; s < 2; s++) {
      struct isim_stage *st = &out->stages[s];
      for (unsigned w = 0; w < ARRAY_SIZE(st->live_high); w++) {
         const uint64_t bits = isim_u64(p + 8 * (ARRAY_SIZE(st->live_high) * s + w));
         st->live_high[w] = bits;
         any |= bits != 0;
         for (unsigned i = 0; i < 64; i++) {
            const unsigned half = 64 * (w + 1) + i;
            if (((bits >> i) & 1) && (!st->pre_size || half >= st->uniforms || !isim_stage_binds(st, half)))
               return false;
         }
      }
   }
   return any;
}

/* Record BUFFERS: u8 count of the dense buffers past the vertex
 * bindings, which the draw pushes. Present exactly when the vertex bindings
 * are full and there are more. */
static bool
isim_decode_buffers(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 1 || !p[0] || p[0] > ISIM_MAX_PUSHED_BUFFERS || out->buffers != ISIM_MAX_BUFFERS)
      return false;
   out->pushed_buffers = p[0];
   return true;
}

/* Every pushed buffer a pointer table names was pushed (record BUFFERS). */
static bool
isim_validate_pushed(const struct isim_recipe *r)
{
   for (unsigned s = 0; s < 2; s++) {
      for (unsigned i = 0; i < r->stages[s].ptr_count; i++) {
         const unsigned b = r->stages[s].pointers[i];
         if (b >= ISIM_POINTER_PUSHED_BUFFER &&
             b - ISIM_POINTER_PUSHED_BUFFER < ISIM_MAX_PUSHED_BUFFERS &&
             b - ISIM_POINTER_PUSHED_BUFFER >= r->pushed_buffers)
            return false;
      }
   }
   return true;
}

/* Metal depth and stencil attachment formats (MTLPixelFormat). */
static unsigned
isim_pipe_depth_format(unsigned metal)
{
   switch (metal) {
   case 0: return PIPE_FORMAT_NONE;
   case 250: return PIPE_FORMAT_Z16_UNORM;            /* Depth16Unorm */
   case 252: return PIPE_FORMAT_Z32_FLOAT;            /* Depth32Float */
   case 253: return PIPE_FORMAT_S8_UINT;              /* Stencil8 */
   case 255: return PIPE_FORMAT_Z24_UNORM_S8_UINT;    /* Depth24Unorm_Stencil8 */
   case 260: return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT; /* Depth32Float_Stencil8 */
   case 261: return PIPE_FORMAT_X32_S8X24_UINT;       /* X32_Stencil8 */
   case 262: return PIPE_FORMAT_X24S8_UINT;           /* X24_Stencil8 */
   default: return ~0u;
   }
}

static bool
isim_format_has_depth(unsigned format)
{
   return format == PIPE_FORMAT_Z16_UNORM || format == PIPE_FORMAT_Z32_FLOAT ||
          format == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

static bool
isim_format_has_stencil(unsigned format)
{
   return format == PIPE_FORMAT_S8_UINT || format == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ||
          format == PIPE_FORMAT_X32_S8X24_UINT || format == PIPE_FORMAT_X24S8_UINT;
}

/* Metal colour formats (MTLPixelFormat) used by ISR2 records, as the
 * attachment's pipe format: hk_format_to_pipe_format() of the VkFormat the
 * runtime gives the attachment. Each has a renderable ail_pixel_format, whose
 * tile lane width (agx3_tile_format_width()) is the one Apple's LSTCOL uses;
 * the shader itself converts, including the sRGB curve. The extended-range
 * formats are absent: Apple's tile holds F16 there and its PBE writes the
 * codes, while the Vulkan image is an integer container. Anything absent
 * refuses the recipe. */
static unsigned
isim_pipe_format(unsigned metal)
{
   switch (metal) {
   case 0: return PIPE_FORMAT_NONE;
   case 10: return PIPE_FORMAT_R8_UNORM;
   case 11: return PIPE_FORMAT_R8_SRGB;
   case 12: return PIPE_FORMAT_R8_SNORM;
   case 13: return PIPE_FORMAT_R8_UINT;
   case 14: return PIPE_FORMAT_R8_SINT;
   case 20: return PIPE_FORMAT_R16_UNORM;
   case 22: return PIPE_FORMAT_R16_SNORM;
   case 23: return PIPE_FORMAT_R16_UINT;
   case 24: return PIPE_FORMAT_R16_SINT;
   case 25: return PIPE_FORMAT_R16_FLOAT;
   case 30: return PIPE_FORMAT_R8G8_UNORM;
   case 31: return PIPE_FORMAT_R8G8_SRGB;
   case 32: return PIPE_FORMAT_R8G8_SNORM;
   case 33: return PIPE_FORMAT_R8G8_UINT;
   case 34: return PIPE_FORMAT_R8G8_SINT;
   case 40: return PIPE_FORMAT_B5G6R5_UNORM;   /* R5G6B5_UNORM_PACK16 */
   case 41: return PIPE_FORMAT_A1B5G5R5_UNORM; /* R5G5B5A1_UNORM_PACK16 */
   case 42: return PIPE_FORMAT_A4B4G4R4_UNORM; /* R4G4B4A4_UNORM_PACK16 */
   case 43: return PIPE_FORMAT_B5G5R5A1_UNORM; /* A1R5G5B5_UNORM_PACK16 */
   case 53: return PIPE_FORMAT_R32_UINT;
   case 54: return PIPE_FORMAT_R32_SINT;
   case 55: return PIPE_FORMAT_R32_FLOAT;
   case 60: return PIPE_FORMAT_R16G16_UNORM;
   case 62: return PIPE_FORMAT_R16G16_SNORM;
   case 63: return PIPE_FORMAT_R16G16_UINT;
   case 64: return PIPE_FORMAT_R16G16_SINT;
   case 65: return PIPE_FORMAT_R16G16_FLOAT;
   case 70: return PIPE_FORMAT_R8G8B8A8_UNORM;
   case 71: return PIPE_FORMAT_R8G8B8A8_SRGB;
   case 72: return PIPE_FORMAT_R8G8B8A8_SNORM;
   case 73: return PIPE_FORMAT_R8G8B8A8_UINT;
   case 74: return PIPE_FORMAT_R8G8B8A8_SINT;
   case 80: return PIPE_FORMAT_B8G8R8A8_UNORM;
   case 81: return PIPE_FORMAT_B8G8R8A8_SRGB;
   case 90: return PIPE_FORMAT_R10G10B10A2_UNORM;
   case 91: return PIPE_FORMAT_R10G10B10A2_UINT;
   case 92: return PIPE_FORMAT_R11G11B10_FLOAT;
   case 93: return PIPE_FORMAT_R9G9B9E5_FLOAT;
   case 94: return PIPE_FORMAT_B10G10R10A2_UNORM;
   case 103: return PIPE_FORMAT_R32G32_UINT;
   case 104: return PIPE_FORMAT_R32G32_SINT;
   case 105: return PIPE_FORMAT_R32G32_FLOAT;
   case 110: return PIPE_FORMAT_R16G16B16A16_UNORM;
   case 112: return PIPE_FORMAT_R16G16B16A16_SNORM;
   case 113: return PIPE_FORMAT_R16G16B16A16_UINT;
   case 114: return PIPE_FORMAT_R16G16B16A16_SINT;
   case 115: return PIPE_FORMAT_R16G16B16A16_FLOAT;
   case 123: return PIPE_FORMAT_R32G32B32A32_UINT;
   case 124: return PIPE_FORMAT_R32G32B32A32_SINT;
   case 125: return PIPE_FORMAT_R32G32B32A32_FLOAT;
   default: return ~0u;
   }
}

/* The ISR1 body after its magic: two legacy colour slots, the shared fields,
 * then the stages. ISR2 carries the same bytes as record CORE. */
static bool
isim_decode_core(struct isim_recipe *out, const uint8_t *body, size_t size)
{
   static const unsigned formats[] = {
      PIPE_FORMAT_NONE, PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R16_FLOAT,
   };
   /* Byte 7 marked a form with a clamp of its own, now record VERTEX's. */
   if (size < 10 || body[7])
      return false;
   for (unsigned i = 0; i < 2; i++) {
      if (body[i] >= sizeof(formats) / sizeof(formats[0]))
         return false;
      out->formats[i] = formats[body[i]];
      out->masks[i] = body[2 + i];
   }
   out->rt_count = body[1] ? 2 : body[0] ? 1 : 0;
   out->samples = body[4];
   out->buffers = body[5];
   out->classes = body[6];
   out->release = isim_u16(body + 8);
   out->depth_format = out->stencil_format = PIPE_FORMAT_NONE;
   if (out->buffers > ISIM_MAX_BUFFERS)
      return false;

   struct isim_reader reader = {body + 10, size - 10};
   const struct isim_stage *vs = &out->stages[0];
   if (!isim_decode_stage(&reader, &out->stages[0], out->buffers, 0, true))
      return false;
   unsigned first = __builtin_popcount(vs->textures) + __builtin_popcount(vs->samplers);
   /* A tile reader may have neither colour stores nor a loader release.
    * In that case CORE still carries its fragment. Only a matching PIXEL
    * and IMAGEBLOCK may authorize this below. */
   const bool reader_only = !isim_recipe_fragment(out) && reader.left;
   out->reader_only = reader_only;
   return ((!reader_only && !isim_recipe_fragment(out)) ||
           isim_decode_stage(&reader, &out->stages[1], out->buffers, first,
                             false)) && !reader.left;
}

/* Record TARGETS: u8 count, then per slot u16 Metal format (0 for nil), u8
 * physical mask, u16 tile offset, u8 tile size. Replaces the CORE slots. */
static bool
isim_decode_targets(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n < 1 || !p[0] || p[0] > ISIM_MAX_RTS || n != 1 + 6u * p[0])
      return false;
   out->rt_count = p[0];
   memset(out->formats, 0, sizeof(out->formats));
   memset(out->masks, 0, sizeof(out->masks));
   for (unsigned i = 0; i < out->rt_count; i++) {
      const uint8_t *e = p + 1 + 6 * i;
      const unsigned format = isim_pipe_format(isim_u16(e));
      if (format == ~0u || e[2] > 15 || (format == PIPE_FORMAT_NONE && (e[2] || e[5])))
         return false;
      out->formats[i] = format;
      out->masks[i] = e[2];
      out->tile_offsets[i] = isim_u16(e + 3);
      out->tile_sizes[i] = e[5];
   }
   return true;
}

/* Record DEPTH: u16 Metal depth format, u16 Metal stencil format. */
static bool
isim_decode_depth(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 4)
      return false;
   out->depth_format = isim_pipe_depth_format(isim_u16(p));
   out->stencil_format = isim_pipe_depth_format(isim_u16(p + 2));
   return out->depth_format != ~0u && out->stencil_format != ~0u &&
          (out->depth_format == PIPE_FORMAT_NONE || isim_format_has_depth(out->depth_format)) &&
          (out->stencil_format == PIPE_FORMAT_NONE ||
           isim_format_has_stencil(out->stencil_format)) &&
          (out->depth_format != PIPE_FORMAT_NONE || out->stencil_format != PIPE_FORMAT_NONE);
}

/* Record PIXEL: u8 samples, u8 written colour slots, u16 release, u32 flags. */
static bool
isim_decode_pixel(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 8)
      return false;
   out->samples = p[0];
   out->classes = p[1];
   out->release = isim_u16(p + 2);
   memcpy(&out->flags, p + 4, 4);
   return true;
}

/* Apple's pixel release for a fragment that stores the colour slots in
 * written (tests/metal/native/dynamic.py release_ok()): gate bit 9; from bit
 * 2, two bits per colour partition (isim_colour_partitions), which the
 * loader releases unless a written slot owns it; bits 0-1 for coverage (bit 0
 * clear: sample mask; both clear: isim_keeps_class_1(), and the fragment
 * orders a colour). 0 is a recipe with no fragment. */
static bool
isim_release_ok(unsigned written, unsigned release)
{
   if (!release)
      return !written;
   /* Slot s < 3 is in partition s, every later slot in partition 0
    * (agx3_g17p_mrt_class_pair; Apple's gap-0-3-7 releases 0x2f3, gap-2-5
    * 0x233), not s mod 3. */
   const unsigned partitions = isim_colour_partitions(written);
   unsigned colours = 0;
   for (unsigned p = 0; p < 3; p++) {
      if (partitions & (1u << p))
         colours |= 12u << (2 * p);
   }
   return !(release & ~0x2ffu) && (release & 0x200) &&
          (release & 0xfc) == (0xfc ^ colours) &&
          ((release & 3) >= 2 || (!(release & 3) && colours));
}

/* Record SAMPLING: per stage, vertex then fragment, u16 compare, u16 one_d,
 * u16 one_d_array (tests/metal/native/sampling.py), or the same as u32 (24
 * bytes, accept form SW) when a mask passes bit 15. Bit i of compare is dense
 * sampler i (bound samplers, then the constexpr samplers); bit i of the
 * others dense texture i. Follows CORE, so the stages' tables are known. */
static bool
isim_decode_sampling(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   const unsigned w = n == 12 ? 2 : n == 24 ? 4 : 0;
   uint32_t all = 0;
   if (!w)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      struct isim_stage *s = &out->stages[i];
      const uint8_t *q = p + 3 * w * i;
      const unsigned nt = __builtin_popcount(s->textures);
      const unsigned ns = __builtin_popcount(s->samplers) + s->constant_count;
      s->compare = w == 2 ? isim_u16(q) : isim_u32(q);
      s->one_d = w == 2 ? isim_u16(q + 2) : isim_u32(q + 4);
      s->one_d_array = w == 2 ? isim_u16(q + 4) : isim_u32(q + 8);
      all |= s->compare | s->one_d | s->one_d_array;
      if (((uint64_t)s->compare >> ns) ||
          ((uint64_t)(s->one_d | s->one_d_array) >> nt) ||
          (s->one_d & s->one_d_array))
         return false;
   }
   /* The u32 form only when a mask needs it. */
   return w == 2 || (all >> 16);
}

/* Record VERTEX decodes, and the vertex stage has exactly one
 * load-248 element count, at the record's clamp half, when the record asks
 * for a bound and none otherwise. */
static bool
isim_validate_vertex(const struct isim_recipe *r)
{
   struct isim_vertex v;
   if (!isim_decode_vertex(r, &v))
      return false;
   const struct isim_stage *vs = &r->stages[0];
   unsigned counts = 0;
   for (unsigned i = 0; i < vs->load_count; i++) {
      if (vs->loads[i].binding == ISIM_LOAD_VERTEX_COUNT) {
         if (vs->loads[i].start != v.clamp)
            return false;
         counts++;
      }
   }
   return counts == (v.guard ? 1 : 0) && v.guard < vs->size - vs->entry;
}

/* Record ARGUMENTS: u8 version 1, then the heaps (ISIM_ARGUMENTS_*) the
 * vertex and the fragment stage read. It is present exactly when a stage
 * reads a heap, and agrees with the stages' pointer slots. */
static bool
isim_validate_arguments(const struct isim_recipe *r)
{
   uint8_t heaps[2] = {0};
   for (unsigned s = 0; s < 2; s++) {
      for (unsigned i = 0; i < r->stages[s].ptr_count; i++) {
         const unsigned b = r->stages[s].pointers[i];
         heaps[s] |= b == ISIM_POINTER_TEXTURE_HEAP ? ISIM_ARGUMENTS_TEXTURE_HEAP :
                     b == ISIM_POINTER_INFO_HEAP ? ISIM_ARGUMENTS_INFO_HEAP :
                     b == ISIM_POINTER_SAMPLER_HEAP ? ISIM_ARGUMENTS_SAMPLER_HEAP : 0;
      }
   }
   if (heaps[1] & ISIM_ARGUMENTS_INFO_HEAP) {
      /* Only direct read-only texture arguments. The launch checks those
       * exact indices against both heaps before publishing either base. */
      const struct isim_stage *p = &r->stages[1];
      if (heaps[1] != (ISIM_ARGUMENTS_TEXTURE_HEAP | ISIM_ARGUMENTS_INFO_HEAP) ||
          r->images || !p->textures)
         return false;
      for (unsigned j = 0; j < p->ptr_count; ++j) {
         const unsigned b = p->pointers[j];
         if (b != ISIM_POINTER_TEXTURE_HEAP && b != ISIM_POINTER_INFO_HEAP &&
             b != 53 && b != 255)
            return false;
      }
      uint32_t named = 0;
      for (unsigned i = 0; i < p->load_count; i++) {
         const struct isim_load *op = &p->loads[i];
         if (op->binding == ISIM_LOAD_HEAP_INDEX)
            return false;
         if (op->binding == ISIM_LOAD_TEXTURE_INDEX) {
            for (unsigned j = 0; j < op->count / 2; j++) {
               if (op->literal[j] != ISIM_NULL_TEXTURE)
                  named |= BITFIELD_BIT(op->literal[j]);
            }
         }
      }
      if (named != BITFIELD_MASK(util_bitcount(p->textures)))
         return false;
   }
   if (!r->arguments_size)
      return !heaps[0] && !heaps[1];
   return r->arguments_size == 3 && r->arguments[0] == 1 &&
          r->arguments[1] == heaps[0] && r->arguments[2] == heaps[1] &&
          (heaps[0] || heaps[1]);
}

/* Record IMAGES (ISR2.md, tests/metal/native/images.py): u8 version 1, u32
 * the fragment's written textures as Metal slots. Version 2, where one is no
 * 2D (or 1D) texture: then u32 those written as an array, u32 as a cube, u32
 * as a 3D texture. */
static bool
isim_decode_images(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (!(n == 5 && p[0] == 1) && !(n == 17 && p[0] == 2))
      return false;
   out->images = isim_u32(p + 1);
   if (n == 5)
      return out->images != 0;
   out->images_layered = isim_u32(p + 5);
   out->images_cube = isim_u32(p + 9);
   out->images_volume = isim_u32(p + 13);
   const uint32_t flat = out->images_layered | out->images_cube;
   return (flat | out->images_volume) && !((flat | out->images_volume) & ~out->images) &&
          !(flat & out->images_volume);
}

/* The fragment names its image table (pointer 50) exactly when record
 * IMAGES names the textures it writes, which are its own, and the draw
 * writes memory (ISIM_RECIPE_WRITES_MEMORY). The vertex stage has no image
 * table (isim_decode_stage). */
static bool
isim_validate_images(const struct isim_recipe *r)
{
   bool table = false;
   for (unsigned i = 0; i < r->stages[1].ptr_count; i++)
      table |= r->stages[1].pointers[i] == ISIM_POINTER_IMAGES;
   if (!r->images)
      return !table;
   return table && isim_recipe_fragment(r) && !(r->images & ~r->stages[1].textures) &&
          (r->flags & ISIM_RECIPE_WRITES_MEMORY);
}

/* Rules every decoded recipe must satisfy. */
static bool
isim_validate_recipe(const struct isim_recipe *r, bool legacy)
{
   /* Every live input of each constant program is written at each draw
    * (isim_decode_stage(), isim_decode_functions_record()). */
   if (r->stages[0].unbound || r->stages[1].unbound)
      return false;
   unsigned masked = 0, end = 0;
   for (unsigned i = 0; i < r->rt_count; i++) {
      const unsigned mask = r->masks[i];
      if (mask)
         masked |= 1u << i;
      if (legacy && ((r->formats[i] == PIPE_FORMAT_NONE && (!i || mask)) ||
                     (mask != 0 && mask != 1 && mask != 2 &&
                      !(mask == 3 && r->formats[i] == PIPE_FORMAT_R16G16_FLOAT) && mask != 15)))
         return false;
      /* TARGETS: every present slot has Apple's tile slot, in index
       * order inside one 128-byte sample, for the link to move it. */
      if (!legacy && r->formats[i] != PIPE_FORMAT_NONE &&
          (!r->tile_sizes[i] || r->tile_offsets[i] < end ||
           r->tile_offsets[i] + r->tile_sizes[i] > 128))
         return false;
      if (!legacy && r->tile_sizes[i])
         end = r->tile_offsets[i] + r->tile_sizes[i];
   }
   /* The written slots are the ones Apple's fragment stores: with record
    * TARGETS a masked slot whose blend is a no-op is left out; the legacy
    * CORE slots write exactly their masks. A fragment stage exists exactly
    * when there is a pixel release or it owns every pixel class.
    * Blend-colour loads come with ISIM_RECIPE_BLEND_CONSTANT and only in the
    * fragment stage. */
   const bool owned = r->flags & ISIM_RECIPE_OWNS_PIXEL;
   bool blend_constant = false;
   for (unsigned i = 0; (r->release || owned) && i < r->stages[1].load_count; i++)
      blend_constant |= r->stages[1].loads[i].binding == ISIM_LOAD_BLEND_CONSTANT;
   if (r->rt_count > (legacy ? 2 : ISIM_MAX_RTS) || (legacy && r->apple_tiles) ||
       (legacy ? r->classes != masked : (r->classes & ~masked) != 0) ||
       (!r->release && !owned) != !r->stages[1].size ||
       !(r->flags & ISIM_RECIPE_BLEND_CONSTANT) != !blend_constant ||
       !isim_validate_vertex(r) || !isim_validate_arguments(r) || !isim_validate_pushed(r) ||
       !isim_validate_images(r))
      return false;
   /* 1, 2, 4 or 8 samples (record PIXEL); depth and stencil formats were
    * checked by isim_decode_depth. Every flag but the vertex stage's needs a
    * fragment, and a depth, stencil or coverage update owns pixel class 1, so
    * the loader must not release it. */
   if ((r->samples != 1 && r->samples != 2 && r->samples != 4 && r->samples != 8) ||
       (r->flags & ~(ISIM_RECIPE_ZS_FLAGS | ISIM_RECIPE_BLEND_CONSTANT |
                     ISIM_RECIPE_WRITES_MEMORY | ISIM_RECIPE_EARLY_TESTS |
                     ISIM_RECIPE_OWNS_PIXEL | ISIM_RECIPE_VERTEX_WRITES_MEMORY)) ||
       ((r->flags & ~ISIM_RECIPE_VERTEX_WRITES_MEMORY) && !isim_recipe_fragment(r)) ||
       /* Early tests belong to a storing fragment, and only one that keeps
        * the depth it is given (depth mode UNCHANGED). */
       ((r->flags & ISIM_RECIPE_EARLY_TESTS) &&
        (r->flags & (ISIM_RECIPE_WRITES_MEMORY | ISIM_RECIPE_WRITES_DEPTH)) !=
           ISIM_RECIPE_WRITES_MEMORY) ||
       ((r->flags & (ISIM_RECIPE_CLASS1_UPDATES | ISIM_RECIPE_ALPHA_TO_COVERAGE)) &&
        (r->release & 1)))
      return false;
   /* The loader of a fragment that owns every class releases none. The
    * fragment owns class 0 as well (writes_sample_mask), but the depth mode
    * says where its tests run, as for one that owns fewer: with EARLY_TESTS
    * the mode is that of the same fragment without stores
    * (agx_ppp_fragment_depth_mode()). A tile function has no tests. */
   if (owned)
      return !r->release &&
             (r->classes || (r->imageblock_B && r->tile) ||
              /* A tile function that only copies tile memory out. */
              (r->tile && (r->flags & ISIM_RECIPE_WRITES_MEMORY))) &&
             !(r->tile && (r->flags & ISIM_RECIPE_EARLY_TESTS));
   /* Tile memory: a fragment that stores colour may order other partitions
    * than its written slots (read-only [[color(n)]], raster order groups);
    * any release whose loader Borealis can reproduce is accepted. */
   if (r->classes && r->release)
      return isim_release_partitions(r->release) != 0;
   return isim_release_ok(r->classes, r->release);
}

/* The explicit imageblock is no alias of an application's colour: its
 * slots follow the colours and have offsets of their own. Fragments update
 * it in the raster order groups their release names. A tile function owns all
 * classes, the pixel gate included. */
static bool
isim_block_recipe_ok(const struct isim_recipe *r)
{
   const unsigned slots = isim_block_slots(r->imageblock_B);
   if (!r->apple_tiles || r->tess || !slots || r->rt_count <= slots || r->samples != 1)
      return false;
   const unsigned colours = r->rt_count - slots;
   unsigned end = 0;
   for (unsigned i = 0; i < colours; i++) {
      if (r->tile_sizes[i])
         end = r->tile_offsets[i] + r->tile_sizes[i];
   }
   if (!end)
      return false;
   /* Apple's code reaches the struct from the next multiple of 8 behind the
    * colours, or of 16 for one with members so aligned. The worker's helpers
    * name the slots as colours of 4-byte lanes; older workers know only the
    * struct of 4 bytes and leave it at 8 in helpers too. */
   const unsigned start = r->tile_offsets[colours];
   if (!(r->tile_helper && start == ALIGN_POT(end, 4)) &&
       !((!r->tile_helper || r->imageblock_B == 4) && start == ALIGN_POT(end, 8)) &&
       !(!r->tile_helper && start == ALIGN_POT(end, 16)))
      return false;
   for (unsigned i = 0; i < slots; i++) {
      const unsigned bytes = isim_block_slot_B(r->imageblock_B, i), rt = colours + i;
      if (r->formats[rt] != isim_block_format(bytes) ||
          (r->masks[rt] & BITFIELD_MASK(bytes / 4)) != BITFIELD_MASK(bytes / 4) ||
          r->tile_offsets[rt] != start + 16 * i || r->tile_sizes[rt] != bytes)
         return false;
   }
   const unsigned stores = ISIM_RECIPE_OWNS_PIXEL | ISIM_RECIPE_WRITES_MEMORY;
   /* Every other rule for a fragment is isim_validate_recipe()'s. */
   if (!r->tile)
      return true;
   if (r->release || !(r->tile_strip && r->tile_matches))
      return false;
   /* A helper copies tile memory out or back. A function of the application's
    * may write the struct and memory, not the colours: Apple compiles one that
    * does otherwise, and the worker makes a kernel of it. */
   if (r->tile_helper)
      return r->flags == (r->classes ? ISIM_RECIPE_OWNS_PIXEL : stores);
   return !(r->classes & BITFIELD_MASK(colours)) &&
          (r->flags == stores || (r->classes && r->flags == ISIM_RECIPE_OWNS_PIXEL));
}

enum isim_record {
   ISIM_RECORD_CORE = 1,
   ISIM_RECORD_BUFFERS = 0x03,
   ISIM_RECORD_TARGETS = 0x10,
   ISIM_RECORD_DEPTH = 0x11,
   ISIM_RECORD_PIXEL = 0x12,
   ISIM_RECORD_TILES = 0x13,
   ISIM_RECORD_DISPATCH = 0x14,
   ISIM_RECORD_IMAGEBLOCK = 0x15,
   ISIM_RECORD_VERTEX = 0x20,
   ISIM_RECORD_TESS = 0x21,
   ISIM_RECORD_ARGUMENTS = 0x30,
   ISIM_RECORD_SAMPLING = 0x31,
   ISIM_RECORD_IMAGES = 0x32,
   ISIM_RECORD_FUNCTIONS = 0x39,
   ISIM_RECORD_PREAMBLE = 0x38,
};

/* Record DISPATCH: u8 version, the geometry of the worker's vertex program,
 * and u8 flags. */
enum isim_dispatch_version {
   ISIM_DISPATCH_TRIANGLE = 1, /* three vertices, larger than the viewport */
   ISIM_DISPATCH_STRIP = 2,    /* four, on the viewport's corners */
};
enum isim_dispatch_flag {
   ISIM_DISPATCH_MATCHES_TILE = 1, /* threadgroupSizeMatchesTileSize */
   ISIM_DISPATCH_HELPER = 2,       /* isim_recipe::tile_helper */
   ISIM_DISPATCH_LAYERED = 4,      /* isim_recipe::tile_layered */
};

/* Record FUNCTIONS (ISR2.md, ftab.render_record): u8 version 1, u8 stage 1,
 * u16 ptr_base, u64 live_high, u8 ptr_count, the bindings, u8 count, u32
 * offsets, u8 nbits, 32-byte bitmaps, u8 npatch, then u32 at, u8 high, u8
 * index, u8 bitmap per patch. Follows CORE, so the fragment is known. A
 * linked fragment has no CORE pointer table, textures or samplers.
 *
 * Every table word is written at each draw (isim_graphics_ranges()): a
 * dense buffer's address, or zero for 255 (the function table's own word,
 * which the constant program reads as an index). So the table binds the
 * constant program's inputs that CORE leaves unbound, and those from half
 * 64 on; with the stage's loads it must bind all of them, and no load may
 * write into it.
 *
 * Constant samplers stay in the stage as in any other: Apple's compiler
 * emits its default sampler state for fragments that sample nothing (as
 * for CORE stages without textures or samplers), and a stage's constants
 * are bound only where a pointer word addresses them (the dense tables
 * 49 and 53, the sampler heap: isim_range_address()). This table holds
 * buffer addresses and zero only, and the stage has no texture to sample,
 * so nothing in the fragment or its functions can read them. */
static bool
isim_decode_functions_record(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   struct isim_functions *f = &out->functions;
   struct isim_stage *s = &out->stages[1];
   size_t at = 13;
   if (n < at + 1 || p[0] != 1 || p[1] != 1 || !isim_recipe_fragment(out))
      return false;
   f->ptr_base = isim_u16(p + 2);
   f->live_high = isim_u64(p + 4);
   f->ptr_count = p[12];
   if (s->ptr_count || s->ptr_base || !s->pre_size || !s->entry || s->textures ||
       s->samplers || !f->ptr_count ||
       f->ptr_count > ISIM_MAX_POINTERS || (f->ptr_base & 1) ||
       f->ptr_base + 4u * f->ptr_count > s->uniforms ||
       (f->live_high && util_last_bit64(f->live_high) + 64 > s->uniforms) ||
       n - at < f->ptr_count + 1u)
      return false;
   for (unsigned i = 0; i < f->ptr_count; i++) {
      f->bindings[i] = p[at + i];
      if (f->bindings[i] != 255 && f->bindings[i] != ISIM_LOAD_DEPTH_RANGE &&
          f->bindings[i] >= out->buffers)
         return false;
   }
   const unsigned end = f->ptr_base + 4u * f->ptr_count;
   for (unsigned i = 0; i < s->load_count; i++) {
      if (s->loads[i].start < end && f->ptr_base < s->loads[i].start + s->loads[i].count)
         return false;
   }
   for (unsigned i = 0; i < 64; i++) {
      if ((((s->unbound >> i) & 1) && (i < f->ptr_base || i >= end)) ||
          (((f->live_high >> i) & 1) && (64 + i < f->ptr_base || 64 + i >= end) &&
           !isim_stage_binds(s, 64 + i)))
         return false;
   }
   s->unbound = 0;
   at += f->ptr_count;
   f->count = p[at++];
   if (!f->count || f->count > ISIM_MAX_FUNCTIONS || n - at < 4u * f->count + 1)
      return false;
   for (unsigned i = 0; i < f->count; i++) {
      f->offsets[i] = isim_u32(p + at + 4 * i);
      if (f->offsets[i] <= s->entry || f->offsets[i] >= s->size || (f->offsets[i] & 1))
         return false;
   }
   at += 4 * f->count;
   f->nbits = p[at++];
   if (!f->nbits || f->nbits > ISIM_MAX_FUNCTION_BITS || n - at < 32u * f->nbits + 1)
      return false;
   unsigned bytes[ISIM_MAX_FUNCTION_BITS];
   for (unsigned m = 0; m < f->nbits; m++) {
      uint64_t seen[2] = {0};
      bytes[m] = 0;
      for (unsigned b = 0; b < 32; b++) {
         const uint8_t bit = f->bits[m][b] = p[at + 32 * m + b];
         if (bit >= 128 || (seen[bit / 64] & BITFIELD64_BIT(bit % 64)))
            return false;
         seen[bit / 64] |= BITFIELD64_BIT(bit % 64);
         bytes[m] = MAX2(bytes[m], bit / 8 + 1u);
      }
   }
   at += 32 * f->nbits;
   f->npatch = p[at++];
   if (!f->npatch || f->npatch > ISIM_MAX_FUNCTION_PATCHES || n - at != 7u * f->npatch)
      return false;
   for (unsigned i = 0; i < f->npatch; i++, at += 7) {
      struct isim_function_patch *e = &f->patches[i];
      *e = (struct isim_function_patch){isim_u32(p + at), p[at + 4], p[at + 5], p[at + 6]};
      if (e->high > 1 || e->bitmap >= f->nbits || (e->at & 1) ||
          (e->high ? e->index != 255 : e->index >= f->count) ||
          e->at >= s->size || s->size - e->at < bytes[e->bitmap])
         return false;
   }
   return true;
}

/* ISR1: the CORE body after the magic. ISR2: u8 record count, then records of
 * u8 tag, u16 length and payload. CORE comes first; every other tag may
 * appear once and overrides the CORE fields it describes. Unknown tags
 * refuse the recipe, so an older driver never half-understands a response. */
static bool
isim_decode_recipe(struct isim_recipe *r, const uint8_t *blob, size_t size)
{
   if (!r || !blob || size < 5)
      return false;
   struct isim_recipe out = {0};
   if (!memcmp(blob, "ISR1", 4)) {
      if (!isim_decode_core(&out, blob + 4, size - 4) || out.reader_only ||
          !isim_validate_recipe(&out, true))
         return false;
      *r = out;
      return true;
   }
   if (memcmp(blob, "ISR2", 4))
      return false;
   const unsigned count = blob[4];
   size_t at = 5;
   uint64_t seen = 0;
   for (unsigned i = 0; i < count; i++) {
      if (size - at < 3)
         return false;
      const unsigned tag = blob[at], n = isim_u16(blob + at + 1);
      const uint8_t *p = blob + at + 3;
      at += 3;
      if (size - at < n || (tag == ISIM_RECORD_CORE) != !i || (seen & BITFIELD64_BIT(tag & 63)))
         return false;
      seen |= BITFIELD64_BIT(tag & 63);
      at += n;
      bool ok;
      switch (tag) {
      case ISIM_RECORD_CORE: ok = isim_decode_core(&out, p, n); break;
      case ISIM_RECORD_TARGETS: ok = isim_decode_targets(&out, p, n); break;
      case ISIM_RECORD_DEPTH: ok = isim_decode_depth(&out, p, n); break;
      case ISIM_RECORD_PIXEL: ok = isim_decode_pixel(&out, p, n); break;
      case ISIM_RECORD_TILES: ok = !n; out.apple_tiles = true; break;
      case ISIM_RECORD_IMAGEBLOCK:
         ok = n == 1 && isim_block_slots(p[0]);
         out.imageblock_B = ok ? p[0] : 0;
         break;
      case ISIM_RECORD_DISPATCH:
         /* A helper always matches the tile. */
         ok = n == 2 &&
              (p[0] == ISIM_DISPATCH_TRIANGLE || p[0] == ISIM_DISPATCH_STRIP) &&
              !(p[1] & ~(ISIM_DISPATCH_MATCHES_TILE | ISIM_DISPATCH_HELPER |
                         ISIM_DISPATCH_LAYERED)) &&
              (!(p[1] & ISIM_DISPATCH_HELPER) ||
               (p[1] & ISIM_DISPATCH_MATCHES_TILE));
         out.tile_strip = ok && p[0] == ISIM_DISPATCH_STRIP;
         out.tile = ok;
         out.tile_matches = ok && (p[1] & ISIM_DISPATCH_MATCHES_TILE);
         out.tile_helper = ok && (p[1] & ISIM_DISPATCH_HELPER);
         out.tile_layered = ok && (p[1] & ISIM_DISPATCH_LAYERED);
         break;
      case ISIM_RECORD_SAMPLING: ok = isim_decode_sampling(&out, p, n); break;
      case ISIM_RECORD_IMAGES: ok = isim_decode_images(&out, p, n); break;
      case ISIM_RECORD_BUFFERS: ok = isim_decode_buffers(&out, p, n); break;
      case ISIM_RECORD_FUNCTIONS: ok = isim_decode_functions_record(&out, p, n); break;
      case ISIM_RECORD_PREAMBLE: ok = isim_decode_preamble(&out, p, n); break;
      case ISIM_RECORD_VERTEX:
         ok = n && n <= sizeof(out.vertex);
         if (ok)
            memcpy(out.vertex, p, out.vertex_size = n);
         break;
      case ISIM_RECORD_TESS:
         /* u8 domain: 0 triangle, 1 quad; then optionally u8 count and per
          * per-patch layout u8 dense buffer binding, u32 bytes per patch, or
          * ISIM_TESS_BIND_STRIDE + elements per patch (1..32) for a layout of
          * dynamic stride (form TA). */
         ok = n && p[0] <= 1 &&
              (n == 1 || (n >= 2 && p[1] && p[1] <= ISIM_TESS_LAYOUTS &&
                          n == 2u + 5u * p[1]));
         if (ok) {
            out.tess = p[0] ? ISIM_TESS_QUAD : ISIM_TESS_TRIANGLE;
            out.tess_layouts = n == 1 ? 0 : p[1];
            for (unsigned k = 0; k < out.tess_layouts; k++) {
               const uint8_t *e = p + 2 + 5 * k;
               out.tess_bindings[k] = e[0];
               out.tess_patch_bytes[k] = isim_u16(e + 1) | ((uint32_t)isim_u16(e + 3) << 16);
               ok &= e[0] < out.buffers && out.tess_patch_bytes[k] != 0 &&
                     (out.tess_patch_bytes[k] < ISIM_TESS_BIND_STRIDE ||
                      out.tess_patch_bytes[k] - ISIM_TESS_BIND_STRIDE - 1 < 32);
            }
         }
         break;
      case ISIM_RECORD_ARGUMENTS:
         ok = n && n <= sizeof(out.arguments);
         if (ok)
            memcpy(out.arguments, p, out.arguments_size = n);
         break;
      default: ok = false;
      }
      if (!ok)
         return false;
   }
   /* Only a reader of the explicit imageblock and a tile function that copies
    * tile memory out own every class and store none. */
   if (out.reader_only && !out.tile && !out.imageblock_B)
      return false;
   const bool legacy = !(seen & BITFIELD64_BIT(ISIM_RECORD_TARGETS & 63));
   /* A post-tessellation program has no vertex ID: no VERTEX record. */
   if (out.tess && out.vertex_size)
      return false;
   /* A tile function runs as a fragment that owns its pixels (tile.py
    * own_pixels) behind a vertex program that fetches nothing. The two
    * triangles of a strip share the pixels of its diagonal, with some of the
    * samples each, and would run the function twice in them: with several
    * samples a pixel it is the triangle that covers the pass, for a helper
    * too, which is a strip otherwise. */
   if (out.tile && (out.tess || out.vertex_size ||
                    (out.samples != 1 && out.tile_strip) ||
                    (out.samples == 1 && out.tile_helper && !out.tile_strip) ||
                    !out.rt_count || !(out.flags & ISIM_RECIPE_OWNS_PIXEL) ||
                    (out.flags & (ISIM_RECIPE_ZS_FLAGS | ISIM_RECIPE_VERTEX_WRITES_MEMORY))))
      return false;
   if (out.imageblock_B && (legacy || !isim_block_recipe_ok(&out)))
      return false;
   if (!count || at != size || !isim_validate_recipe(&out, legacy))
      return false;
   *r = out;
   return true;
}
