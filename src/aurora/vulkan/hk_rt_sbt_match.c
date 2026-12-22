/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_rt_sbt_match.h"
#include "compiler/nir/nir_builder.h"

#include <assert.h>
#include <stdlib.h>

static int
compare_handles(const void *a, const void *b)
{
   const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
   return (x > y) - (x < y);
}

nir_def *
hk_rt_handle_in_range(nir_builder *b, nir_def *handle, uint32_t lo, uint32_t hi)
{
   assert(handle->bit_size == 32 && lo <= hi);

   if (lo == hi)
      return nir_ieq_imm(b, handle, lo);

   /* The size of the full range, 2^32, does not fit the comparison. */
   if (lo == 0 && hi == UINT32_MAX)
      return nir_imm_true(b);

   /* Handles below lo wrap around to above the size of the range. */
   return nir_ult_imm(b, nir_iadd_imm(b, handle, -(int64_t)lo),
                      (uint64_t)(hi - lo) + 1);
}

nir_def *
hk_rt_handle_is_any_of(nir_builder *b, nir_def *handle, uint32_t *handles,
                       uint32_t count)
{
   nir_def *cond = NULL;

   qsort(handles, count, sizeof(*handles), compare_handles);

   for (uint32_t i = 0; i < count;) {
      const uint32_t lo = handles[i++];
      uint32_t hi = lo;

      /* Take the repeats of hi and its successor. */
      while (i < count && handles[i] - hi <= 1)
         hi = handles[i++];

      nir_def *test = hk_rt_handle_in_range(b, handle, lo, hi);
      cond = cond ? nir_ior(b, cond, test) : test;
   }

   return cond ? cond : nir_imm_false(b);
}
