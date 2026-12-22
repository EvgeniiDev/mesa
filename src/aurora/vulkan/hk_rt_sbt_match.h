/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <stdint.h>
struct nir_builder;
struct nir_def;

/* Whether the 32-bit `handle` is in [lo, hi], both ends included. */
struct nir_def *hk_rt_handle_in_range(struct nir_builder *b,
                                      struct nir_def *handle, uint32_t lo,
                                      uint32_t hi);

/*
 * Whether the 32-bit `handle` is one of the `count` values in `handles`, which
 * may repeat and come in any order; the array is sorted in place.  Costs one
 * comparison per run of consecutive values.  A value that is not in the array
 * never matches, even between two that are.
 */
struct nir_def *hk_rt_handle_is_any_of(struct nir_builder *b,
                                       struct nir_def *handle,
                                       uint32_t *handles, uint32_t count);
