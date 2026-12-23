/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Whether this device runs an imported object function, and with how much
 * payload. isim_import_object_mesh() refuses by it, and the runtime asks it
 * through isim_object_payload_limit() when an app makes the pipeline, which
 * is earlier: the import waits for the first draw's threadgroup sizes. */
#pragma once

#include "hk_nir_lower_mesh.h"
#include "hk_private.h"

/* No object function runs: the kernel lacks a feature the object stage needs,
 * first of all the storage DRM_ASAHI_FEATURE_TASK_MESH_STORAGE names. */
#define ISIM_OBJECT_NO_KERNEL_STORAGE -1
/* No object function runs on this chip, whatever the kernel. */
#define ISIM_OBJECT_UNSUPPORTED -2
/* Metal's most payload bytes. */
#define ISIM_OBJECT_PAYLOAD_MAX 16384

/* The most payload bytes, the record before them not counted, or one of the
 * two reasons above. Gen1 runs an object function as a kernel that writes the
 * payload to memory of the draw's (hk_isim_object_kernel.h): any payload
 * Metal takes, on any kernel. */
static inline int32_t
isim_object_payload_max(enum agx_chip chip, uint64_t kernel_features)
{
   if (agx_chip_gen1_mesh(chip))
      return ISIM_OBJECT_PAYLOAD_MAX;
   if (!agx_chip_g17_m5(chip))
      return ISIM_OBJECT_UNSUPPORTED;
   return hk_m5_task_record(kernel_features)
             ? (int32_t)hk_m5_task_payload_limit(kernel_features)
             : ISIM_OBJECT_NO_KERNEL_STORAGE;
}
