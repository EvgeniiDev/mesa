/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Syncobj helpers calling libdrm drmSyncobj* directly when HAVE_LIBDRM is
 * available (preserving upstream Linux behavior and --wrap=drmSyncobj* unit
 * tests) and dispatching through dev->vk.sync on non-DRM backends (Windows
 * D3DKMT / NT / G18).
 */

#pragma once

#include "hk_device.h"

#ifdef HAVE_LIBDRM
#include <xf86drm.h>
#endif

static inline int
hk_syncobj_create(struct hk_device *dev, uint32_t flags, uint32_t *handle)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjCreate(dev->dev.fd, flags, handle);
#else
   if (dev->vk.sync)
      return dev->vk.sync->create(dev->vk.sync, flags, handle);
   return -1;
#endif
}

static inline int
hk_syncobj_destroy(struct hk_device *dev, uint32_t handle)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjDestroy(dev->dev.fd, handle);
#else
   if (dev->vk.sync)
      return dev->vk.sync->destroy(dev->vk.sync, handle);
   return -1;
#endif
}

static inline int
hk_syncobj_export_sync_file(struct hk_device *dev, uint32_t handle,
                            int *out_sync_file_fd)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjExportSyncFile(dev->dev.fd, handle, out_sync_file_fd);
#else
   if (dev->vk.sync)
      return dev->vk.sync->export_sync_file(dev->vk.sync, handle,
                                            out_sync_file_fd);
   return -1;
#endif
}

static inline int
hk_syncobj_wait(struct hk_device *dev, uint32_t *handles, unsigned num_handles,
                int64_t timeout_nsec, unsigned flags, uint32_t *first_signaled)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjWait(dev->dev.fd, handles, num_handles, timeout_nsec, flags,
                         first_signaled);
#else
   if (dev->vk.sync)
      return dev->vk.sync->wait(dev->vk.sync, handles, num_handles,
                                timeout_nsec, flags, first_signaled);
   return -1;
#endif
}

static inline int
hk_syncobj_signal(struct hk_device *dev, const uint32_t *handles,
                  uint32_t handle_count)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjSignal(dev->dev.fd, handles, handle_count);
#else
   if (dev->vk.sync)
      return dev->vk.sync->signal(dev->vk.sync, handles, handle_count);
   return -1;
#endif
}

static inline int
hk_syncobj_timeline_signal(struct hk_device *dev, const uint32_t *handles,
                           uint64_t *points, uint32_t handle_count)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjTimelineSignal(dev->dev.fd, handles, points, handle_count);
#else
   if (dev->vk.sync)
      return dev->vk.sync->timeline_signal(dev->vk.sync, handles, points,
                                           handle_count);
   return -1;
#endif
}

static inline int
hk_syncobj_timeline_wait(struct hk_device *dev, uint32_t *handles,
                         uint64_t *points, unsigned num_handles,
                         int64_t timeout_nsec, unsigned flags,
                         uint32_t *first_signaled)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjTimelineWait(dev->dev.fd, handles, points, num_handles,
                                 timeout_nsec, flags, first_signaled);
#else
   if (dev->vk.sync)
      return dev->vk.sync->timeline_wait(dev->vk.sync, handles, points,
                                         num_handles, timeout_nsec, flags,
                                         first_signaled);
   return -1;
#endif
}

static inline int
hk_syncobj_query(struct hk_device *dev, uint32_t *handles, uint64_t *points,
                 uint32_t handle_count, uint32_t flags)
{
#ifdef HAVE_LIBDRM
   if (flags == 0)
      return drmSyncobjQuery(dev->dev.fd, handles, points, handle_count);
   return drmSyncobjQuery2(dev->dev.fd, handles, points, handle_count, flags);
#else
   if (dev->vk.sync)
      return dev->vk.sync->query(dev->vk.sync, handles, points, handle_count,
                                 flags);
   return -1;
#endif
}

static inline int
hk_syncobj_transfer(struct hk_device *dev, uint32_t dst_handle,
                    uint64_t dst_point, uint32_t src_handle, uint64_t src_point,
                    uint32_t flags)
{
#ifdef HAVE_LIBDRM
   return drmSyncobjTransfer(dev->dev.fd, dst_handle, dst_point, src_handle,
                             src_point, flags);
#else
   if (dev->vk.sync)
      return dev->vk.sync->transfer(dev->vk.sync, dst_handle, dst_point,
                                    src_handle, src_point, flags);
   return -1;
#endif
}
