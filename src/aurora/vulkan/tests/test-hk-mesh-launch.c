/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Which mesh grids go out as one launch (hk_mesh_launch_fits()): Borealis'
 * own mesh programs at HK_MESH_LAUNCH_WGS, an imported mesh program's draw at
 * HK_MESH_ONE_LAUNCH_WGS. Also what a software task draw's launches hold.
 */

#include <stdio.h>
#include <stdlib.h>

#include "hk_nir_lower_mesh.h"

static int failures;

static void
check(uint32_t x, uint32_t y, uint32_t z, uint32_t limit, bool want)
{
   const bool got = hk_mesh_launch_fits(x, y, z, limit);
   if (got != want) {
      fprintf(stderr, "(%u, %u, %u) at %u: fits %d, want %d\n", x, y, z,
              limit, got, want);
      failures++;
   }
}

static void
check_tasks(uint32_t max_children, uint32_t tasks, uint32_t want)
{
   const uint32_t got = hk_task_launched(max_children, tasks);
   if (got != want) {
      fprintf(stderr, "%u tasks of up to %u children: %u launched, want %u\n",
              tasks, max_children, got, want);
      failures++;
   }
}

int
main(void)
{
   const uint32_t own = HK_MESH_LAUNCH_WGS, one = HK_MESH_ONE_LAUNCH_WGS;

   /* A large Metal mesh grid: 64 x 8200 = 524,800 workgroups. Borealis' own
    * programs take it in rows; an imported program takes it in one launch. */
   check(64, 8200, 1, own, false);
   check(64, 8200, 1, one, true);

   /* Both limits, exactly. */
   check(own, 1, 1, own, true);
   check(own + 1, 1, 1, own, false);
   check(one, 1, 1, one, true);
   check(1024, 1024, 1, one, false); /* 2^20 */
   check(1, 1, one + 1, one, false);

   /* y is at most 65,535 whatever the count. */
   check(1, HK_MESH_LAUNCH_MAX_Y, 1, one, true);
   check(1, HK_MESH_LAUNCH_MAX_Y + 1, 1, one, false);
   check(1, HK_MESH_LAUNCH_MAX_Y + 1, 0, one, false);

   /* Products that wrap 32 or 64 bits never fit. */
   check(65536, 65536, 1, one, false);
   check(65535, 65535, 65535, one, false);
   check(0xffffffffu, 1, 0xffffffffu, one, false);
   check(0xffffffffu, 0xffff, 0xffffffffu, one, false);
   check(0x10000u, 1, 0x10000u, one, false);

   /* An empty grid fits: it launches nothing. */
   check(0, 1, 1, one, true);
   check(0, 0, 0, one, true);

   /* A launch of Borealis' own rows never holds more than one launch can. */
   if (HK_MESH_LAUNCH_WGS > HK_MESH_ONE_LAUNCH_WGS) {
      fprintf(stderr, "HK_MESH_LAUNCH_WGS is past one launch\n");
      failures++;
   }

   /* Every task has as many rows as the one with the most children needs. A
    * launch holds 524 rows of 1000 and 15 of 32768, a draw ten launches. */
   check_tasks(1000, 5240, 5240);
   check_tasks(1000, 5300, 5240);
   check_tasks(1, 5300, 5300);
   check_tasks(1, 1u << 22, 1u << 22);
   check_tasks(32768, 151, 150);
   check_tasks(32769, 76, 75);
   check_tasks(1048575, 4, 4);
   check_tasks(1048575, 5, 4);
   check_tasks(0xffffffffu, 1, 0);
   /* No task has children, so none are missing. */
   check_tasks(0, 1u << 22, 1u << 22);
   check_tasks(0, 0, 0);

   /* The entries of 65,535 tasks with 16 KiB of payload are 16 bytes each past
    * what a recording allocates; one task fewer than the limit fits. */
   if (hk_task_entries_in_pool(65535, 16400) ||
       !hk_task_entries_in_pool(65472, 16400) ||
       hk_task_entries_in_pool(1u << 22, 16400) ||
       !hk_task_entries_in_pool(1u << 22, 256) ||
       hk_task_entries_in_pool((1u << 22) + 1, 256)) {
      fprintf(stderr, "wrong limit of a recording's task entries\n");
      failures++;
   }

   if (failures)
      return EXIT_FAILURE;
   printf("hk_mesh_launch: ok\n");
   return EXIT_SUCCESS;
}
