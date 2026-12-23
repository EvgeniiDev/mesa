/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * iSim's compiler worker reads the driver's accept text and refuses, by name,
 * every shader that needs a form the text doesn't hold. The code for a form
 * can be there and its name lost, in a merge for example: then nothing fails
 * but the apps that use it. So the names the worker asks for stand here again.
 */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "util/macros.h"

const char *isim_recipe_accept(void);

/* What the worker looks for, and the runtime (TDA), in the order of the
 * driver's text. A form that the driver gains or loses is added or removed here
 * as well.
 * Not here, as the worker also asks for them but does without: MSH2 (it
 * rewrites mesh functions that cull single primitives), TG1 and TG2 (test
 * drivers only, TC took their place). */
static const char *const names[] = {
   /* containers, and the tags of ISR2's records */
   "ISR1", "ISR2", "01", "03", "10", "11", "12", "13", "14", "15", "20", "21",
   "30", "31", "32", "38", "39",
   /* render, tile, mesh and object functions */
   "L2", "FZ", "FW", "FD", "RC", "UL", "LD", "VA", "PO", "SW", "TA", "MCP",
   "TQ", "IH", "TC", "TR", "IB", "IBC", "OT1", "TQ3", "BC", "VW", "OE", "IMT",
   "OBS", "OGS", "MZ", "MPS", "MCD", "MLV", "MP512", "MC5", "PC1", "FTZ",
   "CSP", "TMS", "TLA", "CO", "TM1", "TDA",
   /* kernels */
   "ISC1", "CH", "CB", "CS", "CA", "CR", "RT", "CF", "CI", "CU", "CT", "TS",
   "CL", "BW", "T1", "LS", "HD", "CP", "RI92", "RQ3", "IF3", "IB3", "IF3H",
   "IB3G",
};

int
main(void)
{
   char text[1024];
   bool found[ARRAY_SIZE(names)] = {false};
   unsigned wrong = 0;

   if (snprintf(text, sizeof(text), "%s", isim_recipe_accept()) >=
       (int)sizeof(text)) {
      fprintf(stderr, "the accept text is too long for this test\n");
      return 1;
   }

   for (char *save, *w = strtok_r(text, " ", &save); w;
        w = strtok_r(NULL, " ", &save)) {
      unsigned i = 0;
      while (i < ARRAY_SIZE(names) && strcmp(w, names[i]))
         ++i;
      if (i == ARRAY_SIZE(names) || found[i]) {
         fprintf(stderr, "%s: %s\n", w,
                 i == ARRAY_SIZE(names) ? "in the driver's text, not in this test"
                                        : "twice in the driver's text");
         ++wrong;
      } else {
         found[i] = true;
      }
   }
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      if (!found[i]) {
         fprintf(stderr, "%s: the worker asks for it, the driver doesn't name it\n",
                 names[i]);
         ++wrong;
      }
   }
   if (!wrong)
      printf("hk_isim_accept: %u names\n", (unsigned)ARRAY_SIZE(names));
   return wrong != 0;
}
