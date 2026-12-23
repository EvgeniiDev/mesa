   /* Probe only, never to be merged: print each background and end-of-tile program. */
   if (getenv("AURORA_PROBE_PROGRAMS")) {
      fprintf(stderr, "PROGRAM %s samples=%u sample_B=%u layered=%u size=%u main=%u@%u gprs=%u staging=%u ",
              shader->info.stage == MESA_SHADER_COMPUTE ? "eot" : "bg",
              tib ? tib->nr_samples : 0, tib ? tib->sample_size_B : 0,
              tib ? tib->layered : 0, PROBE_BIN binary_size, PROBE_BIN main_size,
              PROBE_BIN main_offset, PROBE_BIN nr_gprs, PROBE_BIN agx3_staging_halfs);
      for (unsigned i = 0; i < PROBE_BIN binary_size; i++)
         fprintf(stderr, "%02x", ((const uint8_t *)PROBE_BINARY)[i]);
      fprintf(stderr, "\n");
   }
