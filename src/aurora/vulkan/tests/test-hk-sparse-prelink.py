# SPDX-License-Identifier: MIT
"""Keep the sparse-residency marker test isolated from the user's cache."""

import os
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as directory:
    env = dict(os.environ, MESA_SHADER_CACHE_DIR=directory,
               MESA_SHADER_CACHE_DISABLE="false",
               MESA_DISK_CACHE_COMBINE_RW_WITH_RO_FOZ="false")
    subprocess.run([sys.argv[1], "prelink"], env=env, check=True)
