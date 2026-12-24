OpenGL textures from a buffer object on M5 (mesa#4144): dEQP cases with two drivers. Test kit, no release.
  old/   aurora-wip @BEFORE@
  new/   @AFTER@: the same with the repair for RGB32 textures (@RGB32@), mesa#4082 and mesa#4132. The same builds as "before" and "after" of gl-lines-kit.
  deqp-runner, modules/   dEQP-GLES 3.2.14.1 and deqp-runner 0.24.0, taken unchanged (only stripped) from Mesa's own test image:
         registry.freedesktop.org/mesa/mesa/debian/arm64_test-gl@sha256:a6d9eb27c31c605a92fa216bf8b9d7e73f7c9c9ee3f29674123a1b86bc5bbea7
  lib/   libraries that the drivers and dEQP need, from Fedora 44
  parts/ all @COUNT@ cases of the official must-pass lists that fill a texture from a buffer object (texture.specification.*pbo) or read a
         buffer as a texture (texture.texture_buffer)

Nothing is installed or changed on the Mac. Run as an ordinary user that can read the kernel log. No root, window or sound.

  ./run.sh both 5      first the repaired driver, then the old one. I expect a few minutes: cases that differ run again.

A GPU fault is unlikely, but possible: "old" reads up to 30 textures from a wrong address (a quarter of the right one). That is the bug.
With 8 of these cases and two drivers, an M5 Pro had no fault. "new" runs first, so if "old" causes one, the result that counts is there.

SIGTERM ends the script within two seconds. It stops by itself, with a STOPPED line and exit 2,
  - at the first GPU event in the kernel log, at the first case that hangs for 60 seconds, and when nothing has come out for two minutes
  - if a case crashes, if a case without RGB32 doesn't pass, or if the driver says that it lost the GPU, with either driver
Then nothing more is drawn: not the other driver, and not the cases again. Please don't repeat it.
Cases with different results run three more times alone with both drivers.

Expected on M5: lines "differs: ... rgb32... old Fail, new Pass", at least the 8 cases of mesa#4144, and at the end "0 of them got worse".
"new" should say "30 of 30 rgb32 cases pass". On other chips nothing should differ. Failures that both drivers have are listed in out-deqp/ too.
Please bring back out-deqp/.
Exit: 0 all done, nothing worse; 1 something got worse; 2 STOPPED; 3 not finished; 4 couldn't start.
Built on GitHub: @RUN@
