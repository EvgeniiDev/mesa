OpenGL textures from a buffer object on M5 (mesa#4144): dEQP cases with two drivers. Test kit, no release.
  old/   aurora-wip @BEFORE@
  new/   @AFTER@: the same with the repair for RGB32 textures (@RGB32@), mesa#4082 and mesa#4132. The same builds as "before" and "after" of gl-lines-kit.
  deqp-runner, modules/   dEQP-GLES 3.2.14.1 and deqp-runner 0.24.0, taken unchanged (only stripped) from Mesa's own test image:
         registry.freedesktop.org/mesa/mesa/debian/arm64_test-gl@sha256:a6d9eb27c31c605a92fa216bf8b9d7e73f7c9c9ee3f29674123a1b86bc5bbea7
  lib/   libraries that the drivers and dEQP need, from Fedora 44
  parts/ all @COUNT@ cases of the official must-pass lists that fill a texture from a buffer object (texture.specification.*pbo) or read a
         buffer as a texture (texture.texture_buffer)

Nothing is installed or changed on the Mac. Run as an ordinary user that can read the kernel log. No root, window or sound.

  ./run.sh both 5      both drivers, one after the other. I expect less than a minute.

The script is the one of the earlier dEQP kit. SIGTERM ends it within two seconds. It stops by itself, with a STOPPED line, at the first GPU event in
the kernel log, at the first case that hangs for 60 seconds, and when nothing has come out for two minutes. Please don't repeat it then.
Cases with different results run three more times alone with both drivers.

Expected on M5: lines "differs: ... rgb32... old Fail, new Pass", at least the 8 cases of mesa#4144, and at the end "0 of them got worse".
"new" should have no failing rgb32 case left. On other chips nothing should differ. Failures that both drivers have are listed in out-deqp/ too.
Please bring back out-deqp/.
Exit: 0 all done, nothing worse; 1 something got worse; 2 STOPPED; 3 not finished; 4 couldn't start.
Built on GitHub: @RUN@
