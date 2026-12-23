Points that read gl_PointCoord, on M5 (runs on M6 too). About a minute: ./run.sh

Each case draws three points of 16 x 16 pixels into an offscreen image and checks every pixel.

before/  Mesa aurora-wip @BEFORE@
after/   the same with three fixes, @AFTER@:
         mesa#4106  shaders that read only gl_PointCoord.y (OpenGL and Vulkan)
         mesa#4107  OpenGL on M5 drops points that read gl_PointCoord and another input
         mesa#4109  OpenGL on M5 and M6: gl_PointCoord.y is upside down in offscreen images
lib/     the libraries that Mesa needs, from Fedora 44 (glibc @GLIBC@ or newer)
gl, vk   the test programs. Sources: src/

What to expect on M5:
  Vulkan                      before 6 of 8 (the two with .y alone fail), after 8
  OpenGL, lower left origin   before 2 of 11, after 11
  OpenGL, default origin      before 1 of 11, after 11

A GPU fault is possible in the last group: "after" then writes a value into the draw record that is known from M1 to M4,
but that no M5 or M6 has seen. The groups run in the order of the risk. The script stops at the first GPU event and at the
first hang. Please don't repeat it then. The result is useful as it is.

Please send back out-point/ (RESULT, log.txt).
Built on GitHub: @RUN@
