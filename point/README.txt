Points that read gl_PointCoord. For M5, and also for M3, M4, A18 Pro and M6.

  ./run.sh        About a minute. Shaders that read gl_PointCoord: the fixes of mesa#4108 and mesa#4120.
  ./run.sh risk 4116
  ./run.sh risk 4120
  ./run.sh risk both
                  A few seconds each. ON M5 ONLY WITH A YES FOR EACH, in this order, as the last thing of the visit.

Each case draws three points of 16 x 16 pixels into an offscreen image and checks every pixel.

THE RISK: a GPU fault or a hang is possible with "./run.sh risk ...". As far as we know, no M5 has drawn these things:
  4116   The object type 2 in the draw record (mesa#4116). M1 to M4 know that value, and an M6 has drawn with it. No M5 has.
         aurora-wip writes it since December 23, 20:27 UTC, for the points of every OpenGL program that draws into an image.
  4120   Point sprites with GL_COORD_REPLACE (mesa#4120, not merged). gl_TexCoord then takes up to 4 components from the
         point coordinate. Until now M5 got at most 2. The object type is the old one here.
  both   The same sprites with the object type 2. Only if the other two were right, and only with a yes for both.
Each command draws only its own part. A plain ./run.sh draws none of them, never loads the driver with the object type 2,
and says at the end that they were left out.

before/  Mesa aurora-wip @BEFORE@
after/   the same with two fixes, @AFTER@:
         mesa#4108  shaders that read only gl_PointCoord.y (OpenGL and Vulkan, all chips)
         mesa#4120  OpenGL on M5 drops points that read gl_PointCoord and another input, and point sprites
origin/  a newer aurora-wip with the same two fixes, @ORIGIN@. New in it:
         mesa#4116  OpenGL on M5 and M6: gl_PointCoord.y is upside down in offscreen images
lib/     the libraries that Mesa needs, from Fedora 44 (glibc @GLIBC@ or newer)
gl, vk   the test programs. Sources: src/

Pictures that should be right. Nobody has run this on a Mac, so these numbers are a forecast:
                                        M5                                  M3, M4, A18 Pro
  Vulkan                                before 6 of 8, after 8              before 6 of 8, after 8
  OpenGL, lower left origin             before 2 of 8, after 8              before 6 of 8, after 8
  OpenGL, default origin                before 1 of 8 (1 upside down),      before 6 of 8, after 8
                                        after 1 of 8 (7 upside down)
  risk 4116: default origin             origin 8 of 8                       not needed
  risk 4120: sprites, lower left origin after 3 of 3                        not needed
  risk both: sprites, default origin    origin 3 of 3                       not needed

The script stops at the first GPU event in the kernel log and at the first hang. Please don't repeat it then: the result is
useful as it is. After a stop it refuses to start until the Mac has restarted.

Please send back out-point/ (RESULT, log.txt). They hold the kernel version, the GPU's name, the results and, if it stopped,
the kernel's lines about the GPU. The names of the computer and the user, addresses and serial numbers are taken out.
Built on GitHub: @RUN@
