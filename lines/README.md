# Lines, wireframes and sample masks on M1 to M6

Checks four changes for Mesa pixel by pixel, and measures what the first one costs:

- [mesa#4082](https://github.com/aurora-silicon/mesa/pull/4082), `@H4082@`: with `GL_MULTISAMPLE` off, a multisampled image gets the same picture as one with a single sample.
- [mesa#4132](https://github.com/aurora-silicon/mesa/pull/4132), `@H4132@`: M5 and M6 draw triangles as lines and points (`glPolygonMode`), and on all chips the corners are as big as `glPointSize` says. On an M3 Pro they were as big as `glLineWidth` says.
- [mesa#4142](https://github.com/aurora-silicon/mesa/pull/4142), `@H4142@`: in Vulkan on M6, the edges of triangles are as wide as `lineWidth` says. Before, they were always 1 pixel wide.
- [mesa#4101](https://github.com/aurora-silicon/mesa/pull/4101), `@H4101@`: tells the compiler that the sample mask and the sample positions are the same for a whole draw. No picture may change.

## Run it

    ./run.sh

Takes about four minutes. No root, no window, no sound. It installs and changes nothing, and writes only to `result/`. Please run nothing else beside it, or the times are wrong.

**Needs:** 64-bit Arm Linux with the Aurora GPU driver in the kernel, glibc @GLIBC@ or newer, `libEGL.so.1` and, for mesa#4101 and the times, `libOpenGL.so.0` (both libglvnd). It brings its own Mesa.

**A GPU fault is unlikely, but possible.** What is new for the hardware:

- **All chips:** the bit "Primitive MSAA" for ordinary triangles, wide lines and points in multisampled images. The Vulkan driver uses it only for thin lines and conservative rasterization.
- **All chips:** corners of triangles in another size than 1 pixel. The driver puts the size into the field for the line width.
- **M5:** OpenGL draws triangles as lines and points for the first time. Vulkan already sends the same field. New altogether: such edges and corners from a geometry shader.
- **M6:** the same, and edges wider than one pixel, in OpenGL and Vulkan. No driver has sent that there yet.

Please save your work first. The script stops at the first GPU event in the kernel log, and at the first program that hangs, crashes, loses the GPU or ends with any other error. No other driver is started then. Please don't repeat it. The result is useful as it is.

If nothing new appears for a minute, please restart the Mac and tell us the last lines of `result/log.txt`.

If your user can't read the kernel log, the script says so. Then please look for GPU faults yourself afterwards: `sudo journalctl -k -b`

## What comes out

    mesa#4082 GL_MULTISAMPLE off   right of 42: before ??, moved ??, after 42
    mesa#4132 edges and corners    right of 51: before ??,           after 51
    mesa#4142 wide edges, Vulkan   right of 12: before ??,           after 12
    mesa#4101 gl_SampleMaskIn     same as before: 108 of 108 pictures.  Checks: ...
    (a table with times)
    END: everything is right

- **before:** Mesa without the changes. For mesa#4132 we expect 0 on M5 and M6, and 39 on the others: corners have the wrong size there. For mesa#4142 we expect 2 on M6 and 12 on the others.
- **moved:** mesa#4082 as it was at first. It moved all samples to the centre of the pixel, and each switch of `GL_MULTISAMPLE` started a new render pass. It should be right too, but slow: about 0.014 ms for each switch on an M5 Pro.
- **after:** mesa#4082 as it is now, with a bit for each draw and no new pass. `42`, `51` and `12` are the forecast for every Mac. Lines that start with `WRONG` name what isn't right.
- **mesa#4101** is compared alone: `before` against `uniform`. The program draws with shaders that read `gl_SampleMaskIn` or `gl_SamplePosition`, with 1, 2 and 4 samples and six sample masks, five of them not all ones. After "Checks" is what the program finds by itself with each driver. Both must say PASS. If a picture differs, both versions are in `pictures/`.
- **mesa#4142** compares edges only with lines. If both had the same wrong width, the program would call that right. So please look at the numbers for lines in `cases.txt` too. With the software renderer, in the order of the cases, they are 1076, 2143, 3215, 5311, 8896 and 3721 pixels with one sample, and 1868, 2925, 3989, 6089, 9660 and 4502 with four. A Mac may differ a little, but they must grow in about this way.
- **The times** are for one frame of 1920x1080 with 2 or 4 samples. `paint` is a window full of widgets with two switches for each, `each` is shapes with outlines. **The question is whether "after" costs the same as "before".** If a driver draws the widgets wrong, the script says that its times mean nothing.

**Open questions that the pictures answer:** which samples get which depth where two sloped triangles cross (`crossing`), and whether thin lines have exactly the same pixels as in an image with one sample (`lines, off`: "at the ends of lines"). OpenGL allows both ways, so neither counts as wrong.

**Please send back the whole folder `result/`.** `RESULT.txt`, `log.txt`, `cases.txt`, `masks-*.txt` and `times/` hold the kernel version, the name of the GPU, the Mesa version, the results and, if it stopped, the kernel's lines about the GPU. If something is wrong with "after" or mesa#4101, `pictures/` holds what was drawn: only the test's own triangles, lines and points. The names of the computer and the user, addresses and serial numbers are taken out.

Exit status: 0 everything is right, 1 something is wrong, 2 stopped early, 3 not everything was tested, 4 couldn't start.

## What is in it

- `before/`: Mesa from the branch `aurora-wip`, `@BEFORE@`
- `moved/`: the same with mesa#4082 as of `@H4082OLD@` and mesa#4132, `@MOVED@`
- `after/`: `aurora-wip` of the evening of 2026-12-23, `@WIP@`, with mesa#4082, mesa#4132 and mesa#4142 as named at the top, `@AFTER@`. That `aurora-wip` is newer than the one in `before/`: it already has mesa#4101 and seven other merged changes, mostly for Vulkan, but two of them in the shader compiler. So a small difference in the times needn't come from the changes tested here. `after/` also has the repair for RGB32 textures from a buffer object ([mesa#4144](https://github.com/aurora-silicon/mesa/issues/4144)), which this kit doesn't test.
- `uniform/`: `before` with only mesa#4101, `@UNIFORM@`
- `lib/`: the libraries that Mesa needs and the Vulkan loader, from Fedora 44
- `multisample-off`, `polygon-mode`: the test programs from mesa#4082 and mesa#4132. `wide-edges`: the pictures for mesa#4142. `sample-mask-in`: the pictures for mesa#4101. `glmsswitch`, `glmspaint`: the times. Sources: `src/`. The OpenGL programs are built with `cc -include lost.h`, so that they notice a lost GPU context

Built on GitHub: @RUN@ (`after`: @OLDRUN4@, `moved`: @OLDRUN@, `uniform`: @OLDRUN2@, `before`: @OLDRUN3@)
