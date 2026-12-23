# OpenGL lines and wireframes on M1 to M6

Checks two changes for Mesa, sample by sample:

- [mesa#4082](https://github.com/aurora-silicon/mesa/pull/4082), `@H4082@`: with `GL_MULTISAMPLE` off, a multisampled image gets the same picture as one with a single sample.
- [mesa#4132](https://github.com/aurora-silicon/mesa/pull/4132), `@H4132@`: M5 and M6 draw triangles as lines and points (`glPolygonMode`).

## Run it

    ./run.sh

Takes about two minutes. No root, no window, no sound. It installs and changes nothing, and writes only to `result/`.

**Needs:** 64-bit Arm Linux with the Aurora GPU driver in the kernel, glibc @GLIBC@ or newer, and `libEGL.so.1` (libglvnd). It brings its own Mesa.

**A GPU fault is unlikely, but possible.** What is new for the hardware:

- **M1 to M4:** nothing that we know of. They get the known draws with all samples in the centre of the pixel, as Vulkan already does it there.
- **M5:** OpenGL draws triangles as lines and points for the first time. Vulkan already sends the same field. New altogether: such edges from a geometry shader.
- **M6:** the same, and edges wider than one pixel. No driver has sent that there yet.

Please save your work first. The script stops at the first GPU event in the kernel log and at the first case that hangs. Please don't repeat it then. The result is useful as it is.

If nothing new appears for a minute, please restart the Mac and tell us the last lines of `result/log.txt`.

If your user can't read the kernel log, the script says so. Then please look for GPU faults yourself afterwards: `sudo journalctl -k -b`

## What comes out

    mesa#4082 GL_MULTISAMPLE off     right: before ?? of 30, after 30 of 30
    mesa#4132 triangles as lines     right: before ?? of 30, after 30 of 30
    END: everything is right

- **after** is the forecast for every Mac. Lines that start with `WRONG` name what isn't right.
- **before** is the Mesa without the changes. Nobody has counted it on a Mac. For mesa#4132 we expect 0 on M5 and M6, and 30 on M1 to M4.
- **An open question on M6:** whether lines 4 pixels wide are right (`wide lines, off`). They were in the last run, but that driver had one more bit for lines, which is gone now.

**Please send back the whole folder `result/`.** `RESULT.txt` and `log.txt` hold the kernel version, the name of the GPU, the Mesa version, the results and, if it stopped, the kernel's lines about the GPU. If something is wrong, `pictures/` holds what was drawn: only the test's own triangles, lines and points. The names of the computer and the user, addresses and serial numbers are taken out.

Exit status: 0 everything is right, 1 something is wrong, 2 stopped early, 4 couldn't start.

## What is in it

- `before/`: Mesa from the branch `aurora-wip`, `@BEFORE@`
- `after/`: the same with mesa#4082, mesa#4132 and mesa#4093 (points and lines in multisampled images on M6, needed to compare with), `@AFTER@`
- `lib/`: the libraries that Mesa needs, from Fedora 44
- `multisample-off`, `polygon-mode`: the test programs from the two changes. Sources: `src/`

Built on GitHub: @RUN@
