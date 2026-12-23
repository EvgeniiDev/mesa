# OpenGL in multisampled images on M6, second run

The first run found two faults. Both should be right with this driver:

- [mesa#4093](https://github.com/aurora-silicon/mesa/pull/4093), `@H4093@`: `gl_PointCoord` was upside down. The repair is [mesa#4116](https://github.com/aurora-silicon/mesa/pull/4116), which is merged. 2 of 102 checks were wrong.
- [mesa#4082](https://github.com/aurora-silicon/mesa/pull/4082), `@H4082@`: lines with `GL_MULTISAMPLE` off missed 9 of 2652 pixels. 2 of 20 checks were wrong.

## Run it

    ./run.sh

Takes about a minute. No root, no window, no sound. It installs and changes nothing, and writes only to `result/`.

**Needs:** 64-bit Arm Linux on an M6 with the Aurora GPU driver in the kernel, glibc @GLIBC@ or newer, and `libEGL.so.1` (libglvnd). It brings its own Mesa.

**A GPU fault is unlikely, but possible.** The first run had none. Two things in the draws are new since then:

- One bit for lines, which tells the hardware to choose whole pixels. The Vulkan driver sets the same bit, but I know of no run of it on an M6.
- The value that turns `gl_PointCoord` around (mesa#4116). Its pull request reports 16 of 16 right on an M6, without a fault.

Please save your work first. The script stops at the first GPU event in the kernel log and at the first case that hangs. Please don't repeat it then. The result is useful as it is.

If nothing new appears for a minute, please restart the Mac and tell us the last lines of `result/log.txt`.

If your user can't read the kernel log, the script says so. Then please look for GPU faults yourself afterwards: `sudo journalctl -k -b`

## What comes out

    mesa#4082 GL_MULTISAMPLE off   first run 18/20,    now  22 of  22 right
    mesa#4093 points and lines     first run 100/102,  now 102 of 102 right
    END: everything is right

Lines that start with `WRONG` name what isn't right. New since the first run is a case with wide lines (2 checks).

`./run.sh edges` adds triangles drawn as lines. That is only for M1 to M4: OpenGL doesn't draw them on M6 yet ([mesa#4128](https://github.com/aurora-silicon/mesa/issues/4128)).

**Please send back** `result/RESULT.txt`, and `result/log.txt` too if something is wrong or it stopped. They hold the kernel version, the name of the GPU, the Mesa version, the results and, if it stopped, the kernel's lines about the GPU. The names of the computer and the user, addresses and serial numbers are taken out.

Exit status: 0 everything is right, 1 something is wrong, 2 stopped early, 4 couldn't start.

## What is in it

- `driver/`: Mesa from the branch `aurora-wip` with mesa#4082, mesa#4083 and mesa#4093, `@DRIVER@`
- `lib/`: the libraries that Mesa needs, from Fedora 44
- `multisample-off`, `multisample-primitives`: the test programs from the changes (mesa#4082 at `@TESTS@`). Sources: `src/`

Built on GitHub: the driver in @RUN@, the programs in @RUN2@
