# OpenGL in multisampled images on M6

Checks three changes to Mesa on a Mac with M6:

- [mesa#4082](https://github.com/aurora-silicon/mesa/pull/4082), `@H4082@`: drawing with `GL_MULTISAMPLE` off
- [mesa#4083](https://github.com/aurora-silicon/mesa/pull/4083), `@H4083@`: `discard` and `glBitmap`
- [mesa#4093](https://github.com/aurora-silicon/mesa/pull/4093), `@H4093@`: points and lines

## Run it

    ./run.sh

Takes about two minutes. No root, no window, no sound. It installs and changes nothing, and writes only to `result/`.

**Needs:** 64-bit Arm Linux on an M6 with the Aurora GPU driver in the kernel, glibc @GLIBC@ or newer, and `libEGL.so.1` (libglvnd). It brings its own Mesa.

**A GPU fault is possible.** The changed driver sends draws to the GPU that the old one left out, above all with `discard`. Nobody has run them on an M6 yet. Please save your work first. The `discard` draws come last, those with a loop at the very end. Each case runs on its own, and the script stops at the first GPU event in the kernel log and at the first case that hangs. Please don't repeat it then. The result is useful as it is.

If nothing new appears for a minute, please restart the Mac and tell us the last lines of `result/log.txt`.

If your user can't read the kernel log, the script says so. Then please look for GPU faults yourself afterwards: `sudo journalctl -k -b`

## What comes out

At the end there is one line for each change:

    mesa#4082 GL_MULTISAMPLE off          before   ? of  20 right, with the changes  20 of  20
    mesa#4083 discard and glBitmap        before   ? of  18 right, with the changes  18 of  18
    mesa#4093 points and lines            before   ? of 102 right, with the changes 102 of 102
    END: everything is right with the changes

Lines that start with `WRONG` name what isn't right. A low number under "before" is expected: the old driver leaves these draws out.

**Please send back** `result/RESULT.txt`, and `result/log.txt` too if something is wrong or it stopped. They hold the kernel version, the name of the GPU, the Mesa version, the results and, if it stopped, the kernel's lines about the GPU. Nothing else about your machine.

Exit status: 0 everything is right, 1 something is wrong, 2 stopped early, 4 couldn't start.

## What is in it

- `before/`: Mesa from the branch `aurora-wip`, `@BEFORE@`
- `after/`: the same with the three changes, `@AFTER@`
- `lib/`: the libraries that Mesa needs, from Fedora 44
- `multisample-off`, `multisample-primitives`: the test programs from the changes, with a few `discard` cases added. Sources: `src/`

Drivers and programs built on GitHub: @RUN@
