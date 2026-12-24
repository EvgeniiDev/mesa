# Vulkan state after a change, on M1 to M6

Checks two repairs for Mesa pixel by pixel:

- [mesa#4183](https://github.com/aurora-silicon/mesa/issues/4183): **M1 and M2** keep state of the draw before if only the geometry or tessellation shader changes. For example, triangles after lines lose their depth bias, so they can be missing. So far this was only seen on simulated chips. **Nobody has seen it on a Mac yet, and this is the question.**
- [mesa#4166](https://github.com/aurora-silicon/mesa/issues/4166), repaired by [mesa#4175](https://github.com/aurora-silicon/mesa/pull/4175): with `VK_POLYGON_MODE_POINT`, M1 to M5 draw corners of triangles as big as `lineWidth`. They must be 1 pixel.

## Run it

    ./run.sh

Takes a few seconds. No root, no window, no sound. It installs and changes nothing, and writes only to `result/`.

**Needs:** 64-bit Arm Linux with the Aurora GPU driver in the kernel and glibc @GLIBC@ or newer. It brings its own Mesa and also checks the installed one.

It only draws a few triangles, lines and points in ordinary ways, 47 pictures of 128 x 64 pixels for each driver. For the hardware, "after" does nothing new. "before" draws corners of triangles up to 16 pixels wide, as the driver did for every program until mesa#4175. The script still stops at the first GPU event in the kernel log, and also if the program hangs, crashes, loses the GPU, waits 10 seconds for a picture or ends with any other error after it began to draw. Then it doesn't start the next driver. If your user can't read the kernel log, the script says so.

## Or only the program, with your own Mesa

It is one C file. It needs a C compiler and the Vulkan headers (`vulkan-headers` or `libvulkan-dev`):

    cc -O2 -o vk-draw-state src/vk-draw-state.c -ldl -lm
    ./vk-draw-state                  # the installed driver
    ./vk-draw-state /path/to/mesa    # a build folder of Mesa, or the folder it was installed to

The last two lines are the results.

## What comes out

    before: GPU: Apple M1 ...
       mesa#4166 size of corners:      WRONG: corners are 1, 2, 5, 8, 16 pixels at line width 1, 2, 5, 8, 16; ...
       mesa#4183 state after a change: WRONG: ? of 24 pairs of draws are wrong; triangles after others lost ? of ? pixels
    after: GPU: Apple M1 ...
       mesa#4166 size of corners:      RIGHT: corners are 1, 1, 1, 1, 1 pixels ...
       mesa#4183 state after a change: RIGHT: 0 of 24 pairs of draws are wrong; ...
    installed: ...
    END: with "after" everything is right

What we expect:

| | mesa#4166 before | after | mesa#4183 before | after |
|---|---|---|---|---|
| M1, M2 | WRONG | RIGHT | **WRONG** | RIGHT |
| M3, M4, A18 Pro, M5 | WRONG | RIGHT | RIGHT | RIGHT |
| M6 | RIGHT | RIGHT | RIGHT | RIGHT |

If mesa#4183 is RIGHT with "before" on an M1 or M2, then the fault can't be seen this way. Please tell us that too.

**Please send back the folder `result/`.** `RESULT.txt` and `log.txt` hold the kernel version, the name of the GPU, the Mesa version, the results and, if it stopped, the kernel's lines about the GPU. The folders in it hold the pictures that are wrong. The names of the computer and the user, addresses and serial numbers are taken out.

Exit status: 0 "after" is right, 1 "after" is wrong, 2 stopped, 3 "before" or "after" could not be judged, 4 couldn't start.

## What is in it

- `before/`: the Vulkan driver from the branch `aurora-wip` just before mesa#4175, `@BEFORE@`
- `after/`: from `aurora-wip` of 2026-12-23, `@WIP@`, with the change for mesa#4183, `@AFTER@`
- `lib/`: the libraries that Mesa needs, from Fedora 44
- `vk-draw-state` and its source in `src/`

Built on GitHub: @BUILT@
Packed and checked there: @RUN@
