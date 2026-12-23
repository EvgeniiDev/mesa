# Chooses the dEQP-GLES cases for mesa#4069 and cuts them into parts.   deqp-lists.py MUSTPASS_FOLDER OUT_FOLDER
# Every case of the groups where depth, discard, coverage, memory writes from fragment shaders or queries matter, and every fifth
# of all others. Shuffled with a fixed seed, so each part is a fair sample of the whole and a run may stop after any of them.
import os, random, re, sys

FULL = {
    'gles2': r'(fragment_ops\.(depth_stencil|depth|stencil|scissor|interaction|random)|shaders\.(discard|builtin_variable|invariance)|fbo|clipping|clip_control'
             r'|depth_range|depth_stencil_clear|polygon_offset|color_clear|multisample|multisampled_render_to_texture|rasterization|light_amount|draw|read_pixels)\.',
    'gles3': r'(fragment_ops\.(depth_stencil|depth|stencil|scissor|interaction|random)|shaders\.(discard|builtin_variable|fragdepth|invariance)|fbo|fragment_out|clipping'
             r'|depth_stencil_clear|polygon_offset|color_clear|multisample|rasterization|rasterizer_discard|occlusion_query|draw|draw_buffers_indexed|instanced|read_pixels)\.',
    'gles31': r'(image_load_store|atomic_counter|shaders\.(sample_variables|multisample_interpolation|helper_invocation|framebuffer_fetch)|sample_shading|stencil_texturing'
              r'|multisample|draw_indirect|fbo|geometry_shading|tessellation|tessellation_geometry_interaction|primitive_bounding_box|blend_equation_advanced'
              r'|synchronization|srgb_texture_decode|texture\.multisample)\.',
}
LEAVE_OUT = r'functional\.flush_finish\.'   # these measure time, so they fail by chance beside other work
EVERY, PART = 5, 2000

src, out = sys.argv[1:]
cases, counts = [], {}
for suite, full in FULL.items():
    names = [l.strip() for l in open(f'{src}/{suite}-main.txt') if l.strip()]
    assert len(names) == len(set(names))
    names = [n for n in names if not re.search(LEAVE_OUT, n)]
    want = re.compile(r'^dEQP-GLES\d+\.functional\.' + full)
    all_of = [n for n in names if want.match(n)]
    others = [n for n in names if not want.match(n)]
    some = others[::EVERY]
    counts[suite] = (len(all_of), len(some), len(others))
    cases += [(suite, n) for n in all_of + some]
random.Random(4069).shuffle(cases)
parts = max(1, round(len(cases) / PART))
os.makedirs(out)
for p in range(parts):
    d = f'{out}/{p + 1:02}'
    os.mkdir(d)
    for suite in FULL:
        with open(f'{d}/{suite}.txt', 'w') as f:
            f.writelines(n + '\n' for s, n in cases[p::parts] if s == suite)
for suite, (a, b, c) in counts.items():
    print(f'{suite}: all {a} cases of the chosen groups, and {b} of the {c} others')
print(f'{len(cases)} cases in {parts} parts')
