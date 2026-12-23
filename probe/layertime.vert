#version 450
#extension GL_ARB_shader_viewport_layer_array : require
/* One instance for each layer. Triangle 0 covers half of the first 64x64 pixels;
 * the others are small, lie in the same corner and are farther away. */
layout(push_constant) uniform constants { vec2 size; } c;
void main()
{
   const uint t = uint(gl_VertexIndex) / 3u, v = uint(gl_VertexIndex) % 3u;
   const vec2 corner = vec2(v == 1u, v == 2u);
   vec2 p = corner * 64.0;
   if (t > 0u)
      p = vec2(t % 64u, (t / 64u) % 64u) + corner * 0.75;
   gl_Position = vec4(p / c.size * 2.0 - 1.0, t > 0u ? 0.75 : 0.5, 1.0);
   gl_Layer = gl_InstanceIndex;
}
