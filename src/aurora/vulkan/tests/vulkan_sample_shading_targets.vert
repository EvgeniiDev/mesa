#version 450
/* A triangle over the whole target, with two varyings. */
layout(location = 0) out vec4 a;
layout(location = 1) out vec2 b;
void main()
{
   vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
   gl_Position = vec4(p * 2.0 - 1.0, 0.5, 1.0);
   a = vec4(p, 1.0 - p);
   b = p.yx;
}
