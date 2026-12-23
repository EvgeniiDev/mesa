#version 450
layout(location = 0) Q out vec4 c;
void main()
{
   gl_Position = vec4(-0.5 + 0.5 * gl_VertexIndex, 0.25, 0.5, 1);
   gl_PointSize = 16;
   c = vec4(1, 1, 0.25 * (gl_VertexIndex + 1), 1);
}
