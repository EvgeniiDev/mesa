#version 450
// The shaders of vk-draw-state.c. shaders.sh compiles each with a define of its own.
#if defined(VERT) || defined(VERT_SIZE)
layout(push_constant) uniform Push { float shift; };
layout(location = 0) out float v;
// In pixels of a picture of 128 x 64, and the depth. 0.5 is what the depth buffer has.
const vec3 at[] = vec3[](
   // 0: two triangles, the first one a little behind the depth buffer
   vec3(6.3, 6.3, 0.501), vec3(28.3, 6.3, 0.501), vec3(6.3, 28.3, 0.501),
   vec3(34.3, 34.3, 0.25), vec3(56.3, 34.3, 0.25), vec3(34.3, 56.3, 0.25),
   // 6: a triangle for the corners
   vec3(12.5, 12.5, 0.25), vec3(44.5, 12.5, 0.25), vec3(12.5, 44.5, 0.25),
   // 9: two lines
   vec3(72.0, 16.0, 0.25), vec3(120.0, 16.0, 0.25),
   vec3(72.0, 48.0, 0.25), vec3(120.0, 48.0, 0.25));

void main()
{
   vec3 p = at[gl_VertexIndex];
   gl_Position = vec4((p.x + shift) / 64.0 - 1.0, p.y / 32.0 - 1.0, p.z, 1.0);
   v = float(gl_VertexIndex) * 0.2;
#ifdef VERT_SIZE
   gl_PointSize = 9.0;
#endif
}
#endif

#if defined(TO_LINES) || defined(TO_POINTS)
layout(triangles) in;
#ifdef TO_LINES
layout(line_strip, max_vertices = 3) out;
#else
layout(points, max_vertices = 3) out;
#endif
layout(location = 0) in float v[];
layout(location = 0) out float o;

void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      o = v[i];
#ifdef TO_POINTS
      gl_PointSize = 4.0;
#endif
      EmitVertex();
   }
}
#endif

#ifdef TESC
layout(vertices = 3) out;
layout(location = 0) in float v[];
layout(location = 0) out float w[];

// Nothing is divided: a triangle stays one triangle, and as points it is its three corners.
void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   w[gl_InvocationID] = v[gl_InvocationID];
   gl_TessLevelOuter = float[](1.0, 1.0, 1.0, 1.0);
   gl_TessLevelInner = float[](1.0, 1.0);
}
#endif

#ifdef TESE
layout(TESE) in;
layout(location = 0) in float w[];
layout(location = 0) out float o;

void main()
{
#ifdef ISOLINES
   // The upper edge of the triangle
   vec3 c = vec3(1.0 - gl_TessCoord.x, gl_TessCoord.x, 0.0);
#else
   vec3 c = gl_TessCoord;
   gl_PointSize = 4.0;
#endif
   gl_Position = c.x * gl_in[0].gl_Position + c.y * gl_in[1].gl_Position + c.z * gl_in[2].gl_Position;
   o = c.x * w[0] + c.y * w[1] + c.z * w[2];
}
#endif

#ifdef FRAG
layout(location = 0) in float v;
layout(location = 0) out vec4 color;

void main()
{
   // Drawn at all, how fast v changes, and where in the point
   color = vec4(1.0, clamp(0.5 + 2.0 * dFdx(v), 0.0, 1.0), gl_PointCoord);
}
#endif
