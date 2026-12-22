#version 450
/* Up to eight targets with a colour of their own for every sample. Only target
 * 3 reads the second varying and the texture. */
layout(constant_id = 0) const int TARGETS = 8;
layout(constant_id = 1) const bool KILL = false;
layout(constant_id = 2) const bool SAMPLED = false;
layout(push_constant) uniform Push { vec4 scale; } push;
layout(set = 0, binding = 0) uniform sampler2D image;
layout(location = 0) in vec4 a;
layout(location = 1) in vec2 b;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;
void main()
{
   vec4 v = a * push.scale + float(gl_SampleID);
   if (KILL && (int(gl_FragCoord.x) + gl_SampleID) % 3 == 0)
      discard;
   o0 = v;
   if (TARGETS > 1)
      o1 = v.yzwx;
   if (TARGETS > 2)
      o2 = v * v;
   if (TARGETS > 3)
      o3 = SAMPLED ? texture(image, b) : v * b.xyxy;
   if (TARGETS > 4)
      o4 = v + a;
   if (TARGETS > 5)
      o5 = v - a;
   if (TARGETS > 6)
      o6 = v.wzyx * a;
   if (TARGETS > 7)
      o7 = v * a;
#ifdef DEPTH
   gl_FragDepth = v.x * 0.125;
#endif
}
