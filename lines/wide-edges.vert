#version 450
const vec2 corners[9] = vec2[](
   vec2(-0.91, -0.83), vec2(0.13, -0.71), vec2(-0.52, 0.17),
   vec2(0.21, 0.07), vec2(0.87, -0.31), vec2(0.73, 0.89),
   vec2(-0.83, 0.33), vec2(-0.61, 0.91), vec2(0.07, 0.61));
void main()
{
   int i = gl_VertexIndex;
   if (i >= 100) {   /* the same edges as lines, two vertices for each */
      i -= 100;
      const int edge = i / 2;
      i = (i & 1) == 0 ? edge : edge % 3 == 2 ? edge - 2 : edge + 1;
   }
   gl_Position = vec4(corners[i], 0.5, 1);
}
