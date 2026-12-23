#version 450
#ifdef Q
layout(location = 0) Q in vec4 c;
#endif
layout(location = 0) out vec4 o;
void main() { o = BODY; }
