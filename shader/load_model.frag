#version 330 core
layout (location = 0) out vec4 color0;
layout (location = 1) out float color1;

void main()
{
    color0 = vec4(0.0f, 0.5f, 0.2f, 1.0f);
    color1 = gl_FragCoord.z;
}
