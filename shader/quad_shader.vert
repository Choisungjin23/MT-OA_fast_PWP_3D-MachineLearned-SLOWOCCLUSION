#version 410 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec2 aTexCoord;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

out vec2 TexCoord;

void main()
{
//gl_Position = vec4(aPos, 1.0); // see how we directly give a vec3 to vec4’s constructor
gl_Position = projection * view * model * vec4(aPos, 1.0);
TexCoord = aTexCoord;
}
