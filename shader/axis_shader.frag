#version 330 core

in vec3 b_color;

out vec4 FragColor;

void main() {
    FragColor = vec4(b_color, 0.5);
}
