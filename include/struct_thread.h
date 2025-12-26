#ifndef STRUCT_THREAD_H__
#define STRUCT_THREAD_H__

#include <opengl/mesh.h> // OpenGL Engine, mesh-base class
#include <opengl/model.h> // OpenGL Engine, draw 3D model
#include <opengl/shader.h> // OpenGL Engine, shader maneger
#include <opengl/texture2D.h> // OpenGL Engine, texture manager
#include <opengl/mesh_quad.h> // OpenGL Engine, draw screen quad
#include <opengl/mesh_axis.h> // OpenGL Engine, draw axis
#include <opengl/target_camera.h> // OpenGL Engine, target camera
#include <cuda.h>	// cuda opengl interop
#include <cuda_gl_interop.h> // cuda opengl interop
#include<stdio.h>

struct FrameBuffer_str{
	FrameBuffer_str(void);
	~FrameBuffer_str(void);

	GLuint fbo;
	cudaGraphicsResource_t resource;
	float* depth;
	glm::mat4 view;
	glm::mat4 projection;
	Shader drawer;
};

FrameBuffer_str::FrameBuffer_str(){  
	fbo;
	resource=nullptr;
	depth=nullptr;
	view=glm::mat4(1.0f);
	projection==glm::mat4(1.0f);
	drawer;
}


FrameBuffer_str::~FrameBuffer_str()
{
}
#endif

