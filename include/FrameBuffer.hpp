#ifndef FRAME_BUFFER_H
#define FRAME_BUFFER_H

#include <stdio.h>
#include <opengl/glfw_window.h> // glfw3 warpper
#include <opengl/mesh.h> // OpenGL Engine, mesh-base class
#include <opengl/model.h> // OpenGL Engine, draw 3D model
#include <opengl/shader.h> // OpenGL Engine, shader maneger
#include <opengl/texture2D.h> // OpenGL Engine, texture manager
#include <opengl/mesh_quad.h> // OpenGL Engine, draw screen quad
#include <opengl/mesh_axis.h> // OpenGL Engine, draw axis
#include <opengl/target_camera.h> // OpenGL Engine, target camera
#include "./Parameter.hpp"

class FrameBuffer{
    private:
        int level_number ;
        int gl_width ;
        int gl_height ;
        
        GLuint gl_color_texture ;
        GLuint gl_depth_texture ;
        GLuint fbo_depth_buffer ;
        GLuint fbo ; //frame buffer object.
        
        cudaGraphicsResource* gl_cuda_color_buffer_resource ;
        cudaGraphicsResource* gl_cuda_depth_buffer_resource ;
        
        Shader model_data_drawer;
         
    public:
        FrameBuffer(int level);
        void FrameBufferStartUp(glm::mat4 extrinsic_matrix);
        void FrameBufferRun(float* depth_image, glm::mat4 object_pose, glm::mat4 view_matrix, glm::mat4 projection_matrix, Model& model) ;
        void Unregister() ;
};

FrameBuffer::FrameBuffer(int level)
{
    level_number = level ;

    if(level_number == 0){
        gl_width = LEVEL0_WIDTH ;
        gl_height = LEVEL0_HEIGHT ;
    }
    if(level_number == 1){
        gl_width = LEVEL1_WIDTH ;
        gl_height = LEVEL1_HEIGHT ;
    }
    if(level_number == 2){
        gl_width = LEVEL2_WIDTH ;
        gl_height = LEVEL2_HEIGHT ;
    }

    gl_cuda_color_buffer_resource = nullptr ;
    gl_cuda_depth_buffer_resource = nullptr ;
}

void FrameBuffer::FrameBufferStartUp(glm::mat4 extrinsic_matrix)
{
    model_data_drawer.Generate((PROJECT_PATH + "/shader/load_model.vert"), (PROJECT_PATH + "/shader/load_model.frag"));
	
    // configour off-screen render frame buffer
	glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &gl_color_texture);
    glBindTexture(GL_TEXTURE_2D, gl_color_texture);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, gl_width, gl_height);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    
    glGenTextures(1, &gl_depth_texture);
    glBindTexture(GL_TEXTURE_2D, gl_depth_texture);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, gl_width, gl_height); // single channel float format for depth value
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glGenTextures(1, &fbo_depth_buffer);
    glBindTexture(GL_TEXTURE_2D, fbo_depth_buffer);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, gl_width, gl_height);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, gl_color_texture, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, gl_depth_texture, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, fbo_depth_buffer, 0);

    static const GLenum draw_buffers[] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
    glDrawBuffers(2, draw_buffers);

    cudaGraphicsGLRegisterImage(&gl_cuda_color_buffer_resource, gl_color_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&gl_cuda_depth_buffer_resource, gl_depth_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    
    model_data_drawer.use();
	model_data_drawer.setMat4("view", extrinsic_matrix);
	model_data_drawer.unuse();
}

void FrameBuffer::FrameBufferRun(float* depth_image, glm::mat4 object_pose, glm::mat4 view_matrix, glm::mat4 projection_matrix, Model& model){
	/// use level 1 framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			
    /// set render image size
    glViewport(0, 0, gl_width, gl_height);

    /// enable depth test(without this, we can't get depth value from openGL)
    glEnable(GL_DEPTH_TEST);

    /// render mode
    //glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    /// set our shader and drawer
    model_data_drawer.use();
    model_data_drawer.setMat4("view", view_matrix);
    model_data_drawer.setMat4("projection", projection_matrix);
    model_data_drawer.unuse();

	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); //init buffer
		
	/// render object 0
	model_data_drawer.use();
	model_data_drawer.setMat4("model", object_pose);
	model.Draw(); //draw object
	model_data_drawer.unuse();
	
	{
		// Get openGL depth buffer and map to cuda memory
		cudaArray_t Arr_depth;
		cudaGraphicsMapResources(1, &gl_cuda_depth_buffer_resource, 0);
		cudaGraphicsSubResourceGetMappedArray(&Arr_depth, gl_cuda_depth_buffer_resource, 0, 0);      
		cudaMemcpy2DFromArray(depth_image, gl_width * 4, Arr_depth, 0, 0, gl_width * 4, gl_width, cudaMemcpyDeviceToDevice); //project object to camera image
		cudaGraphicsUnmapResources(1, &gl_cuda_depth_buffer_resource, 0);
	}
}

void FrameBuffer::Unregister()
{
    cudaGraphicsUnregisterResource(gl_cuda_color_buffer_resource);
	cudaGraphicsUnregisterResource(gl_cuda_depth_buffer_resource);
	
} 

#endif