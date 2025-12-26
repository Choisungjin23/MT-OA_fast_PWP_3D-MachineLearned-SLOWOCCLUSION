//結果の可視化をおもに行うクラス。
#ifndef FRAME_BUFFER_MAIN_H
#define FRAME_BUFFER_MAIN_H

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

class FrameBufferMain{
    private:
        Shader screen_quad_drawer;
        Shader axis_drawer;
        mesh_axis original_axis;

        GLuint fbo_world_scene;
        GLuint world_scene_color_texture;
        GLuint world_scene_depth_texture;

        // Mesh for Visualize results
        mesh_quad left_quad;
        mesh_quad right_quad;
        mesh_quad center_quad;
        
        CTargetCamera openGL_target_camera_1;
        CTargetCamera openGL_target_camera_2;
        Texture2D overlay_camera_image_1;
        Texture2D overlay_camera_image_2;
        cudaGraphicsResource* cuda_overlay_camera_color_resource_1;
        cudaGraphicsResource* cuda_overlay_camera_color_resource_2;
        
        void FrameBufferStartUp();

    public:
        void Initialize();
        void DisplayResult(unsigned char* result_image_1, unsigned char* result_image_2, unsigned char* result_image_3);
        void Unregister();
};

void FrameBufferMain::Initialize()
{
    // Init shader
	screen_quad_drawer.Generate((PROJECT_PATH + "/shader/quad_shader.vert"), (PROJECT_PATH + "/shader/quad_shader.frag"));
	axis_drawer.Generate((PROJECT_PATH + "/shader/axis_shader.vert"), (PROJECT_PATH + "/shader/axis_shader.frag"));
	
	// Init camera
	//setup the camera position and target
	openGL_target_camera_1.SetPosition(glm::vec3(1.2,-2.2,-1.2)); //cam1 world coordinate
	openGL_target_camera_1.SetTarget(glm::vec3(0,0,0));
    openGL_target_camera_2.SetPosition(glm::vec3(1.2,-2.2,-1.2)); //cam1 world coordinate
	openGL_target_camera_2.SetTarget(glm::vec3(0,0,0));

    //also rotate the camera for proper orientation
	glm::vec3 look_1 =  glm::normalize(openGL_target_camera_1.GetTarget()-openGL_target_camera_1.GetPosition());
    glm::vec3 look_2 =  glm::normalize(openGL_target_camera_2.GetTarget()-openGL_target_camera_2.GetPosition());
	
	float yaw_1 = glm::degrees(float(atan2(look_1.z, look_1.x)+M_PI/2));
	float pitch_1 = glm::degrees(asin(look_1.y));
	auto rX_1 = yaw_1;
	auto rY_1 = pitch_1;
    float yaw_2 = glm::degrees(float(atan2(look_2.z, look_2.x)+M_PI/2));
	float pitch_2 = glm::degrees(asin(look_2.y));
	auto rX_2 = yaw_2;
	auto rY_2 = pitch_2;
	
	openGL_target_camera_1.Rotate(rX_1,rY_1,0);
	openGL_target_camera_2.Rotate(rX_2,rY_2,0);
	
	// Init texture
	overlay_camera_image_1.Generate(CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	overlay_camera_image_2.Generate(CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	
    // Framebuffer initial
	FrameBufferStartUp();
	
    // Register CUDA resource
    cudaGraphicsGLRegisterImage(&cuda_overlay_camera_color_resource_1, overlay_camera_image_1.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
    cudaGraphicsGLRegisterImage(&cuda_overlay_camera_color_resource_2, overlay_camera_image_2.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
	
	// Init aixs
	original_axis.Init();
	
	// Init quad coordinates
	// Init left and right eye quad mesh
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)CAMERA_IMAGE_HEIGHT)/((float)CAMERA_IMAGE_WIDTH);
	auto tan_window = ((float)GL_WINDOW_HEIGHT)/(((float)GL_WINDOW_WIDTH)/3.0f);
	
	auto h_scale = 1.0f;
	auto w_scale = 1.0f;
	
	if(tan_image >= tan_window){
		auto useful_image_width = (float)GL_WINDOW_HEIGHT / tan_image;
		w_scale = useful_image_width / (((float)GL_WINDOW_WIDTH)/3.0f);
	}else{
		auto useful_image_height = (float)GL_WINDOW_WIDTH / 3.0 * tan_image;
		h_scale = useful_image_height / ((float)GL_WINDOW_HEIGHT);
	}
	
	/* left screen vertices, index */
	const std::vector<float> left_eye_quad_vertices = {-1.0f * w_scale, -1.0f * h_scale, -0.0f, 0.0f, 1.0f, //left_bottom
												-1.0f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 -0.33f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 -0.33f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> left_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* center screen vertices, index */
	const std::vector<float> center_eye_quad_vertices = {-0.33f * w_scale, -1.0f * h_scale, -0.0f, 0.0f, 1.0f, //left_bottom
												-0.33f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 0.33f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 0.33f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> center_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* right screen vertices, index */
	const std::vector<float> right_eye_quad_vertices = {0.33f * w_scale, -1.0f * h_scale, 0.0f, 0.0f, 1.0f, //left_bottom
												0.33f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 1.0f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 1.0f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> right_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
																											
	
	left_quad.Init(left_eye_quad_vertices, left_eye_quad_index);
	center_quad.Init(center_eye_quad_vertices, center_eye_quad_index);
	right_quad.Init(right_eye_quad_vertices, right_eye_quad_index);
}

void FrameBufferMain::FrameBufferStartUp()
{
    // configour off-screen render frame buffer
	glGenFramebuffers(1, &fbo_world_scene); //generate frame buffer to fbo
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_world_scene); //bind

    glGenTextures(1, &world_scene_color_texture);
    glBindTexture(GL_TEXTURE_2D, world_scene_color_texture);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, LEVEL0_WIDTH, LEVEL0_HEIGHT);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glGenTextures(1, &world_scene_depth_texture);
    glBindTexture(GL_TEXTURE_2D, world_scene_depth_texture);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, LEVEL0_WIDTH, LEVEL0_HEIGHT);
    
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, world_scene_color_texture, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, world_scene_depth_texture, 0);

    static const GLenum draw_buffers[] = { GL_COLOR_ATTACHMENT0 };
    glDrawBuffers(1, draw_buffers);
}

void FrameBufferMain::DisplayResult(unsigned char* result_image_1, unsigned char* result_image_2, unsigned char* result_image_3)
{
    /////////////////////////////////////////
		//////// World Scene Frame Buffer ///////
		/////////////////////////////////////////
		
		glBindFramebuffer(GL_FRAMEBUFFER, fbo_world_scene);
		
		// modify view port
		glViewport(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		/// render original axis
		glLineWidth(4.5f);
		
		// update view matrix
		glm::mat4 gl_view_matrix = openGL_target_camera_1.GetViewMatrix();
		
		// render world axis
		axis_drawer.use();
		axis_drawer.setMat4("model", glm::mat4(1.0f));
		axis_drawer.setMat4("view", gl_view_matrix);
		original_axis.Draw();
		axis_drawer.unuse();
		
		
		/////////////////////////////////////////
		////////// Default Frame Buffer /////////
		/////////////////////////////////////////
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		// modify view port
		glViewport(0, 0, GL_WINDOW_WIDTH, GL_WINDOW_HEIGHT);
		
		// render
		glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// shader on (1)
		screen_quad_drawer.use();
		screen_quad_drawer.setMat4("projection", glm::mat4(1.0f));
		screen_quad_drawer.setMat4("view", glm::mat4(1.0f));
		static glm::mat4 left_model_tran_mat4 = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -1.0f));
		screen_quad_drawer.setMat4("model", left_model_tran_mat4);
		
		// update left screen texture by write into CUDA memory
		{
			// Map opengl texture to gpu resources, then copy result to opengl texture
			cudaArray_t Arr_color_1;
			cudaGraphicsMapResources(1, &cuda_overlay_camera_color_resource_1, 0);
			cudaGraphicsSubResourceGetMappedArray(&Arr_color_1, cuda_overlay_camera_color_resource_1, 0, 0);
			cudaMemcpy2DToArray(Arr_color_1, 0, 0, result_image_1, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice); //dst=Arr_color

			// Unmap opengl texture from gpu resources
			cudaGraphicsUnmapResources(1, &cuda_overlay_camera_color_resource_1, 0);
		}
		
		// bind left screen tex (overlay texture)
		glBindTexture(GL_TEXTURE_2D, overlay_camera_image_1.Get_ID());
		
		// draw on default frame 
		left_quad.Draw();
		
		//update center screen texture
		
		{
			// Map opengl texture to gpu resources, then copy result to opengl texture
			cudaArray_t Arr_color_2;
			cudaGraphicsMapResources(1, &cuda_overlay_camera_color_resource_2, 0);
			cudaGraphicsSubResourceGetMappedArray(&Arr_color_2, cuda_overlay_camera_color_resource_2, 0, 0);
			cudaMemcpy2DToArray(Arr_color_2, 0, 0, result_image_2, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice); //dst=Arr_color

			// Unmap opengl texture from gpu resources
			cudaGraphicsUnmapResources(1, &cuda_overlay_camera_color_resource_2, 0);
		}
		
		glBindTexture(GL_TEXTURE_2D, overlay_camera_image_2.Get_ID());
		
		
		center_quad.Draw();

        // {
		// 	// Map opengl texture to gpu resources, then copy result to opengl texture
		// 	cudaArray_t Arr_color_3;
		// 	cudaGraphicsMapResources(1, &cuda_overlay_camera_color_resource_3, 0);
		// 	cudaGraphicsSubResourceGetMappedArray(&Arr_color_3, cuda_overlay_camera_color_resource_3, 0, 0);
		// 	cudaMemcpy2DToArray(Arr_color_3, 0, 0, result_image_3, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice); //dst=Arr_color

		// 	// Unmap opengl texture from gpu resources
		// 	cudaGraphicsUnmapResources(1, &cuda_overlay_camera_color_resource_3, 0);
		// }
		// bind right screen tex (framebuffer texture)
		//glBindTexture(GL_TEXTURE_2D, overlay_camera_image_3.Get_ID());
		
		//right_quad.Draw();
		
		screen_quad_drawer.unuse();
}

void FrameBufferMain::Unregister()
{
    cudaGraphicsUnregisterResource(cuda_overlay_camera_color_resource_1);
	cudaGraphicsUnregisterResource(cuda_overlay_camera_color_resource_2);
	
}

#endif