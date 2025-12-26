#ifndef STEREO_CAMERA_HH
#define STEREO_CAMERA_HH

#include <iostream>

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include <sl/Camera.hpp>

// Packed data for threaded computation
struct ThreadData {
    sl::Camera zed;
    sl::Mat zed_image[2];
    std::mutex mtx;
    bool run;
    bool new_frame;
};



class stereo_camera{
	public:
	enum stereo_camera_eye{Left = 1, Right = 2};
	public:
		stereo_camera();
		stereo_camera(ThreadData *thread_data_);
		~stereo_camera();
		
	public:
		void Init();
		void run();
		void cuda_mapResources_on();
		void update();
		void draw_image(stereo_camera_eye eye_type_);
		
	private:
		sl::InitParameters init_parameters;
		ThreadData *thread_data;
		sl::uchar4 dark_bckgrd;
		cudaGraphicsResource *cimg_l;
		cudaGraphicsResource *cimg_r;
	private:
		std::vector<float> vertices;
		std::vector<float> texture_coordinates;
		std::vector<float> index;
		// VAO, VBO, EBO
		GLuint VAO;
		GLuint VBO_ID[3];
		//unsigned int triangleIndexSize;
		
	private:
		GLuint zedTextureID[2];
		
	private:
		GLuint ProgramID;
		GLuint CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader );
		
	private:
		void __zed_runner__();
};

#endif
