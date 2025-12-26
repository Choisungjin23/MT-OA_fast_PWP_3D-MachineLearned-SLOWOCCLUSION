#include <fstream>
#include <iostream>

#include <ros/ros.h> // ros
#include <TooN/se3.h> // se3 -> SE3
#include <Udp/Udp_Engine.h> // udp
#include <opencv2/opencv.hpp> // opencv
#include <opengl/glfw_window.h> // glfw3 warpper
#include <opengl/old/mesh.h> // OpenGL Engine
#include <opengl/old/model.h> // OpenGL Engine
#include <opengl/shader.h> // OpenGL Engine
#include <opengl/texture2D.h> // OpenGL Engine
#include <opengl/mesh.h> // OpenGL Engine
#include <opengl/camera.h> // OpenGL Engine
#include <opengl/axis.h> // OpenGL Engine
#include <glm/glm.hpp> // Glm matrix math

#include <m3api/xiApi.h> // xiema camera

#include <CUDA/cuda_kernal_warpper.h> // cuda kernal warpper

#include <cuda.h>	// cuda opengl interop
#include <cuda_runtime.h> // cuda runtime
#include <cuda_gl_interop.h> // cuda opengl interop
#include <NVX/nvxcu.h> // visionworks-nvx api
#include <cuda_visionworks_type.h> // cuda-visionworks type conventer

// define some global varibles

const int CAMERA_IMAGE_WIDTH = 512;
const int CAMERA_IMAGE_HEIGHT = 512;

const int GL_WINDOW_WIDTH = 512 * 2;
const int GL_WINDOW_HEIGHT = 512;

// camera parameter
int camera_state = 0;
int camera_first_move = 0;

// mat4 for object
glm::mat4 o0_SE3_matrix(1.0);

// flag for histogram calculating
bool o0_histogram_initialize = 0;

// flag for start/pause/end recognising
bool o0_render_key_pressed = 0;
bool o0_track_key_pressed = 0;

// for save image
unsigned char* ptr_00 = nullptr;
unsigned char* ptr_01 = nullptr;

class pwp3d:public glfw3_window{
	//enum image_property{ WIDTH = 512, HEIGHT = 512};
public:
	pwp3d(){}
	pwp3d(ros::NodeHandle& nh_);
	~pwp3d(){}
	
	void Initilize() override;
	void RunMainLoop() override;
	void Destory_all() override;
	
	void framebuffer_size_callback_impl(GLFWwindow* window, int width, int height) override;
	void processInput_impl(GLFWwindow* window) override;
	void mouse_move_callback_impl(GLFWwindow* window, double dx, double dy) override;
	void scroll_callback_impl(GLFWwindow* window, double dx, double dy) override;
	void mouse_botton_callback_impl(GLFWwindow* window, int which_button, int if_press, int not_used) override;
	
private:

    // ros node
    ros::NodeHandle n;
    
    // opengl camera
    CTargetCamera openGL_target_camera;
    
    Shader o0_model_drawer;
    Shader screen_quad_drawer;
    Shader axis_drawer;
    
    // Axis
    axis original_axis;
    
    // Framebuffer setting for object0
    /// level 0
    GLuint fbo_level0_o0;
    GLuint o0_level0_color_texture;
    GLuint o0_level0_depth_texture;
    GLuint fbo_level0_depth_buffer;
    
    /// level 1
    GLuint fbo_level1_o0;
    GLuint o0_level1_color_texture;
    GLuint o0_level1_depth_texture;
    GLuint fbo_level1_depth_buffer;
    
    /// level 2
    GLuint fbo_level2_o0;
    GLuint o0_level2_color_texture;
    GLuint o0_level2_depth_texture;
    GLuint fbo_level2_depth_buffer;
	
	// Framebuffer objects for Visualized results
    GLuint fbo_world_scene;
    GLuint world_scene_color_texture;
    GLuint world_scene_depth_texture;
    
	// Texture for Visualize results
	Texture2D overlay_camera_image;
	
	// Mesh for Visualize results
	mesh left_quad;
    mesh right_quad;
    
    // Cuda resources
    cudaGraphicsResource* o0_level0_cuda_opengl_color_buffer_resource;
    cudaGraphicsResource* o0_level0_cuda_opengl_depth_buffer_resource;
    
    cudaGraphicsResource* o0_level1_cuda_opengl_color_buffer_resource;
    cudaGraphicsResource* o0_level1_cuda_opengl_depth_buffer_resource;
    
    cudaGraphicsResource* o0_level2_cuda_opengl_color_buffer_resource;
    cudaGraphicsResource* o0_level2_cuda_opengl_depth_buffer_resource;
    
	cudaGraphicsResource* cuda_overlay_camera_color_resource;
	
	// function for initialize framebuffer
    void FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex, GLuint& depth_tex, int width, int height);
    void FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex0, GLuint& color_tex1, GLuint& depth_tex, int width, int height);
	
};


pwp3d::pwp3d(ros::NodeHandle& nh_):n(nh_){
	o0_level0_cuda_opengl_color_buffer_resource = nullptr;
	o0_level0_cuda_opengl_depth_buffer_resource = nullptr;
	
	o0_level1_cuda_opengl_color_buffer_resource = nullptr;
	o0_level1_cuda_opengl_depth_buffer_resource = nullptr;
	
	o0_level2_cuda_opengl_color_buffer_resource = nullptr;
	o0_level2_cuda_opengl_depth_buffer_resource = nullptr;
	
	cuda_overlay_camera_color_resource = nullptr;
}


void pwp3d::Initilize(){
	// Init shader
	o0_model_drawer.Generate("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/load_model.vert", "/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/load_model.frag");
	screen_quad_drawer.Generate("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/quad_shader.vert", "/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/quad_shader.frag");
	axis_drawer.Generate("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/axis_shader.vert", "/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/axis_shader.frag");
	
	// Init camera
	//setup the camera position and target
	openGL_target_camera.SetPosition(glm::vec3(1.2,-2.2,-1.2));
	openGL_target_camera.SetTarget(glm::vec3(0,0,0));
	
	//also rotate the camera for proper orientation
	glm::vec3 look =  glm::normalize(openGL_target_camera.GetTarget()-openGL_target_camera.GetPosition());

	float yaw = glm::degrees(float(atan2(look.z, look.x)+M_PI/2));
	float pitch = glm::degrees(asin(look.y));
	auto rX = yaw;
	auto rY = pitch;

	openGL_target_camera.Rotate(rX,rY,0);
	
	// Init texture
	overlay_camera_image.Generate(CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	
	// Framebuffer initial
	FrameBuffer_Start_up(fbo_level0_o0, o0_level0_color_texture, o0_level0_depth_texture, fbo_level0_depth_buffer, 512, 512);
	FrameBuffer_Start_up(fbo_level1_o0, o0_level1_color_texture, o0_level1_depth_texture, fbo_level1_depth_buffer, 256, 256);
	FrameBuffer_Start_up(fbo_level2_o0, o0_level2_color_texture, o0_level2_depth_texture, fbo_level2_depth_buffer, 128, 128);
	FrameBuffer_Start_up(fbo_world_scene, world_scene_color_texture, world_scene_depth_texture, 512, 512);
	
	// Register CUDA resource
    cudaGraphicsGLRegisterImage(&o0_level0_cuda_opengl_color_buffer_resource, o0_level0_color_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&o0_level0_cuda_opengl_depth_buffer_resource, o0_level0_depth_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    
    cudaGraphicsGLRegisterImage(&o0_level1_cuda_opengl_color_buffer_resource, o0_level1_color_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&o0_level1_cuda_opengl_depth_buffer_resource, o0_level1_depth_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    
    cudaGraphicsGLRegisterImage(&o0_level2_cuda_opengl_color_buffer_resource, o0_level2_color_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&o0_level2_cuda_opengl_depth_buffer_resource, o0_level2_depth_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    
    cudaGraphicsGLRegisterImage(&cuda_overlay_camera_color_resource, overlay_camera_image.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
    
	// Init aixs
	original_axis.Init();
	
	// Init quad coordinates
	// Init left and right eye quad mesh
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)CAMERA_IMAGE_HEIGHT)/((float)CAMERA_IMAGE_WIDTH);
	auto tan_window = ((float)GL_WINDOW_HEIGHT)/(((float)GL_WINDOW_WIDTH)/2.0f);
	
	auto h_scale = 1.0f;
	auto w_scale = 1.0f;
	
	if(tan_image >= tan_window){
		auto useful_image_width = (float)GL_WINDOW_HEIGHT / tan_image;
		w_scale = useful_image_width / (((float)GL_WINDOW_WIDTH)/2.0f);
	}else{
		auto useful_image_height = (float)GL_WINDOW_WIDTH / 2.0 * tan_image;
		h_scale = useful_image_height / ((float)GL_WINDOW_HEIGHT);
	}
	
	/* left screen vertices, index */
	const std::vector<float> left_eye_quad_vertices = {-1.0f * w_scale, -1.0f * h_scale, -0.0f, 0.0f, 1.0f, //left_bottom
												-1.0f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 0.0f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 0.0f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> left_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* right screen vertices, index */
	const std::vector<float> right_eye_quad_vertices = {-0.0f * w_scale, -1.0f * h_scale, 0.0f, 0.0f, 1.0f, //left_bottom
												-0.0f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 1.0f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 1.0f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> right_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
																											
	
	left_quad.Init(left_eye_quad_vertices, left_eye_quad_index);
	right_quad.Init(right_eye_quad_vertices, right_eye_quad_index);
}

void pwp3d::RunMainLoop(){
	
	/////////////////////////////////////////////////
	///// Parameter For PWP3D_Tracking //////////////
	/////////////////////////////////////////////////
	//int frame_rates = 350;//
	int frame_rates = 50;
		
	const int level2_iter_number = 0;
	const int level1_iter_number = 0;
	const int level0_iter_number = 5;
	
	const float pre_set_positive = 1.5f;
	const float pre_set_negitive = -0.8f;
	
	float o0_contour_energy_param = 1.2f; // [ >1.0 ] => driller
	float o0_contour_energy_weight = 1.0f;
	
	float o0_texture_energy_param = 1.2f;
	float o0_texture_energy_weight = 1.4f;
	
	float histogram_learning_param_f = 0.05f;
	float histogram_learning_param_b = 0.01f;
	
	// Parameter for IED algorithm
	float wn = .000001f; // bias param
	float lamda = 0.000f; // damping param
   
	// load model
    //Model o0_model("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/Armadillo/Armadillo.obj");
    Model o0_model("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/drill/driller.obj");
    //Model o0_model("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/cube/cube.obj");
    //Model o0_model("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/clown/clown.obj");
    
    // object init posture
    o0_SE3_matrix = glm::translate(o0_SE3_matrix, glm::vec3(0.0, 0.0, 1000.0));; // driller


    // initial update matrix
    glm::mat4 update(1.0);
    
    //////////////////////////////////////
	/////////// Camera Setting ///////////
	//////////////////////////////////////
	
	// Xiema camera Setting
	// image parameter
	const int xiema_width = 512;
	const int xiema_height = 512;
	
	// default Xiema camera parameter
	const int default_width = 1032;
	const int default_height = 772;
	
	int offset_width = default_width/2 - xiema_width/2;
	int offset_height = default_height/2 - xiema_height/2;
	
	// image buffer
	XI_IMG camera_image;
	memset(&camera_image,0,sizeof(camera_image));
	camera_image.size = sizeof(XI_IMG);

	// Sample for XIMEA API V4.05
	HANDLE xiH = NULL;
	XI_RETURN stat = XI_OK;

	// Retrieving a handle to the camera device 
	printf("Opening camera...\n");
	xiOpenDevice(0, &xiH);
	
	int dspl_max = 1;
	xiGetParamInt(xiH, XI_PRM_DOWNSAMPLING XI_PRM_INFO_MAX, &dspl_max);
	// Setting maxium possible downsampling rate
	xiSetParamInt(xiH, XI_PRM_DOWNSAMPLING, dspl_max);
	
	/// Setting "exposure" parameter (10ms=10000us)
	
	xiSetParamInt(xiH,XI_PRM_ACQ_TIMING_MODE, XI_ACQ_TIMING_MODE_FRAME_RATE_LIMIT);
	xiSetParamInt(xiH, XI_PRM_FRAMERATE, frame_rates);
	xiSetParamInt(xiH, XI_PRM_EXPOSURE, 1000000 / frame_rates); // 400Hz
	xiSetParamInt(xiH, XI_PRM_IMAGE_DATA_FORMAT, XI_RAW8);
	
	/// Camera Matrix
	// instrinc
	float* level0_camera_matrix = new float[9];
	level0_camera_matrix[0] = 1284.71267;
	level0_camera_matrix[2] = 256.0;
	level0_camera_matrix[4] = 1284.26934;
	level0_camera_matrix[5] = 256.0;
	level0_camera_matrix[8] = 1.0;
	
	float* level1_camera_matrix = new float[9];
	level1_camera_matrix[0] = level0_camera_matrix[0] / 2;
	level1_camera_matrix[2] = level0_camera_matrix[2] / 2;
	level1_camera_matrix[4] = level0_camera_matrix[4] / 2;
	level1_camera_matrix[5] = level0_camera_matrix[5] / 2;
	level1_camera_matrix[8] = 1.0;
	
	float* level2_camera_matrix = new float[9];
	level2_camera_matrix[0] = level0_camera_matrix[0] / 4;
	level2_camera_matrix[2] = level0_camera_matrix[2] / 4;
	level2_camera_matrix[4] = level0_camera_matrix[4] / 4;
	level2_camera_matrix[5] = level0_camera_matrix[5] / 4;
	level2_camera_matrix[8] = 1.0;
	
	// inverse
	float* level0_camera_matrix_inverse = new float[9];
	level0_camera_matrix_inverse[0] = 0.0008;
	level0_camera_matrix_inverse[2] = -0.1994;
	level0_camera_matrix_inverse[4] = 0.0008;
	level0_camera_matrix_inverse[5] = -0.1993;
	level0_camera_matrix_inverse[8] = 1.0;
	
	float* level1_camera_matrix_inverse = new float[9];
	level1_camera_matrix_inverse[0] = level0_camera_matrix_inverse[0] * 2;
	level1_camera_matrix_inverse[2] = level0_camera_matrix_inverse[2];
	level1_camera_matrix_inverse[4] = level0_camera_matrix_inverse[4] * 2;
	level1_camera_matrix_inverse[5] = level0_camera_matrix_inverse[5];
	level1_camera_matrix_inverse[8] = 1.0;
	
	float* level2_camera_matrix_inverse = new float[9];
	level2_camera_matrix_inverse[0] = level0_camera_matrix_inverse[0] * 4;
	level2_camera_matrix_inverse[2] = level0_camera_matrix_inverse[2];
	level2_camera_matrix_inverse[4] = level0_camera_matrix_inverse[4] * 4;
	level2_camera_matrix_inverse[5] = level0_camera_matrix_inverse[5];
	level2_camera_matrix_inverse[8] = 1.0;
	
	//////////////////////////////
	//// OpenGL setting //////////
	//////////////////////////////
	
	/// View Matrix and Projection Matrix
	float zn = 10.0f;
	float zf = 5000.0f;
	
	// real-world fixed camera view Matrix for openGL
	o0_model_drawer.use();
	glm::mat4 realworld_camera_view_matrix(1.0f);
	realworld_camera_view_matrix[1][1] = -1.0f;
	realworld_camera_view_matrix[2][2] = -1.0f;
	o0_model_drawer.setMat4("view", realworld_camera_view_matrix);
	o0_model_drawer.unuse();
	
	// real-world moved view matrix for openGL
	glm::mat4 visualize_camera_view_matrix = realworld_camera_view_matrix;
	
	// real-world projection matrix for openGL
	/// level 0
	glm::mat4 level0_projection_matrix(1.0f);
	level0_projection_matrix[0][0] = level0_camera_matrix[0] * 2.0 / 512.0;
	level0_projection_matrix[0][1] = 0.0f;
	level0_projection_matrix[0][2] = 0.0f;
	level0_projection_matrix[0][3] = 0.0f;
	
	level0_projection_matrix[1][0] = 0.0f;
	level0_projection_matrix[1][1] = -level0_camera_matrix[4] * 2.0 / 512.0;
	level0_projection_matrix[1][2] = 0.0f;
	level0_projection_matrix[1][3] = 0.0f;
	
	level0_projection_matrix[2][0] = 0.0f;
	level0_projection_matrix[2][1] = 0.0f;
	level0_projection_matrix[2][2] = ( zn + zf )/( zn - zf );
	level0_projection_matrix[2][3] = -1.0f;
	
	level0_projection_matrix[3][0] = 0.0f;
	level0_projection_matrix[3][1] = -0.0f;
	level0_projection_matrix[3][2] = 2 * zn * zf/( zn - zf );
	level0_projection_matrix[3][3] = 0.0f;
	
	/// level 1
	glm::mat4 level1_projection_matrix(1.0f);
	level1_projection_matrix[0][0] = level1_camera_matrix[0] * 2.0 / 256.0;
	level1_projection_matrix[0][1] = 0.0f;
	level1_projection_matrix[0][2] = 0.0f;
	level1_projection_matrix[0][3] = 0.0f;
	
	level1_projection_matrix[1][0] = 0.0f;
	level1_projection_matrix[1][1] = -level1_camera_matrix[4] * 2.0 / 256.0;
	level1_projection_matrix[1][2] = 0.0f;
	level1_projection_matrix[1][3] = 0.0f;
	
	level1_projection_matrix[2][0] = 0.0f;
	level1_projection_matrix[2][1] = 0.0f;
	level1_projection_matrix[2][2] = ( zn + zf )/( zn - zf );
	level1_projection_matrix[2][3] = -1.0f;
	
	level1_projection_matrix[3][0] = 0.0f;
	level1_projection_matrix[3][1] = -0.0f;
	level1_projection_matrix[3][2] = 2 * zn * zf/( zn - zf );
	level1_projection_matrix[3][3] = 0.0f;
	
	/// level 2
	glm::mat4 level2_projection_matrix(1.0f);
	level2_projection_matrix[0][0] = level2_camera_matrix[0] * 2.0 / 128.0;
	level2_projection_matrix[0][1] = 0.0f;
	level2_projection_matrix[0][2] = 0.0f;
	level2_projection_matrix[0][3] = 0.0f;
	
	level2_projection_matrix[1][0] = 0.0f;
	level2_projection_matrix[1][1] = -level2_camera_matrix[4] * 2.0 / 128.0;
	level2_projection_matrix[1][2] = 0.0f;
	level2_projection_matrix[1][3] = 0.0f;
	
	level2_projection_matrix[2][0] = 0.0f;
	level2_projection_matrix[2][1] = 0.0f;
	level2_projection_matrix[2][2] = ( zn + zf )/( zn - zf );
	level2_projection_matrix[2][3] = -1.0f;
	
	level2_projection_matrix[3][0] = 0.0f;
	level2_projection_matrix[3][1] = -0.0f;
	level2_projection_matrix[3][2] = 2 * zn * zf/( zn - zf );
	level2_projection_matrix[3][3] = 0.0f;
	
	// Modify axis shader state
	axis_drawer.use();
	axis_drawer.setMat4("projection", level0_projection_matrix);
	//axis_drawer.setMat4("view", realworld_camera_view_matrix);
	axis_drawer.setMat4("model", glm::mat4(1.0f));
	axis_drawer.unuse();
	
	/// Default Buffer Projection Matrix
	auto default_project_matrix = glm::perspective(glm::radians(45.0f), (float)CAMERA_IMAGE_WIDTH / (float)CAMERA_IMAGE_HEIGHT, zn, zf);
	
	
    /// Result Visualization 
    cv::Mat result_image;
	result_image.create(CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, CV_8UC3);
	auto result_image_ptr = result_image.ptr<unsigned char>(0);
	
    /////////////////////////////////////////////
    ////////////// CUDA Setting /////////////////
    /////////////////////////////////////////////
    		
	/// CUDA STREAM DEFINEATION
	
	//cudaStream_t stream_1, stream_2;
	//cudaStreamCreate(&stream_1);
	//cudaStreamCreate(&stream_2);
	
	//for (int i = 0; i != 27; i++) cudaStreamCreate(&streams[i]);
	//cublasHandle_t handle;
	//cublasCreate_v2(&handle);
	
	/*
	 *  data for optimize calculation
	 */
	float* jacobian_hessian_cpu_memory = new float[27]; // result from gpu memory
	
	cv::Mat hessian = cv::Mat::zeros(6, 6, CV_32FC1);
	cv::Mat jacobin_vector = cv::Mat::zeros(6, 1, CV_32FC1);
	cv::Mat twist = cv::Mat::zeros(6, 1, CV_32FC1);
	
	auto hessian_ptr = hessian.ptr<float>(0);
	auto jacobin_vector_ptr = jacobin_vector.ptr<float>(0);
	auto twist_ptr = twist.ptr<float>(0);
	
	// for recording result
	//unsigned char* memory_for_result_img = new unsigned char[4718592000];

	/* 
	 * 			cuda memory defines
	 */
	/// raw8 cuda memory ptr for camera
	unsigned char* raw8_image_cuda_memory_ptr = nullptr;
	init_device_memory(raw8_image_cuda_memory_ptr, 1032 * 772);
	
	/// rgb24 cuda memory ptr for camera
	unsigned char* rgb24_image_cuda_memory_ptr = nullptr;
	init_device_memory(rgb24_image_cuda_memory_ptr, 512 * 512 * 3);
	
	/// disparty image
	char* gpu_memory_residual_image = nullptr;
	init_device_memory(gpu_memory_residual_image, 512 * 512);
	
	/// data for camera matrix
	float* level0_camera_matrix_cuda = nullptr;
	init_device_memory(level0_camera_matrix_cuda, 9 * 4);
	
	float* level1_camera_matrix_cuda = nullptr;
	init_device_memory(level1_camera_matrix_cuda, 9 * 4);
	
	float* level2_camera_matrix_cuda = nullptr;
	init_device_memory(level2_camera_matrix_cuda, 9 * 4);
	
	/// invser camera matrix
	float* level0_camera_matrix_inverse_cuda = nullptr;
	init_device_memory(level0_camera_matrix_inverse_cuda, 9 * 4);
	
	float* level1_camera_matrix_inverse_cuda = nullptr;
	init_device_memory(level1_camera_matrix_inverse_cuda, 9 * 4);
	
	float* level2_camera_matrix_inverse_cuda = nullptr;
	init_device_memory(level2_camera_matrix_inverse_cuda, 9 * 4);
	
	/// data for gaussian pyramid
	unsigned char* o0_level0_opengl_color_buffer_gpu = nullptr;
	init_device_memory(o0_level0_opengl_color_buffer_gpu, 512 * 512 * 4); //watchout for channel
	
	float* o0_level0_opengl_depth_buffer_gpu = nullptr;
	init_device_memory(o0_level0_opengl_depth_buffer_gpu, 512 * 512 * 4); 
	
	unsigned char* o0_level1_opengl_color_buffer_gpu = nullptr;
	init_device_memory(o0_level1_opengl_color_buffer_gpu, 256 * 256 * 4); 
	
	float* o0_level1_opengl_depth_buffer_gpu = nullptr;
	init_device_memory(o0_level1_opengl_depth_buffer_gpu, 256 * 256 * 4); 
	
	unsigned char* o0_level2_opengl_color_buffer_gpu = nullptr;
	init_device_memory(o0_level2_opengl_color_buffer_gpu, 128 * 128 * 4); 
	
	float* o0_level2_opengl_depth_buffer_gpu = nullptr;
	init_device_memory(o0_level2_opengl_depth_buffer_gpu, 128 * 128 * 4); 
	
	/// data for tracker
	unsigned char* o0_level0_render_8u_mask = nullptr;
	init_device_memory(o0_level0_render_8u_mask, 512 * 512);
	
	unsigned char* o0_level1_render_8u_mask = nullptr;
	init_device_memory(o0_level1_render_8u_mask, 256 * 256);
	
	unsigned char* o0_level2_render_8u_mask = nullptr;
	init_device_memory(o0_level2_render_8u_mask, 128 * 128);
	
	/// grey image prev
	unsigned char* o0_level0_prev_8u_image = nullptr;
	init_device_memory(o0_level0_prev_8u_image, 512 * 512);
	
	unsigned char* o0_level1_prev_8u_image = nullptr;
	init_device_memory(o0_level1_prev_8u_image, 512 * 512);
	
	unsigned char* o0_level2_prev_8u_image = nullptr;
	init_device_memory(o0_level2_prev_8u_image, 512 * 512);
	
	/// data for histogram
	float* o0_histogram_f_notNormalize = nullptr;
	init_device_memory(o0_histogram_f_notNormalize, 32 * 32 * 32 * 4);
	
	float* o0_histogram_b_notNormalize = nullptr;
	init_device_memory(o0_histogram_b_notNormalize, 32 * 32 * 32 * 4);
	
	float* o0_histogram_f_Normalize = nullptr;
	init_device_memory(o0_histogram_f_Normalize, 32 * 32 * 32 * 4);
	
	float* o0_histogram_b_Normalize = nullptr;
	init_device_memory(o0_histogram_b_Normalize, 32 * 32 * 32 * 4);
	
	int* o0_histogramAreas_f_b = nullptr;
	init_device_memory(o0_histogramAreas_f_b, 2 * 4);
	
	/// data for distance-transform
	float* o0_level0_dt_image = nullptr;
	init_device_memory(o0_level0_dt_image, 512 * 512 * 4);
	
	int* o0_level0_dt_pos_x_image = nullptr;
	init_device_memory(o0_level0_dt_pos_x_image, 512 * 512 * 4);
	
	int* o0_level0_dt_pos_y_image = nullptr;
	init_device_memory(o0_level0_dt_pos_y_image, 512 * 512 * 4);
	
	float* o0_level1_dt_image = nullptr;
	init_device_memory(o0_level1_dt_image, 256 * 256 * 4);
	
	int* o0_level1_dt_pos_x_image = nullptr;
	init_device_memory(o0_level1_dt_pos_x_image, 256 * 256 * 4);
	
	int* o0_level1_dt_pos_y_image = nullptr;
	init_device_memory(o0_level1_dt_pos_y_image, 256 * 256 * 4);
	
	float* o0_level2_dt_image = nullptr;
	init_device_memory(o0_level2_dt_image, 128 * 128 * 4);
	
	int* o0_level2_dt_pos_x_image = nullptr;
	init_device_memory(o0_level2_dt_pos_x_image, 128 * 128 * 4);
	
	int* o0_level2_dt_pos_y_image = nullptr;
	init_device_memory(o0_level2_dt_pos_y_image, 128 * 128 * 4);
	
	////////////////////////////////////////////////////////////////////
	/// data for jacobian
	// level 2
	float* o0_level2_jacobian_0 = nullptr;
	init_device_memory(o0_level2_jacobian_0, 128 * 128 * 4);
	
	float* o0_level2_jacobian_1 = nullptr;
	init_device_memory(o0_level2_jacobian_1, 128 * 128 * 4);
	
	float* o0_level2_jacobian_2 = nullptr;
	init_device_memory(o0_level2_jacobian_2, 128 * 128 * 4);
	
	float* o0_level2_jacobian_3 = nullptr;
	init_device_memory(o0_level2_jacobian_3, 128 * 128 * 4);
	
	float* o0_level2_jacobian_4 = nullptr;
	init_device_memory(o0_level2_jacobian_4, 128 * 128 * 4);
	
	float* o0_level2_jacobian_5 = nullptr;
	init_device_memory(o0_level2_jacobian_5, 128 * 128 * 4);
	
	/// data for hessian
	// level 2
	float* o0_level2_hessian_00 = nullptr;
	init_device_memory(o0_level2_hessian_00, 128 * 128 * 4);
	
	float* o0_level2_hessian_01 = nullptr;
	init_device_memory(o0_level2_hessian_01, 128 * 128 * 4);
	
	float* o0_level2_hessian_02 = nullptr;
	init_device_memory(o0_level2_hessian_02, 128 * 128 * 4);
	
	float* o0_level2_hessian_03 = nullptr;
	init_device_memory(o0_level2_hessian_03, 128 * 128 * 4);
	
	float* o0_level2_hessian_04 = nullptr;
	init_device_memory(o0_level2_hessian_04, 128 * 128 * 4);
	
	float* o0_level2_hessian_05 = nullptr;
	init_device_memory(o0_level2_hessian_05, 128 * 128 * 4);
	
	float* o0_level2_hessian_11 = nullptr;
	init_device_memory(o0_level2_hessian_11, 128 * 128 * 4);
	
	float* o0_level2_hessian_12 = nullptr;
	init_device_memory(o0_level2_hessian_12, 128 * 128 * 4);
	
	float* o0_level2_hessian_13 = nullptr;
	init_device_memory(o0_level2_hessian_13, 128 * 128 * 4);
	
	float* o0_level2_hessian_14 = nullptr;
	init_device_memory(o0_level2_hessian_14, 128 * 128 * 4);
	
	float* o0_level2_hessian_15 = nullptr;
	init_device_memory(o0_level2_hessian_15, 128 * 128 * 4);
	
	float* o0_level2_hessian_22 = nullptr;
	init_device_memory(o0_level2_hessian_22, 128 * 128 * 4);
	
	float* o0_level2_hessian_23 = nullptr;
	init_device_memory(o0_level2_hessian_23, 128 * 128 * 4);
	
	float* o0_level2_hessian_24 = nullptr;
	init_device_memory(o0_level2_hessian_24, 128 * 128 * 4);
	
	float* o0_level2_hessian_25 = nullptr;
	init_device_memory(o0_level2_hessian_25, 128 * 128 * 4);
	
	float* o0_level2_hessian_33 = nullptr;
	init_device_memory(o0_level2_hessian_33, 128 * 128 * 4);
	
	float* o0_level2_hessian_34 = nullptr;
	init_device_memory(o0_level2_hessian_34, 128 * 128 * 4);
	
	float* o0_level2_hessian_35 = nullptr;
	init_device_memory(o0_level2_hessian_35, 128 * 128 * 4);
	
	float* o0_level2_hessian_44 = nullptr;
	init_device_memory(o0_level2_hessian_44, 128 * 128 * 4);
	
	float* o0_level2_hessian_45 = nullptr;
	init_device_memory(o0_level2_hessian_45, 128 * 128 * 4);
	
	float* o0_level2_hessian_55 = nullptr;
	init_device_memory(o0_level2_hessian_55, 128 * 128 * 4);
	
	////////////////////////////////////////////////////////////////////
	// level 1
	float* o0_level1_jacobian_0 = nullptr;
	init_device_memory(o0_level1_jacobian_0, 256 * 256 * 4);
	
	float* o0_level1_jacobian_1 = nullptr;
	init_device_memory(o0_level1_jacobian_1, 256 * 256 * 4);
	
	float* o0_level1_jacobian_2 = nullptr;
	init_device_memory(o0_level1_jacobian_2, 256 * 256 * 4);
	
	float* o0_level1_jacobian_3 = nullptr;
	init_device_memory(o0_level1_jacobian_3, 256 * 256 * 4);
	
	float* o0_level1_jacobian_4 = nullptr;
	init_device_memory(o0_level1_jacobian_4, 256 * 256 * 4);
	
	float* o0_level1_jacobian_5 = nullptr;
	init_device_memory(o0_level1_jacobian_5, 256 * 256 * 4);
	
	/// data for hessian
	// level 1
	float* o0_level1_hessian_00 = nullptr;
	init_device_memory(o0_level1_hessian_00, 256 * 256 * 4);
	
	float* o0_level1_hessian_01 = nullptr;
	init_device_memory(o0_level1_hessian_01, 256 * 256 * 4);
	
	float* o0_level1_hessian_02 = nullptr;
	init_device_memory(o0_level1_hessian_02, 256 * 256 * 4);
	
	float* o0_level1_hessian_03 = nullptr;
	init_device_memory(o0_level1_hessian_03, 256 * 256 * 4);
	
	float* o0_level1_hessian_04 = nullptr;
	init_device_memory(o0_level1_hessian_04, 256 * 256 * 4);
	
	float* o0_level1_hessian_05 = nullptr;
	init_device_memory(o0_level1_hessian_05, 256 * 256 * 4);
	
	float* o0_level1_hessian_11 = nullptr;
	init_device_memory(o0_level1_hessian_11, 256 * 256 * 4);
	
	float* o0_level1_hessian_12 = nullptr;
	init_device_memory(o0_level1_hessian_12, 256 * 256 * 4);
	
	float* o0_level1_hessian_13 = nullptr;
	init_device_memory(o0_level1_hessian_13, 256 * 256 * 4);
	
	float* o0_level1_hessian_14 = nullptr;
	init_device_memory(o0_level1_hessian_14, 256 * 256 * 4);
	
	float* o0_level1_hessian_15 = nullptr;
	init_device_memory(o0_level1_hessian_15, 256 * 256 * 4);
	
	float* o0_level1_hessian_22 = nullptr;
	init_device_memory(o0_level1_hessian_22, 256 * 256 * 4);
	
	float* o0_level1_hessian_23 = nullptr;
	init_device_memory(o0_level1_hessian_23, 256 * 256 * 4);
	
	float* o0_level1_hessian_24 = nullptr;
	init_device_memory(o0_level1_hessian_24, 256 * 256 * 4);
	
	float* o0_level1_hessian_25 = nullptr;
	init_device_memory(o0_level1_hessian_25, 256 * 256 * 4);
	
	float* o0_level1_hessian_33 = nullptr;
	init_device_memory(o0_level1_hessian_33, 256 * 256 * 4);
	
	float* o0_level1_hessian_34 = nullptr;
	init_device_memory(o0_level1_hessian_34, 256 * 256 * 4);
	
	float* o0_level1_hessian_35 = nullptr;
	init_device_memory(o0_level1_hessian_35, 256 * 256 * 4);
	
	float* o0_level1_hessian_44 = nullptr;
	init_device_memory(o0_level1_hessian_44, 256 * 256 * 4);
	
	float* o0_level1_hessian_45 = nullptr;
	init_device_memory(o0_level1_hessian_45, 256 * 256 * 4);
	
	float* o0_level1_hessian_55 = nullptr;
	init_device_memory(o0_level1_hessian_55, 256 * 256 * 4);
	
	////////////////////////////////////////////////////////////////////
	// level 0
	float* o0_level0_jacobian_0 = nullptr;
	init_device_memory(o0_level0_jacobian_0, 512 * 512 * 4);
	
	float* o0_level0_jacobian_1 = nullptr;
	init_device_memory(o0_level0_jacobian_1, 512 * 512 * 4);
	
	float* o0_level0_jacobian_2 = nullptr;
	init_device_memory(o0_level0_jacobian_2, 512 * 512 * 4);
	
	float* o0_level0_jacobian_3 = nullptr;
	init_device_memory(o0_level0_jacobian_3, 512 * 512 * 4);
	
	float* o0_level0_jacobian_4 = nullptr;
	init_device_memory(o0_level0_jacobian_4, 512 * 512 * 4);
	
	float* o0_level0_jacobian_5 = nullptr;
	init_device_memory(o0_level0_jacobian_5, 512 * 512 * 4);
	
	/// data for hessian
	// level 0
	float* o0_level0_hessian_00 = nullptr;
	init_device_memory(o0_level0_hessian_00, 512 * 512 * 4);
	
	float* o0_level0_hessian_01 = nullptr;
	init_device_memory(o0_level0_hessian_01, 512 * 512 * 4);
	
	float* o0_level0_hessian_02 = nullptr;
	init_device_memory(o0_level0_hessian_02, 512 * 512 * 4);
	
	float* o0_level0_hessian_03 = nullptr;
	init_device_memory(o0_level0_hessian_03, 512 * 512 * 4);
	
	float* o0_level0_hessian_04 = nullptr;
	init_device_memory(o0_level0_hessian_04, 512 * 512 * 4);
	
	float* o0_level0_hessian_05 = nullptr;
	init_device_memory(o0_level0_hessian_05, 512 * 512 * 4);
	
	float* o0_level0_hessian_11 = nullptr;
	init_device_memory(o0_level0_hessian_11, 512 * 512 * 4);
	
	float* o0_level0_hessian_12 = nullptr;
	init_device_memory(o0_level0_hessian_12, 512 * 512 * 4);
	
	float* o0_level0_hessian_13 = nullptr;
	init_device_memory(o0_level0_hessian_13, 512 * 512 * 4);
	
	float* o0_level0_hessian_14 = nullptr;
	init_device_memory(o0_level0_hessian_14, 512 * 512 * 4);
	
	float* o0_level0_hessian_15 = nullptr;
	init_device_memory(o0_level0_hessian_15, 512 * 512 * 4);
	
	float* o0_level0_hessian_22 = nullptr;
	init_device_memory(o0_level0_hessian_22, 512 * 512 * 4);
	
	float* o0_level0_hessian_23 = nullptr;
	init_device_memory(o0_level0_hessian_23, 512 * 512 * 4);
	
	float* o0_level0_hessian_24 = nullptr;
	init_device_memory(o0_level0_hessian_24, 512 * 512 * 4);
	
	float* o0_level0_hessian_25 = nullptr;
	init_device_memory(o0_level0_hessian_25, 512 * 512 * 4);
	
	float* o0_level0_hessian_33 = nullptr;
	init_device_memory(o0_level0_hessian_33, 512 * 512 * 4);
	
	float* o0_level0_hessian_34 = nullptr;
	init_device_memory(o0_level0_hessian_34, 512 * 512 * 4);
	
	float* o0_level0_hessian_35 = nullptr;
	init_device_memory(o0_level0_hessian_35, 512 * 512 * 4);
	
	float* o0_level0_hessian_44 = nullptr;
	init_device_memory(o0_level0_hessian_44, 512 * 512 * 4);
	
	float* o0_level0_hessian_45 = nullptr;
	init_device_memory(o0_level0_hessian_45, 512 * 512 * 4);
	
	float* o0_level0_hessian_55 = nullptr;
	init_device_memory(o0_level0_hessian_55, 512 * 512 * 4);
	
	/// data for cuda optimization results
	float* o0_jacobian_hessian_data = nullptr;
	init_device_memory(o0_jacobian_hessian_data, 27 * 4);
	
	/// data for visualizetion
	unsigned char* o0_level0_overlay_opengl_color_buffer_gpu = nullptr;
	init_device_memory(o0_level0_overlay_opengl_color_buffer_gpu, 512 * 512 * 4); //watchout for channel
	
	// assign cuda memories
	/// level 0
	copy_to_device_memory(level0_camera_matrix_cuda, level0_camera_matrix, 9 * sizeof(float));											
	copy_to_device_memory(level0_camera_matrix_inverse_cuda, level0_camera_matrix_inverse, 9 * sizeof(float));
	
	/// level 1
	copy_to_device_memory(level1_camera_matrix_cuda, level1_camera_matrix, 9 * sizeof(float));											
	copy_to_device_memory(level1_camera_matrix_inverse_cuda, level1_camera_matrix_inverse, 9 * sizeof(float));
	
	/// level 2
	copy_to_device_memory(level2_camera_matrix_cuda, level2_camera_matrix, 9 * sizeof(float));											
	copy_to_device_memory(level2_camera_matrix_inverse_cuda, level2_camera_matrix_inverse, 9 * sizeof(float));
	
	
	/* 
	 * 			Visionwork CUDA API data type
	 */
	auto pyramid_level = 3;
	
	// Format for current frames
    uint32_t width_ = xiema_width;
    uint32_t height_ = xiema_height;
    
    // Grey image
    auto level_0_grey_image = createImageU8(512, 512);
	unsigned char* level_0_grey_image_ptr = (unsigned char*)level_0_grey_image.planes[0].dev_ptr;
	
	auto level_1_grey_image = createImageU8(512, 512);
	unsigned char* level_1_grey_image_ptr = (unsigned char*)level_1_grey_image.planes[0].dev_ptr;
	
	auto level_2_grey_image = createImageU8(512, 512);
	unsigned char* level_2_grey_image_ptr = (unsigned char*)level_2_grey_image.planes[0].dev_ptr;

    // Pyramids for two successive frames
    nvxcu_pitch_linear_pyramid_t cu_currPyr_8u_r;
    nvxcu_pitch_linear_pyramid_t cu_currPyr_8u_g;
    nvxcu_pitch_linear_pyramid_t cu_currPyr_8u_b;
    
    cu_currPyr_8u_r = createPyramidHalfScale(width_, height_, pyramid_level);
    cu_currPyr_8u_g = createPyramidHalfScale(width_, height_, pyramid_level);
    cu_currPyr_8u_b = createPyramidHalfScale(width_, height_, pyramid_level);

    // Execution parameters
    nvxcu_stream_exec_target_t cu_exec_stream_target;
    
    int currentDevice = -1;
    cudaGetDevice(&currentDevice);

    cudaDeviceProp props = { };
    cudaGetDeviceProperties(&props, currentDevice);

    cu_exec_stream_target.base.exec_target_type = NVXCU_STREAM_EXEC_TARGET;
    cu_exec_stream_target.dev_prop = props;
    cudaStreamCreate(&cu_exec_stream_target.stream);

    // Border mode
    nvxcu_border_t cu_border_;
 
    cu_border_.mode = NVXCU_BORDER_MODE_UNDEFINED;
    cu_border_.constant_value.U8 = 0;
    
    // Nvx tmp buf 
    nvxcu_tmp_buf_t cu_gauss_pyr_buf_;
    nvxcu_tmp_buf_size_t cu_gauss_pyr_buf_size = nvxcuGaussianPyramid_GetBufSize(width_, height_, pyramid_level,
																				NVXCU_SCALE_PYRAMID_HALF, &cu_border_, &cu_exec_stream_target.dev_prop);

    cu_gauss_pyr_buf_.host_ptr = nullptr;
    cu_gauss_pyr_buf_.dev_ptr = nullptr;
        
    if (cu_gauss_pyr_buf_size.host_buf_size != 0) {
		cudaMallocHost(&cu_gauss_pyr_buf_.host_ptr, cu_gauss_pyr_buf_size.host_buf_size);
    }
    if (cu_gauss_pyr_buf_size.dev_buf_size != 0) {
		cudaMalloc(&cu_gauss_pyr_buf_.dev_ptr, cu_gauss_pyr_buf_size.dev_buf_size);
    }
    
    /// cuda-visionwork api device ptr
	auto nvx_rgb_level0_gpu_memory = createImageC3U8(512, 512, 3);
	unsigned char* nvx_rgb_level0_gpu_memory_ptr = (unsigned char*)nvx_rgb_level0_gpu_memory.planes[0].dev_ptr;
	
	auto nvx_rgb_level1_gpu_memory = createImageC3U8(512, 512, 3);
	unsigned char* nvx_rgb_level1_gpu_memory_ptr = (unsigned char*)nvx_rgb_level1_gpu_memory.planes[0].dev_ptr;
	
	auto nvx_rgb_level2_gpu_memory = createImageC3U8(512, 512, 3);
	unsigned char* nvx_rgb_level2_gpu_memory_ptr = (unsigned char*)nvx_rgb_level2_gpu_memory.planes[0].dev_ptr;
																				
	
	
	
	// for DEBUG
    cv::Mat image1_;
	image1_.create(512, 512, CV_8UC1);
	auto image1_ptr = image1_.ptr<unsigned char>(0);
	
	cv::Mat image2_;
	image2_.create(512, 512, CV_8UC4);
	auto image2_ptr = image2_.ptr<unsigned char>(0);
	
	
	printf("Starting acquisition...\n");
	xiStartAcquisition(xiH);
	bool new_frame_come = true;
	while(!glfwWindowShouldClose(window)){
		
		// processing keyboard input
		// -----
		processInput(window);
		
		// Get new frame
		xiGetImage(xiH, 1000, &camera_image);
		new_frame_come = true;
		
		// start timer
		auto start_time = glfwGetTime();
		
		// update new frame to gpu
		unsigned char* raw8_image_ptr = (unsigned char*)camera_image.bp;
		copy_to_device_memory(raw8_image_cuda_memory_ptr, raw8_image_ptr, 1032 * 772);
		
		// debayer new frame to rgb image
		launch_kernal_image_debayer(rgb24_image_cuda_memory_ptr, raw8_image_cuda_memory_ptr, 1032, 772, 260, 130, 512, 512);
		
		// gaussian pyramid processing architecture(3-level)
		unsigned char* cu_frame_r = (unsigned char*)cu_currPyr_8u_r.levels[0].planes[0].dev_ptr;
		unsigned char* cu_frame_g = (unsigned char*)cu_currPyr_8u_g.levels[0].planes[0].dev_ptr;
		unsigned char* cu_frame_b = (unsigned char*)cu_currPyr_8u_b.levels[0].planes[0].dev_ptr;

		launch_kernal_copy_into_visionwork_rgb_plane(rgb24_image_cuda_memory_ptr, cu_frame_r, cu_frame_g, cu_frame_r);

        nvxcuGaussianPyramid(&cu_currPyr_8u_r.base, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);    
        nvxcuGaussianPyramid(&cu_currPyr_8u_g.base, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);
        nvxcuGaussianPyramid(&cu_currPyr_8u_b.base, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);
        
        unsigned char* cu_frame_r_level0 = (unsigned char*)cu_currPyr_8u_r.levels[0].planes[0].dev_ptr;
        unsigned char* cu_frame_g_level0 = (unsigned char*)cu_currPyr_8u_g.levels[0].planes[0].dev_ptr;
        unsigned char* cu_frame_b_level0 = (unsigned char*)cu_currPyr_8u_b.levels[0].planes[0].dev_ptr;
        
        unsigned char* cu_frame_r_level1 = (unsigned char*)cu_currPyr_8u_r.levels[1].planes[0].dev_ptr;
        unsigned char* cu_frame_g_level1 = (unsigned char*)cu_currPyr_8u_g.levels[1].planes[0].dev_ptr;
        unsigned char* cu_frame_b_level1 = (unsigned char*)cu_currPyr_8u_b.levels[1].planes[0].dev_ptr;
        
        unsigned char* cu_frame_r_level2 = (unsigned char*)cu_currPyr_8u_r.levels[2].planes[0].dev_ptr;
        unsigned char* cu_frame_g_level2 = (unsigned char*)cu_currPyr_8u_g.levels[2].planes[0].dev_ptr;
        unsigned char* cu_frame_b_level2 = (unsigned char*)cu_currPyr_8u_b.levels[2].planes[0].dev_ptr;
        
        unsigned char* o0_level0_curr_8u_image = level_0_grey_image_ptr;
        if (level0_iter_number){
			launch_kernal_combine_rgb_channel(nvx_rgb_level0_gpu_memory_ptr, cu_frame_r_level0, cu_frame_g_level0, cu_frame_b_level0);
			copy_device_to_device_memory(o0_level0_prev_8u_image, o0_level0_curr_8u_image, 512 * 512);
			nvxcuColorConvert(&nvx_rgb_level0_gpu_memory.base, &level_0_grey_image.base, NVXCU_COLOR_SPACE_DEFAULT, NVXCU_CHANNEL_RANGE_FULL, &cu_exec_stream_target.base);
		}
		
        unsigned char* o0_level1_curr_8u_image = level_1_grey_image_ptr;
        if (level1_iter_number){
			launch_kernal_combine_rgb_channel(nvx_rgb_level1_gpu_memory_ptr, cu_frame_r_level1, cu_frame_g_level1, cu_frame_b_level1);
			copy_device_to_device_memory(o0_level1_prev_8u_image, o0_level1_curr_8u_image, 256 * 512);
			nvxcuColorConvert(&nvx_rgb_level1_gpu_memory.base, &level_1_grey_image.base, NVXCU_COLOR_SPACE_DEFAULT, NVXCU_CHANNEL_RANGE_FULL, &cu_exec_stream_target.base);
		}
		
        unsigned char* o0_level2_curr_8u_image = level_2_grey_image_ptr;
        if (level2_iter_number){
			launch_kernal_combine_rgb_channel(nvx_rgb_level2_gpu_memory_ptr, cu_frame_r_level2, cu_frame_g_level2, cu_frame_b_level2);
			copy_device_to_device_memory(o0_level2_prev_8u_image, o0_level2_curr_8u_image, 128 * 512);
			nvxcuColorConvert(&nvx_rgb_level2_gpu_memory.base, &level_2_grey_image.base, NVXCU_COLOR_SPACE_DEFAULT, NVXCU_CHANNEL_RANGE_FULL, &cu_exec_stream_target.base);
		}
		
		// start from level 2 pyramid
		if (level2_iter_number){
			/// use level 2 framebuffer
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_level2_o0);
		
			/// set render image size
			glViewport(0, 0, 128, 128);
		
			/// enable depth test(without this, we can't get depth value from openGL)
			glEnable(GL_DEPTH_TEST);
		
			/// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			/// set our shader and drawer
			o0_model_drawer.use();
			o0_model_drawer.setMat4("view", realworld_camera_view_matrix);
			o0_model_drawer.setMat4("projection", level2_projection_matrix);
			o0_model_drawer.unuse();
		}
		
		for (int iter = 0; iter!= level2_iter_number; iter++){
			if (o0_render_key_pressed){
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
				/// render object 0
				o0_model_drawer.use();
				o0_model_drawer.setMat4("model", o0_SE3_matrix);
				o0_model.Draw();
				o0_model_drawer.unuse();
			}
			
			if (o0_render_key_pressed && o0_track_key_pressed){
				{
					// Get openGL color buffer and map to cuda memory
					cudaArray_t Arr_color;
					cudaGraphicsMapResources(1, &o0_level2_cuda_opengl_color_buffer_resource, 0);
					cudaGraphicsSubResourceGetMappedArray(&Arr_color, o0_level2_cuda_opengl_color_buffer_resource, 0, 0);
					cudaMemcpy2DFromArray(o0_level2_opengl_color_buffer_gpu, 128 * 4, Arr_color, 0, 0, 128 * 4, 128, cudaMemcpyDeviceToDevice);
					cudaGraphicsUnmapResources(1, &o0_level2_cuda_opengl_color_buffer_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
				
					// Get openGL depth buffer and map to cuda memory
					cudaArray_t Arr_depth;
					cudaGraphicsMapResources(1, &o0_level2_cuda_opengl_depth_buffer_resource, 0);
					cudaGraphicsSubResourceGetMappedArray(&Arr_depth, o0_level2_cuda_opengl_depth_buffer_resource, 0, 0);
					cudaMemcpy2DFromArray(o0_level2_opengl_depth_buffer_gpu, 128 * 4, Arr_depth, 0, 0, 128 * 4, 128, cudaMemcpyDeviceToDevice);
					cudaGraphicsUnmapResources(1, &o0_level2_cuda_opengl_depth_buffer_resource, 0);
				}
				
				// don't know the reason, 
				// but this is needed because the noise?? from openGL render image
				// [you can compare 'o0_level2_render_8u_mask' and 'o0_level2_opengl_color_buffer_gpu' yourself]
				launch_kernal_image_binary(o0_level2_render_8u_mask, o0_level2_opengl_color_buffer_gpu, 128, 128, 10, 2);
					

				// update histogram
				if (new_frame_come){
					new_frame_come = false;
					launch_kernal_calculate_histogram(histogram_learning_param_f, 
													  histogram_learning_param_b, 
													  nvx_rgb_level2_gpu_memory_ptr, 
													  o0_level2_render_8u_mask, 
													  o0_histogram_f_notNormalize, 
													  o0_histogram_b_notNormalize, 
													  o0_histogram_f_Normalize,
													  o0_histogram_b_Normalize, 
													  o0_histogramAreas_f_b, 
													  128,  // height
													  512,  //weight
													  2, //level
													  o0_histogram_initialize);
													  
					if (o0_histogram_initialize == 0) o0_histogram_initialize = 1;
				}
				
				/// calculate distance-transform image
				// TODO : Implement this in multi-thread in CPU.[cost > 5 [ms], give-up]
				// TODO : test cpu version of henjja
				
				// TODO  the dimension of gaussian pyramid image need check!
				// i think this func is work now.
				launch_raycast_sdf_kernal(o0_level2_dt_image, 
										  o0_level2_dt_pos_x_image, 
										  o0_level2_dt_pos_y_image,
										  o0_level2_render_8u_mask, 
										  o0_level2_render_8u_mask, 
										  128,  // height
										  128,  // width
										  2, // level
										  pre_set_positive,
										  pre_set_negitive); 
				
				/// calculate jacobian matrix
				// Get depth data then upload to GPU
				//glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);

				launch_kernal_process_JACOBIN_Proposed(o0_level2_jacobian_0, o0_level2_jacobian_1, o0_level2_jacobian_2, o0_level2_jacobian_3, o0_level2_jacobian_4, o0_level2_jacobian_5,
													   o0_level2_hessian_00, o0_level2_hessian_01, o0_level2_hessian_02, o0_level2_hessian_03, o0_level2_hessian_04, o0_level2_hessian_05,
													   o0_level2_hessian_11, o0_level2_hessian_12, o0_level2_hessian_13, o0_level2_hessian_14, o0_level2_hessian_15, 
													   o0_level2_hessian_22, o0_level2_hessian_23, o0_level2_hessian_24, o0_level2_hessian_25,
													   o0_level2_hessian_33, o0_level2_hessian_34, o0_level2_hessian_35,
													   o0_level2_hessian_44, o0_level2_hessian_45,
													   o0_level2_hessian_55, 
													   o0_contour_energy_param, 
													   o0_contour_energy_weight,
													   o0_texture_energy_param,
													   o0_texture_energy_weight, // 0.006f, 0.1f for blancing energy.
													   o0_level2_dt_image,
													   o0_level2_dt_pos_x_image, o0_level2_dt_pos_y_image,
													   o0_level2_opengl_depth_buffer_gpu,
													   gpu_memory_residual_image,
													   o0_level2_curr_8u_image, 
													   o0_level2_prev_8u_image, // prev image
													   nvx_rgb_level2_gpu_memory_ptr, 
													   level2_camera_matrix_cuda, 
													   level2_camera_matrix_inverse_cuda, 
													   o0_histogram_f_Normalize, 
													   o0_histogram_b_Normalize, 
													   zf, zn, 512, 128, 2);	
				
				
				/// redunction for hessian matrix
				launch_kernal_reduction_multi_array(o0_level2_jacobian_0, o0_level2_jacobian_1, o0_level2_jacobian_2, o0_level2_jacobian_3, o0_level2_jacobian_4, o0_level2_jacobian_5,
													   o0_level2_hessian_00, o0_level2_hessian_01, o0_level2_hessian_02, o0_level2_hessian_03, o0_level2_hessian_04, o0_level2_hessian_05,
													   o0_level2_hessian_11, o0_level2_hessian_12, o0_level2_hessian_13, o0_level2_hessian_14, o0_level2_hessian_15, 
													   o0_level2_hessian_22, o0_level2_hessian_23, o0_level2_hessian_24, o0_level2_hessian_25,
													   o0_level2_hessian_33, o0_level2_hessian_34, o0_level2_hessian_35,
													   o0_level2_hessian_44, o0_level2_hessian_45,
													   o0_level2_hessian_55,
													   o0_level2_jacobian_0, o0_level2_jacobian_1, o0_level2_jacobian_2, o0_level2_jacobian_3, o0_level2_jacobian_4, o0_level2_jacobian_5,
													   o0_level2_hessian_00, o0_level2_hessian_01, o0_level2_hessian_02, o0_level2_hessian_03, o0_level2_hessian_04, o0_level2_hessian_05,
													   o0_level2_hessian_11, o0_level2_hessian_12, o0_level2_hessian_13, o0_level2_hessian_14, o0_level2_hessian_15, 
													   o0_level2_hessian_22, o0_level2_hessian_23, o0_level2_hessian_24, o0_level2_hessian_25,
													   o0_level2_hessian_33, o0_level2_hessian_34, o0_level2_hessian_35,
													   o0_level2_hessian_44, o0_level2_hessian_45,
													   o0_level2_hessian_55,
													   128 * 128,  // reduction size
													   2); // level
													
				launch_kernal_merge_result_matrix(o0_jacobian_hessian_data, 
												  o0_level2_jacobian_0, o0_level2_jacobian_1, o0_level2_jacobian_2, o0_level2_jacobian_3, o0_level2_jacobian_4, o0_level2_jacobian_5,
												  o0_level2_hessian_00, o0_level2_hessian_01, o0_level2_hessian_02, o0_level2_hessian_03, o0_level2_hessian_04, o0_level2_hessian_05,
												  o0_level2_hessian_11, o0_level2_hessian_12, o0_level2_hessian_13, o0_level2_hessian_14, o0_level2_hessian_15, 
												  o0_level2_hessian_22, o0_level2_hessian_23, o0_level2_hessian_24, o0_level2_hessian_25,
												  o0_level2_hessian_33, o0_level2_hessian_34, o0_level2_hessian_35,
												  o0_level2_hessian_44, o0_level2_hessian_45,
												  o0_level2_hessian_55);

				/// copy to cpu memory
				copy_to_host_memory(&jacobian_hessian_cpu_memory[0], o0_jacobian_hessian_data, 27 * sizeof(float));
			
				// assign jacobian
				jacobin_vector_ptr[0] = jacobian_hessian_cpu_memory[0];
				jacobin_vector_ptr[1] = jacobian_hessian_cpu_memory[1];
				jacobin_vector_ptr[2] = jacobian_hessian_cpu_memory[2]; 
				jacobin_vector_ptr[3] = jacobian_hessian_cpu_memory[3];
				jacobin_vector_ptr[4] = jacobian_hessian_cpu_memory[4];
				jacobin_vector_ptr[5] = jacobian_hessian_cpu_memory[5];
		
				// assign hessian row1
				hessian_ptr[0] = jacobian_hessian_cpu_memory[6];
				hessian_ptr[1] = jacobian_hessian_cpu_memory[7];
				hessian_ptr[2] = jacobian_hessian_cpu_memory[8];
				hessian_ptr[3] = jacobian_hessian_cpu_memory[9];
				hessian_ptr[4] = jacobian_hessian_cpu_memory[10];
				hessian_ptr[5] = jacobian_hessian_cpu_memory[11];
		
				// assign hessian row2
				hessian_ptr[6] = jacobian_hessian_cpu_memory[7];
				hessian_ptr[7] = jacobian_hessian_cpu_memory[12];
				hessian_ptr[8] = jacobian_hessian_cpu_memory[13];
				hessian_ptr[9] = jacobian_hessian_cpu_memory[14];
				hessian_ptr[10] = jacobian_hessian_cpu_memory[15];
				hessian_ptr[11] = jacobian_hessian_cpu_memory[16];
		
				// assign hessian row3
				hessian_ptr[12] = jacobian_hessian_cpu_memory[8];
				hessian_ptr[13] = jacobian_hessian_cpu_memory[13];
				hessian_ptr[14] = jacobian_hessian_cpu_memory[17];
				hessian_ptr[15] = jacobian_hessian_cpu_memory[18];
				hessian_ptr[16] = jacobian_hessian_cpu_memory[19];
				hessian_ptr[17] = jacobian_hessian_cpu_memory[20];
		
				// assign hessian row4
				hessian_ptr[18] = jacobian_hessian_cpu_memory[9];
				hessian_ptr[19] = jacobian_hessian_cpu_memory[14];
				hessian_ptr[20] = jacobian_hessian_cpu_memory[18];
				hessian_ptr[21] = jacobian_hessian_cpu_memory[21];
				hessian_ptr[22] = jacobian_hessian_cpu_memory[22];
				hessian_ptr[23] = jacobian_hessian_cpu_memory[23];
		
				// assign hessian row5
				hessian_ptr[24] = jacobian_hessian_cpu_memory[10];
				hessian_ptr[25] = jacobian_hessian_cpu_memory[15];
				hessian_ptr[26] = jacobian_hessian_cpu_memory[19];
				hessian_ptr[27] = jacobian_hessian_cpu_memory[22];
				hessian_ptr[28] = jacobian_hessian_cpu_memory[24];
				hessian_ptr[29] = jacobian_hessian_cpu_memory[25];
		
				// assign hessian row6
				hessian_ptr[30] = jacobian_hessian_cpu_memory[11];
				hessian_ptr[31] = jacobian_hessian_cpu_memory[16];
				hessian_ptr[32] = jacobian_hessian_cpu_memory[20];
				hessian_ptr[33] = jacobian_hessian_cpu_memory[23];
				hessian_ptr[34] = jacobian_hessian_cpu_memory[25];
				hessian_ptr[35] = jacobian_hessian_cpu_memory[26];
				
				// Leverberg-Maqd method
				hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
				hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
				hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
				hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
				hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
				hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
				/// solve the system use cholesky inverse calculation
				cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);

				/////////////////////////////////////////
				//////////// MAP se3 -> SE3 /////////////
				/////////////////////////////////////////
				TooN::Vector<6> v = TooN::makeVector(twist_ptr[3], twist_ptr[4], twist_ptr[5], twist_ptr[0], twist_ptr[1], twist_ptr[2]); // first 3-elements is translation, then is rotation 
				auto rotation = TooN::SE3<>::exp(v).get_rotation().get_matrix();
				auto translation = TooN::SE3<>::exp(v).get_translation();
				
				update[0][0] = rotation[0][0];
				update[0][1] = rotation[1][0];
				update[0][2] = rotation[2][0];
				update[0][3] = 0.0f;
		
				update[1][0] = rotation[0][1];
				update[1][1] = rotation[1][1];
				update[1][2] = rotation[2][1];
				update[1][3] = 0.0f;
			
				update[2][0] = rotation[0][2];
				update[2][1] = rotation[1][2];
				update[2][2] = rotation[2][2];
				update[2][3] = 0.0f;
		
				update[3][0] = translation[0];
				update[3][1] = translation[1];
				update[3][2] = translation[2];
				update[3][3] = 1.0f;
				
				// KEY update for next frame
				o0_SE3_matrix = update * o0_SE3_matrix;
			}
		}
		
		///////////////////////////////////////////////////////////////
		// level 1 pyramid
		if (level1_iter_number){
			/// use level 1 framebuffer
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_level1_o0);
		
			/// set render image size
			glViewport(0, 0, 256, 256);
		
			/// enable depth test(without this, we can't get depth value from openGL)
			glEnable(GL_DEPTH_TEST);
		
			/// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			/// set our shader and drawer
			o0_model_drawer.use();
			o0_model_drawer.setMat4("view", realworld_camera_view_matrix);
			o0_model_drawer.setMat4("projection", level1_projection_matrix);
			o0_model_drawer.unuse();
		}
		
		for (int iter = 0; iter!= level1_iter_number; iter++){
			if (o0_render_key_pressed){
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
				/// render object 0
				o0_model_drawer.use();
				o0_model_drawer.setMat4("model", o0_SE3_matrix);
				o0_model.Draw();
				o0_model_drawer.unuse();
			}
			
			if (o0_render_key_pressed && o0_track_key_pressed){
				{
					// Get openGL color buffer and map to cuda memory
					cudaArray_t Arr_color;
					cudaGraphicsMapResources(1, &o0_level1_cuda_opengl_color_buffer_resource, 0);
					cudaGraphicsSubResourceGetMappedArray(&Arr_color, o0_level1_cuda_opengl_color_buffer_resource, 0, 0);
					cudaMemcpy2DFromArray(o0_level1_opengl_color_buffer_gpu, 256 * 4, Arr_color, 0, 0, 256 * 4, 256, cudaMemcpyDeviceToDevice);
					cudaGraphicsUnmapResources(1, &o0_level1_cuda_opengl_color_buffer_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
				
					// Get openGL depth buffer and map to cuda memory
					cudaArray_t Arr_depth;
					cudaGraphicsMapResources(1, &o0_level1_cuda_opengl_depth_buffer_resource, 0);
					cudaGraphicsSubResourceGetMappedArray(&Arr_depth, o0_level1_cuda_opengl_depth_buffer_resource, 0, 0);
					cudaMemcpy2DFromArray(o0_level1_opengl_depth_buffer_gpu, 256 * 4, Arr_depth, 0, 0, 256 * 4, 256, cudaMemcpyDeviceToDevice);
					cudaGraphicsUnmapResources(1, &o0_level1_cuda_opengl_depth_buffer_resource, 0);
				}
				
				// don't know the reason, 
				// but this is needed because the noise?? from openGL render image
				// [you can compare 'o0_level2_render_8u_mask' and 'o0_level2_opengl_color_buffer_gpu' yourself]
				launch_kernal_image_binary(o0_level1_render_8u_mask, o0_level1_opengl_color_buffer_gpu, 256, 256, 10, 1);
					

				// update histogram
				if (new_frame_come){
					new_frame_come = false;
					launch_kernal_calculate_histogram(histogram_learning_param_f, 
													  histogram_learning_param_b, 
													  nvx_rgb_level1_gpu_memory_ptr, 
													  o0_level1_render_8u_mask, 
													  o0_histogram_f_notNormalize, 
													  o0_histogram_b_notNormalize, 
													  o0_histogram_f_Normalize,
													  o0_histogram_b_Normalize, 
													  o0_histogramAreas_f_b, 
													  256,  // height
													  512,  //weight
													  1, //level
													  o0_histogram_initialize);
													  
					if (o0_histogram_initialize == 0) o0_histogram_initialize = 1;
				}
				
				/// calculate distance-transform image
				// TODO : Implement this in multi-thread in CPU.[cost > 5 [ms], give-up]
				// TODO : test cpu version of henjja
				
				// TODO  the dimension of gaussian pyramid image need check!
				// i think this func is work now.
				launch_raycast_sdf_kernal(o0_level1_dt_image, 
										  o0_level1_dt_pos_x_image, 
										  o0_level1_dt_pos_y_image,
										  o0_level1_render_8u_mask, 
										  o0_level1_render_8u_mask, 
										  256,  // height
										  256,  // width
										  1, // level
										  pre_set_positive,
										  pre_set_negitive); 
				
				/// calculate jacobian matrix
				// Get depth data then upload to GPU
				//glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);

				launch_kernal_process_JACOBIN_Proposed(o0_level1_jacobian_0, o0_level1_jacobian_1, o0_level1_jacobian_2, o0_level1_jacobian_3, o0_level1_jacobian_4, o0_level1_jacobian_5,
													   o0_level1_hessian_00, o0_level1_hessian_01, o0_level1_hessian_02, o0_level1_hessian_03, o0_level1_hessian_04, o0_level1_hessian_05,
													   o0_level1_hessian_11, o0_level1_hessian_12, o0_level1_hessian_13, o0_level1_hessian_14, o0_level1_hessian_15, 
													   o0_level1_hessian_22, o0_level1_hessian_23, o0_level1_hessian_24, o0_level1_hessian_25,
													   o0_level1_hessian_33, o0_level1_hessian_34, o0_level1_hessian_35,
													   o0_level1_hessian_44, o0_level1_hessian_45,
													   o0_level1_hessian_55, 
													   o0_contour_energy_param, 
													   o0_contour_energy_weight,
													   o0_texture_energy_param,
													   o0_texture_energy_weight, // 0.006f, 0.1f for blancing energy.
													   o0_level1_dt_image,
													   o0_level1_dt_pos_x_image, o0_level1_dt_pos_y_image,
													   o0_level1_opengl_depth_buffer_gpu,
													   gpu_memory_residual_image,
													   o0_level1_curr_8u_image, 
													   o0_level1_prev_8u_image, // prev image
													   nvx_rgb_level1_gpu_memory_ptr, 
													   level1_camera_matrix_cuda, 
													   level1_camera_matrix_inverse_cuda, 
													   o0_histogram_f_Normalize, 
													   o0_histogram_b_Normalize, 
													   zf, zn, 512, 256, 1);	
				
				
				/// redunction for hessian matrix
				launch_kernal_reduction_multi_array(o0_level1_jacobian_0, o0_level1_jacobian_1, o0_level1_jacobian_2, o0_level1_jacobian_3, o0_level1_jacobian_4, o0_level1_jacobian_5,
													   o0_level1_hessian_00, o0_level1_hessian_01, o0_level1_hessian_02, o0_level1_hessian_03, o0_level1_hessian_04, o0_level1_hessian_05,
													   o0_level1_hessian_11, o0_level1_hessian_12, o0_level1_hessian_13, o0_level1_hessian_14, o0_level1_hessian_15, 
													   o0_level1_hessian_22, o0_level1_hessian_23, o0_level1_hessian_24, o0_level1_hessian_25,
													   o0_level1_hessian_33, o0_level1_hessian_34, o0_level1_hessian_35,
													   o0_level1_hessian_44, o0_level1_hessian_45,
													   o0_level1_hessian_55,
													   o0_level1_jacobian_0, o0_level1_jacobian_1, o0_level1_jacobian_2, o0_level1_jacobian_3, o0_level1_jacobian_4, o0_level1_jacobian_5,
													   o0_level1_hessian_00, o0_level1_hessian_01, o0_level1_hessian_02, o0_level1_hessian_03, o0_level1_hessian_04, o0_level1_hessian_05,
													   o0_level1_hessian_11, o0_level1_hessian_12, o0_level1_hessian_13, o0_level1_hessian_14, o0_level1_hessian_15, 
													   o0_level1_hessian_22, o0_level1_hessian_23, o0_level1_hessian_24, o0_level1_hessian_25,
													   o0_level1_hessian_33, o0_level1_hessian_34, o0_level1_hessian_35,
													   o0_level1_hessian_44, o0_level1_hessian_45,
													   o0_level1_hessian_55,
													   256 * 256,  // reduction size
													   1); // level
													
				launch_kernal_merge_result_matrix(o0_jacobian_hessian_data, 
												  o0_level1_jacobian_0, o0_level1_jacobian_1, o0_level1_jacobian_2, o0_level1_jacobian_3, o0_level1_jacobian_4, o0_level1_jacobian_5,
												  o0_level1_hessian_00, o0_level1_hessian_01, o0_level1_hessian_02, o0_level1_hessian_03, o0_level1_hessian_04, o0_level1_hessian_05,
												  o0_level1_hessian_11, o0_level1_hessian_12, o0_level1_hessian_13, o0_level1_hessian_14, o0_level1_hessian_15, 
												  o0_level1_hessian_22, o0_level1_hessian_23, o0_level1_hessian_24, o0_level1_hessian_25,
												  o0_level1_hessian_33, o0_level1_hessian_34, o0_level1_hessian_35,
												  o0_level1_hessian_44, o0_level1_hessian_45,
												  o0_level1_hessian_55);

				/// copy to cpu memory
				copy_to_host_memory(&jacobian_hessian_cpu_memory[0], o0_jacobian_hessian_data, 27 * sizeof(float));
			
				// assign jacobian
				jacobin_vector_ptr[0] = jacobian_hessian_cpu_memory[0];
				jacobin_vector_ptr[1] = jacobian_hessian_cpu_memory[1];
				jacobin_vector_ptr[2] = jacobian_hessian_cpu_memory[2]; 
				jacobin_vector_ptr[3] = jacobian_hessian_cpu_memory[3];
				jacobin_vector_ptr[4] = jacobian_hessian_cpu_memory[4];
				jacobin_vector_ptr[5] = jacobian_hessian_cpu_memory[5];
		
				// assign hessian row1
				hessian_ptr[0] = jacobian_hessian_cpu_memory[6];
				hessian_ptr[1] = jacobian_hessian_cpu_memory[7];
				hessian_ptr[2] = jacobian_hessian_cpu_memory[8];
				hessian_ptr[3] = jacobian_hessian_cpu_memory[9];
				hessian_ptr[4] = jacobian_hessian_cpu_memory[10];
				hessian_ptr[5] = jacobian_hessian_cpu_memory[11];
		
				// assign hessian row2
				hessian_ptr[6] = jacobian_hessian_cpu_memory[7];
				hessian_ptr[7] = jacobian_hessian_cpu_memory[12];
				hessian_ptr[8] = jacobian_hessian_cpu_memory[13];
				hessian_ptr[9] = jacobian_hessian_cpu_memory[14];
				hessian_ptr[10] = jacobian_hessian_cpu_memory[15];
				hessian_ptr[11] = jacobian_hessian_cpu_memory[16];
		
				// assign hessian row3
				hessian_ptr[12] = jacobian_hessian_cpu_memory[8];
				hessian_ptr[13] = jacobian_hessian_cpu_memory[13];
				hessian_ptr[14] = jacobian_hessian_cpu_memory[17];
				hessian_ptr[15] = jacobian_hessian_cpu_memory[18];
				hessian_ptr[16] = jacobian_hessian_cpu_memory[19];
				hessian_ptr[17] = jacobian_hessian_cpu_memory[20];
		
				// assign hessian row4
				hessian_ptr[18] = jacobian_hessian_cpu_memory[9];
				hessian_ptr[19] = jacobian_hessian_cpu_memory[14];
				hessian_ptr[20] = jacobian_hessian_cpu_memory[18];
				hessian_ptr[21] = jacobian_hessian_cpu_memory[21];
				hessian_ptr[22] = jacobian_hessian_cpu_memory[22];
				hessian_ptr[23] = jacobian_hessian_cpu_memory[23];
		
				// assign hessian row5
				hessian_ptr[24] = jacobian_hessian_cpu_memory[10];
				hessian_ptr[25] = jacobian_hessian_cpu_memory[15];
				hessian_ptr[26] = jacobian_hessian_cpu_memory[19];
				hessian_ptr[27] = jacobian_hessian_cpu_memory[22];
				hessian_ptr[28] = jacobian_hessian_cpu_memory[24];
				hessian_ptr[29] = jacobian_hessian_cpu_memory[25];
		
				// assign hessian row6
				hessian_ptr[30] = jacobian_hessian_cpu_memory[11];
				hessian_ptr[31] = jacobian_hessian_cpu_memory[16];
				hessian_ptr[32] = jacobian_hessian_cpu_memory[20];
				hessian_ptr[33] = jacobian_hessian_cpu_memory[23];
				hessian_ptr[34] = jacobian_hessian_cpu_memory[25];
				hessian_ptr[35] = jacobian_hessian_cpu_memory[26];
				
				// Leverberg-Maqd method
				hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
				hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
				hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
				hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
				hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
				hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
				/// solve the system use cholesky inverse calculation
				cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);

				/////////////////////////////////////////
				//////////// MAP se3 -> SE3 /////////////
				/////////////////////////////////////////
				TooN::Vector<6> v = TooN::makeVector(twist_ptr[3], twist_ptr[4], twist_ptr[5], twist_ptr[0], twist_ptr[1], twist_ptr[2]); // first 3-elements is translation, then is rotation 
				auto rotation = TooN::SE3<>::exp(v).get_rotation().get_matrix();
				auto translation = TooN::SE3<>::exp(v).get_translation();
				
				update[0][0] = rotation[0][0];
				update[0][1] = rotation[1][0];
				update[0][2] = rotation[2][0];
				update[0][3] = 0.0f;
		
				update[1][0] = rotation[0][1];
				update[1][1] = rotation[1][1];
				update[1][2] = rotation[2][1];
				update[1][3] = 0.0f;
			
				update[2][0] = rotation[0][2];
				update[2][1] = rotation[1][2];
				update[2][2] = rotation[2][2];
				update[2][3] = 0.0f;
		
				update[3][0] = translation[0];
				update[3][1] = translation[1];
				update[3][2] = translation[2];
				update[3][3] = 1.0f;
				
				// KEY update for next frame
				o0_SE3_matrix = update * o0_SE3_matrix;
			}
		}
		
		// this code is only for result visuliazation
		if (!level0_iter_number && o0_render_key_pressed){
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_level0_o0);
		
			/// set render image size
			glViewport(0, 0, 512, 512);
		
			/// enable depth test(without this, we can't get depth value from openGL)
			glEnable(GL_DEPTH_TEST);
		
			/// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			/// set our shader and drawer
			o0_model_drawer.use();
			o0_model_drawer.setMat4("view", realworld_camera_view_matrix);
			o0_model_drawer.setMat4("projection", level0_projection_matrix);
			o0_model_drawer.unuse();
		
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
			/// render object 0
			o0_model_drawer.use();
			o0_model_drawer.setMat4("model", o0_SE3_matrix);
			o0_model.Draw();
			o0_model_drawer.unuse();
				
			{
				// Get openGL color buffer and map to cuda memory
				cudaArray_t Arr_color;
				cudaGraphicsMapResources(1, &o0_level0_cuda_opengl_color_buffer_resource, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_color, o0_level0_cuda_opengl_color_buffer_resource, 0, 0);
				cudaMemcpy2DFromArray(o0_level0_opengl_color_buffer_gpu, 512 * 4, Arr_color, 0, 0, 512 * 4, 512, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &o0_level0_cuda_opengl_color_buffer_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
			}
		}
		

		///////////////////////////////////////////////////////////////
		// level 0 pyramid
		// TODO : dont know why, but this level is not work!
		if (level0_iter_number){
			/// use level 1 framebuffer
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_level0_o0);
		
			/// set render image size
			glViewport(0, 0, 512, 512);
		
			/// enable depth test(without this, we can't get depth value from openGL)
			glEnable(GL_DEPTH_TEST);
		
			/// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			/// set our shader and drawer
			o0_model_drawer.use();
			o0_model_drawer.setMat4("view", realworld_camera_view_matrix);
			o0_model_drawer.setMat4("projection", level0_projection_matrix);
			o0_model_drawer.unuse();
		}
		
		for (int iter = 0; iter!= level0_iter_number; iter++){
			if (o0_render_key_pressed){
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
				/// render object 0
				o0_model_drawer.use();
				o0_model_drawer.setMat4("model", o0_SE3_matrix);
				o0_model.Draw();
				o0_model_drawer.unuse();
				
				{
					// Get openGL color buffer and map to cuda memory
					cudaArray_t Arr_color;
					cudaGraphicsMapResources(1, &o0_level0_cuda_opengl_color_buffer_resource, 0);
					cudaGraphicsSubResourceGetMappedArray(&Arr_color, o0_level0_cuda_opengl_color_buffer_resource, 0, 0);
					cudaMemcpy2DFromArray(o0_level0_opengl_color_buffer_gpu, 512 * 4, Arr_color, 0, 0, 512 * 4, 512, cudaMemcpyDeviceToDevice);
					cudaGraphicsUnmapResources(1, &o0_level0_cuda_opengl_color_buffer_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
				
					// Get openGL depth buffer and map to cuda memory
					cudaArray_t Arr_depth;
					cudaGraphicsMapResources(1, &o0_level0_cuda_opengl_depth_buffer_resource, 0);
					cudaGraphicsSubResourceGetMappedArray(&Arr_depth, o0_level0_cuda_opengl_depth_buffer_resource, 0, 0);      
					cudaMemcpy2DFromArray(o0_level0_opengl_depth_buffer_gpu, 512 * 4, Arr_depth, 0, 0, 512 * 4, 512, cudaMemcpyDeviceToDevice);
					cudaGraphicsUnmapResources(1, &o0_level0_cuda_opengl_depth_buffer_resource, 0);
				}
				
				// don't know the reason, 
				// but this is needed because the noise?? from openGL render image
				// [you can compare 'o0_level2_render_8u_mask' and 'o0_level2_opengl_color_buffer_gpu' yourself]
				launch_kernal_image_binary(o0_level0_render_8u_mask, o0_level0_opengl_color_buffer_gpu, 512, 512, 10, 0);
			}
			
			//copy_to_host_memory(image2_ptr, (unsigned char*)o0_level0_opengl_depth_buffer_gpu, 512 * 512 * 3);

			
			if (o0_render_key_pressed && o0_track_key_pressed){
				// update histogram
				if (new_frame_come){
					new_frame_come = false;
					launch_kernal_calculate_histogram(histogram_learning_param_f, 
													  histogram_learning_param_b, 
													  nvx_rgb_level0_gpu_memory_ptr, 
													  o0_level0_render_8u_mask, 
													  o0_histogram_f_notNormalize, 
													  o0_histogram_b_notNormalize, 
													  o0_histogram_f_Normalize,
													  o0_histogram_b_Normalize, 
													  o0_histogramAreas_f_b, 
													  512,  // height
													  512,  //weight
													  0, //level
													  o0_histogram_initialize);
													  
					if (o0_histogram_initialize == 0) o0_histogram_initialize = 1;
				}
				
				/// calculate distance-transform image
				// TODO : Implement this in multi-thread in CPU.[cost > 5 [ms], give-up]
				// TODO : test cpu version of henjja
				
				// TODO  the dimension of gaussian pyramid image need check!
				// i think this func is work now.
				launch_raycast_sdf_kernal(o0_level0_dt_image, 
										  o0_level0_dt_pos_x_image, 
										  o0_level0_dt_pos_y_image,
										  o0_level0_render_8u_mask, 
										  o0_level0_render_8u_mask, 
										  512,  // height
										  512,  // width
										  0, // level
										  pre_set_positive,
										  pre_set_negitive); 
				
				/// calculate jacobian matrix
				// Get depth data then upload to GPU
				//glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);
				/*
				launch_kernal_process_JACOBIN_Proposed(o0_level0_jacobian_0, o0_level0_jacobian_1, o0_level0_jacobian_2, o0_level0_jacobian_3, o0_level0_jacobian_4, o0_level0_jacobian_5,
													   o0_level0_hessian_00, o0_level0_hessian_01, o0_level0_hessian_02, o0_level0_hessian_03, o0_level0_hessian_04, o0_level0_hessian_05,
													   o0_level0_hessian_11, o0_level0_hessian_12, o0_level0_hessian_13, o0_level0_hessian_14, o0_level0_hessian_15, 
													   o0_level0_hessian_22, o0_level0_hessian_23, o0_level0_hessian_24, o0_level0_hessian_25,
													   o0_level0_hessian_33, o0_level0_hessian_34, o0_level0_hessian_35,
													   o0_level0_hessian_44, o0_level0_hessian_45,
													   o0_level0_hessian_55, 
													   o0_contour_energy_param, 
													   o0_contour_energy_weight,
													   o0_texture_energy_param,
													   o0_texture_energy_weight, // 0.006f, 0.1f for blancing energy.
													   o0_level0_dt_image,
													   o0_level0_dt_pos_x_image, o0_level0_dt_pos_y_image,
													   o0_level0_opengl_depth_buffer_gpu,
													   gpu_memory_residual_image,
													   o0_level0_curr_8u_image, 
													   o0_level0_prev_8u_image, // prev image
													   nvx_rgb_level0_gpu_memory_ptr, 
													   level0_camera_matrix_cuda, 
													   level0_camera_matrix_inverse_cuda, 
													   o0_histogram_f_Normalize, 
													   o0_histogram_b_Normalize, 
													   zf, zn, 
													   512, 512, 
													   0); // level	
				*/
				
				launch_kernal_process_JACOBIN(o0_level0_jacobian_0, o0_level0_jacobian_1, o0_level0_jacobian_2, o0_level0_jacobian_3, o0_level0_jacobian_4, o0_level0_jacobian_5,
													   o0_level0_hessian_00, o0_level0_hessian_01, o0_level0_hessian_02, o0_level0_hessian_03, o0_level0_hessian_04, o0_level0_hessian_05,
													   o0_level0_hessian_11, o0_level0_hessian_12, o0_level0_hessian_13, o0_level0_hessian_14, o0_level0_hessian_15, 
													   o0_level0_hessian_22, o0_level0_hessian_23, o0_level0_hessian_24, o0_level0_hessian_25,
													   o0_level0_hessian_33, o0_level0_hessian_34, o0_level0_hessian_35,
													   o0_level0_hessian_44, o0_level0_hessian_45,
													   o0_level0_hessian_55, 
													   o0_contour_energy_param,
													   o0_level0_dt_image,
													   o0_level0_dt_pos_x_image, o0_level0_dt_pos_y_image,
													   o0_level0_opengl_depth_buffer_gpu,
													   nvx_rgb_level0_gpu_memory_ptr,
													   level0_camera_matrix_cuda, 
													   level0_camera_matrix_inverse_cuda, 
													   o0_histogram_f_Normalize, 
													   o0_histogram_b_Normalize, 
													   zf, zn, 
													   512, 512);
				
				
				/// redunction for hessian matrix
				launch_kernal_reduction_multi_array(o0_level0_jacobian_0, o0_level0_jacobian_1, o0_level0_jacobian_2, o0_level0_jacobian_3, o0_level0_jacobian_4, o0_level0_jacobian_5,
													o0_level0_hessian_00, o0_level0_hessian_01, o0_level0_hessian_02, o0_level0_hessian_03, o0_level0_hessian_04, o0_level0_hessian_05,
													o0_level0_hessian_11, o0_level0_hessian_12, o0_level0_hessian_13, o0_level0_hessian_14, o0_level0_hessian_15, 
													o0_level0_hessian_22, o0_level0_hessian_23, o0_level0_hessian_24, o0_level0_hessian_25,
													o0_level0_hessian_33, o0_level0_hessian_34, o0_level0_hessian_35,
													o0_level0_hessian_44, o0_level0_hessian_45,
													o0_level0_hessian_55,
													o0_level0_jacobian_0, o0_level0_jacobian_1, o0_level0_jacobian_2, o0_level0_jacobian_3, o0_level0_jacobian_4, o0_level0_jacobian_5,
													o0_level0_hessian_00, o0_level0_hessian_01, o0_level0_hessian_02, o0_level0_hessian_03, o0_level0_hessian_04, o0_level0_hessian_05,
													o0_level0_hessian_11, o0_level0_hessian_12, o0_level0_hessian_13, o0_level0_hessian_14, o0_level0_hessian_15, 
													o0_level0_hessian_22, o0_level0_hessian_23, o0_level0_hessian_24, o0_level0_hessian_25,
													o0_level0_hessian_33, o0_level0_hessian_34, o0_level0_hessian_35,
													o0_level0_hessian_44, o0_level0_hessian_45,
													o0_level0_hessian_55,
													512 * 512,  // reduction size
													0); // level
													
				launch_kernal_merge_result_matrix(o0_jacobian_hessian_data, 
												  o0_level0_jacobian_0, o0_level0_jacobian_1, o0_level0_jacobian_2, o0_level0_jacobian_3, o0_level0_jacobian_4, o0_level0_jacobian_5,
												  o0_level0_hessian_00, o0_level0_hessian_01, o0_level0_hessian_02, o0_level0_hessian_03, o0_level0_hessian_04, o0_level0_hessian_05,
												  o0_level0_hessian_11, o0_level0_hessian_12, o0_level0_hessian_13, o0_level0_hessian_14, o0_level0_hessian_15, 
												  o0_level0_hessian_22, o0_level0_hessian_23, o0_level0_hessian_24, o0_level0_hessian_25,
												  o0_level0_hessian_33, o0_level0_hessian_34, o0_level0_hessian_35,
												  o0_level0_hessian_44, o0_level0_hessian_45,
												  o0_level0_hessian_55);

				/// copy to cpu memory
				copy_to_host_memory(&jacobian_hessian_cpu_memory[0], o0_jacobian_hessian_data, 27 * sizeof(float));
			
				// assign jacobian
				jacobin_vector_ptr[0] = jacobian_hessian_cpu_memory[0];
				jacobin_vector_ptr[1] = jacobian_hessian_cpu_memory[1];
				jacobin_vector_ptr[2] = jacobian_hessian_cpu_memory[2]; 
				jacobin_vector_ptr[3] = jacobian_hessian_cpu_memory[3];
				jacobin_vector_ptr[4] = jacobian_hessian_cpu_memory[4];
				jacobin_vector_ptr[5] = jacobian_hessian_cpu_memory[5];
		
				// assign hessian row1
				hessian_ptr[0] = jacobian_hessian_cpu_memory[6];
				hessian_ptr[1] = jacobian_hessian_cpu_memory[7];
				hessian_ptr[2] = jacobian_hessian_cpu_memory[8];
				hessian_ptr[3] = jacobian_hessian_cpu_memory[9];
				hessian_ptr[4] = jacobian_hessian_cpu_memory[10];
				hessian_ptr[5] = jacobian_hessian_cpu_memory[11];
		
				// assign hessian row2
				hessian_ptr[6] = jacobian_hessian_cpu_memory[7];
				hessian_ptr[7] = jacobian_hessian_cpu_memory[12];
				hessian_ptr[8] = jacobian_hessian_cpu_memory[13];
				hessian_ptr[9] = jacobian_hessian_cpu_memory[14];
				hessian_ptr[10] = jacobian_hessian_cpu_memory[15];
				hessian_ptr[11] = jacobian_hessian_cpu_memory[16];
		
				// assign hessian row3
				hessian_ptr[12] = jacobian_hessian_cpu_memory[8];
				hessian_ptr[13] = jacobian_hessian_cpu_memory[13];
				hessian_ptr[14] = jacobian_hessian_cpu_memory[17];
				hessian_ptr[15] = jacobian_hessian_cpu_memory[18];
				hessian_ptr[16] = jacobian_hessian_cpu_memory[19];
				hessian_ptr[17] = jacobian_hessian_cpu_memory[20];
		
				// assign hessian row4
				hessian_ptr[18] = jacobian_hessian_cpu_memory[9];
				hessian_ptr[19] = jacobian_hessian_cpu_memory[14];
				hessian_ptr[20] = jacobian_hessian_cpu_memory[18];
				hessian_ptr[21] = jacobian_hessian_cpu_memory[21];
				hessian_ptr[22] = jacobian_hessian_cpu_memory[22];
				hessian_ptr[23] = jacobian_hessian_cpu_memory[23];
		
				// assign hessian row5
				hessian_ptr[24] = jacobian_hessian_cpu_memory[10];
				hessian_ptr[25] = jacobian_hessian_cpu_memory[15];
				hessian_ptr[26] = jacobian_hessian_cpu_memory[19];
				hessian_ptr[27] = jacobian_hessian_cpu_memory[22];
				hessian_ptr[28] = jacobian_hessian_cpu_memory[24];
				hessian_ptr[29] = jacobian_hessian_cpu_memory[25];
		
				// assign hessian row6
				hessian_ptr[30] = jacobian_hessian_cpu_memory[11];
				hessian_ptr[31] = jacobian_hessian_cpu_memory[16];
				hessian_ptr[32] = jacobian_hessian_cpu_memory[20];
				hessian_ptr[33] = jacobian_hessian_cpu_memory[23];
				hessian_ptr[34] = jacobian_hessian_cpu_memory[25];
				hessian_ptr[35] = jacobian_hessian_cpu_memory[26];
				
				// Leverberg-Maqd method
				hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
				hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
				hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
				hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
				hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
				hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
				/// solve the system use cholesky inverse calculation
				cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);

				/////////////////////////////////////////
				//////////// MAP se3 -> SE3 /////////////
				/////////////////////////////////////////
				TooN::Vector<6> v = TooN::makeVector(twist_ptr[3], twist_ptr[4], twist_ptr[5], twist_ptr[0], twist_ptr[1], twist_ptr[2]); // first 3-elements is translation, then is rotation 
				auto rotation = TooN::SE3<>::exp(v).get_rotation().get_matrix();
				auto translation = TooN::SE3<>::exp(v).get_translation();
				
				update[0][0] = rotation[0][0];
				update[0][1] = rotation[1][0];
				update[0][2] = rotation[2][0];
				update[0][3] = 0.0f;
		
				update[1][0] = rotation[0][1];
				update[1][1] = rotation[1][1];
				update[1][2] = rotation[2][1];
				update[1][3] = 0.0f;
			
				update[2][0] = rotation[0][2];
				update[2][1] = rotation[1][2];
				update[2][2] = rotation[2][2];
				update[2][3] = 0.0f;
		
				update[3][0] = translation[0];
				update[3][1] = translation[1];
				update[3][2] = translation[2];
				update[3][3] = 1.0f;
				
				// KEY update for next frame
				o0_SE3_matrix = update * o0_SE3_matrix;
			}
		}
			
		// measure time
		auto currentTime = glfwGetTime();
		std::cout<<"time cost is : "<< 1000 * (currentTime-start_time) <<" [ms]"<<std::endl;
		
		/////////////////////////////////////////
		//////// World Scene Frame Buffer ///////
		/////////////////////////////////////////
		glBindFramebuffer(GL_FRAMEBUFFER, fbo_world_scene);
		
		// modify view port
		glViewport(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		// enable depth test
		//glEnable(GL_DEPTH_TEST);
		
		// render mode
		glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
		// ------
		glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		/// render original axis
		glLineWidth(4.5f);
		
		// update view matrix
		visualize_camera_view_matrix = openGL_target_camera.GetViewMatrix();
		
		// render world axis
		axis_drawer.use();
		axis_drawer.setMat4("model", glm::mat4(1.0f));
		axis_drawer.setMat4("view", visualize_camera_view_matrix);
		original_axis.Draw();
		
		//glLineWidth(2.0f);
		// render object axis
		//axis_drawer.setMat4("model", glm::translate(object1_model_mat4, glm::vec3(0.0f, 0.0f, .2f)));
		//original_axis.Draw();
		axis_drawer.unuse();
		
		// render object model
		
		if (o0_render_key_pressed){
			o0_model_drawer.use();
			o0_model_drawer.setMat4("projection", level0_projection_matrix);
			o0_model_drawer.setMat4("view", visualize_camera_view_matrix);
			o0_model_drawer.setMat4("model", o0_SE3_matrix);
			o0_model.Draw();
			o0_model_drawer.unuse();
		}
		
		/////////////////////////////////////////
		////////// Default Frame Buffer /////////
		/////////////////////////////////////////
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		// modify view port
		glViewport(0, 0, width, height);
		
		// render
		glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// shader on
		screen_quad_drawer.use();
		screen_quad_drawer.setMat4("projection", glm::mat4(1.0f));
		screen_quad_drawer.setMat4("view", glm::mat4(1.0f));
		static glm::mat4 left_model_tran_mat4 = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -1.0f));
		screen_quad_drawer.setMat4("model", left_model_tran_mat4);
		
		// update left screen texture by write into CUDA memory
		launch_kernal_addweight(o0_level0_opengl_color_buffer_gpu, rgb24_image_cuda_memory_ptr, 0.3, 0.7, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		{
			// Map opengl texture to gpu resources, then copy result to opengl texture
			cudaArray_t Arr_color;
			cudaGraphicsMapResources(1, &cuda_overlay_camera_color_resource, 0);
			cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_overlay_camera_color_resource, 0, 0);
			cudaMemcpy2DToArray(Arr_color, 0, 0, o0_level0_opengl_color_buffer_gpu, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);

			// Unmap opengl texture from gpu resources
			cudaGraphicsUnmapResources(1, &cuda_overlay_camera_color_resource, 0);
		}
		
		// bind left screen tex (overlay texture)
		glBindTexture(GL_TEXTURE_2D, overlay_camera_image.Get_ID());
		
		// draw on default frame 
		left_quad.Draw();
		
		// bind right screen tex (framebuffer texture)
		glBindTexture(GL_TEXTURE_2D, world_scene_color_texture);
		
		right_quad.Draw();
		
		screen_quad_drawer.unuse();
		
		// sending result to matlab use Udp
		/*
		float result_send[12] = {0.0f};

		result_send[0] = object2_model_mat4[0][0];
		result_send[1] = object2_model_mat4[0][1];
		result_send[2] = object2_model_mat4[0][2];
			
		result_send[3] = object2_model_mat4[1][0];
		result_send[4] = object2_model_mat4[1][1];
		result_send[5] = object2_model_mat4[1][2];
			
		result_send[6] = object2_model_mat4[2][0];
		result_send[7] = object2_model_mat4[2][1];
		result_send[8] = object2_model_mat4[2][2];
			
		result_send[9] = object2_model_mat4[3][0];
		result_send[10] = object2_model_mat4[3][1];
		result_send[11] = object2_model_mat4[3][2];
		
		Udp_Engine::Get_handle().Send_to(result_send, 12, "127.0.0.1", 9989);
		*/
		//recording img in gpu memory
		/*
		if (0){
			static unsigned long offset_index = 0;
			if (offset_index != 4718592000){// [4718592000] = 15s * 400 * 512 * 512 * 3
				//memory_for_result_img = memory_for_result_img + offset_index * 512 * 512 * 4;
				//copy_to_host_memory(&memory_for_result_img[offset_index], cuda_data.device_memory_gl_cuda_interop_color_memory, 512 * 512 * 4);
				cudaMemcpy(&memory_for_result_img[offset_index], cuda_data.device_memory_camera_rgb_image, 512 * 512 * 3, cudaMemcpyDeviceToHost);
			}else{
				flag_recording_start = 0;
				break;
			}
			offset_index = offset_index + 512 * 512 * 3;
		}*/
		
		// -------------------------------------------------------------------------------
		glfwSwapBuffers(window);  
		glfwPollEvents();   
	}
	
	std::cout<<" Break the main loop. "<<std::endl;
	
	// release cuda memory
	free_device_memory(raw8_image_cuda_memory_ptr);
	free_device_memory(rgb24_image_cuda_memory_ptr);
	free_device_memory(gpu_memory_residual_image);
	
	free_device_memory(level0_camera_matrix_cuda);
	free_device_memory(level1_camera_matrix_cuda);
	free_device_memory(level2_camera_matrix_cuda);
	
	free_device_memory(level0_camera_matrix_inverse_cuda);
	free_device_memory(level1_camera_matrix_inverse_cuda);
	free_device_memory(level2_camera_matrix_inverse_cuda);
	
	free_device_memory(o0_level0_opengl_color_buffer_gpu);
	free_device_memory(o0_level0_opengl_depth_buffer_gpu);
	free_device_memory(o0_level1_opengl_color_buffer_gpu);
	free_device_memory(o0_level1_opengl_depth_buffer_gpu);
	free_device_memory(o0_level2_opengl_color_buffer_gpu);
	free_device_memory(o0_level2_opengl_depth_buffer_gpu);
	
	free_device_memory(o0_level0_render_8u_mask);
	free_device_memory(o0_level1_render_8u_mask);
	free_device_memory(o0_level2_render_8u_mask);
	
	free_device_memory(o0_level0_prev_8u_image);
	free_device_memory(o0_level1_prev_8u_image);
	free_device_memory(o0_level2_prev_8u_image);
	
	free_device_memory(o0_histogram_f_notNormalize);
	free_device_memory(o0_histogram_b_notNormalize);
	free_device_memory(o0_histogram_f_Normalize);
	free_device_memory(o0_histogram_b_Normalize);
	free_device_memory(o0_histogramAreas_f_b);
	
	free_device_memory(o0_level0_dt_image);
	free_device_memory(o0_level0_dt_pos_x_image);
	free_device_memory(o0_level0_dt_pos_y_image);
	free_device_memory(o0_level1_dt_image);
	free_device_memory(o0_level1_dt_pos_x_image);
	free_device_memory(o0_level1_dt_pos_y_image);
	free_device_memory(o0_level2_dt_image);
	free_device_memory(o0_level2_dt_pos_x_image);
	free_device_memory(o0_level2_dt_pos_y_image);
	
	// level 2
	free_device_memory(o0_level2_jacobian_0);
	free_device_memory(o0_level2_jacobian_1);
	free_device_memory(o0_level2_jacobian_2);
	free_device_memory(o0_level2_jacobian_3);
	free_device_memory(o0_level2_jacobian_4);
	free_device_memory(o0_level2_jacobian_5);
	
	free_device_memory(o0_level2_hessian_00);
	free_device_memory(o0_level2_hessian_01);
	free_device_memory(o0_level2_hessian_02);
	free_device_memory(o0_level2_hessian_03);
	free_device_memory(o0_level2_hessian_04);
	free_device_memory(o0_level2_hessian_05);
	
	free_device_memory(o0_level2_hessian_11);
	free_device_memory(o0_level2_hessian_12);
	free_device_memory(o0_level2_hessian_13);
	free_device_memory(o0_level2_hessian_14);
	free_device_memory(o0_level2_hessian_15);
	
	free_device_memory(o0_level2_hessian_22);
	free_device_memory(o0_level2_hessian_23);
	free_device_memory(o0_level2_hessian_24);
	free_device_memory(o0_level2_hessian_25);
	
	free_device_memory(o0_level2_hessian_33);
	free_device_memory(o0_level2_hessian_34);
	free_device_memory(o0_level2_hessian_35);
	
	free_device_memory(o0_level2_hessian_44);
	free_device_memory(o0_level2_hessian_45);
	
	free_device_memory(o0_level2_hessian_55);
	
	// level 1
	free_device_memory(o0_level1_jacobian_0);
	free_device_memory(o0_level1_jacobian_1);
	free_device_memory(o0_level1_jacobian_2);
	free_device_memory(o0_level1_jacobian_3);
	free_device_memory(o0_level1_jacobian_4);
	free_device_memory(o0_level1_jacobian_5);
	
	free_device_memory(o0_level1_hessian_00);
	free_device_memory(o0_level1_hessian_01);
	free_device_memory(o0_level1_hessian_02);
	free_device_memory(o0_level1_hessian_03);
	free_device_memory(o0_level1_hessian_04);
	free_device_memory(o0_level1_hessian_05);
	
	free_device_memory(o0_level1_hessian_11);
	free_device_memory(o0_level1_hessian_12);
	free_device_memory(o0_level1_hessian_13);
	free_device_memory(o0_level1_hessian_14);
	free_device_memory(o0_level1_hessian_15);
	
	free_device_memory(o0_level1_hessian_22);
	free_device_memory(o0_level1_hessian_23);
	free_device_memory(o0_level1_hessian_24);
	free_device_memory(o0_level1_hessian_25);
	
	free_device_memory(o0_level1_hessian_33);
	free_device_memory(o0_level1_hessian_34);
	free_device_memory(o0_level1_hessian_35);
	
	free_device_memory(o0_level1_hessian_44);
	free_device_memory(o0_level1_hessian_45);
	
	free_device_memory(o0_level1_hessian_55);
	
	
	// level 0
	free_device_memory(o0_level0_jacobian_0);
	free_device_memory(o0_level0_jacobian_1);
	free_device_memory(o0_level0_jacobian_2);
	free_device_memory(o0_level0_jacobian_3);
	free_device_memory(o0_level0_jacobian_4);
	free_device_memory(o0_level0_jacobian_5);
	
	free_device_memory(o0_level0_hessian_00);
	free_device_memory(o0_level0_hessian_01);
	free_device_memory(o0_level0_hessian_02);
	free_device_memory(o0_level0_hessian_03);
	free_device_memory(o0_level0_hessian_04);
	free_device_memory(o0_level0_hessian_05);
	
	free_device_memory(o0_level0_hessian_11);
	free_device_memory(o0_level0_hessian_12);
	free_device_memory(o0_level0_hessian_13);
	free_device_memory(o0_level0_hessian_14);
	free_device_memory(o0_level0_hessian_15);
	
	free_device_memory(o0_level0_hessian_22);
	free_device_memory(o0_level0_hessian_23);
	free_device_memory(o0_level0_hessian_24);
	free_device_memory(o0_level0_hessian_25);
	
	free_device_memory(o0_level0_hessian_33);
	free_device_memory(o0_level0_hessian_34);
	free_device_memory(o0_level0_hessian_35);
	
	free_device_memory(o0_level0_hessian_44);
	free_device_memory(o0_level0_hessian_45);
	
	free_device_memory(o0_level0_hessian_55);
	
	free_device_memory(o0_jacobian_hessian_data);
	
	free_device_memory(o0_level0_overlay_opengl_color_buffer_gpu);
	
	
	
	
	
	//for (int i = 0; i != 27; i++) cudaStreamDestroy(streams[i]);
	/*
	// post-processing for recording result
	std::cout<<" make the result vedio... "<<std::endl;
	
	cv::Mat result_vedio_img(512, 512, CV_8UC4);
	auto ptr_result_vedio_img = result_vedio_img.ptr<unsigned char>(0);
	
	cv::Mat rgb_vedio_img(512, 512, CV_8UC3);
	auto ptr_rgb_vedio_img = rgb_vedio_img.ptr<unsigned char>(0);
	
	// Define the codec and create VideoWriter object.The output is stored in 'outcpp.avi' file. 
	cv::VideoWriter video("outcpp.avi", CV_FOURCC('D', 'I', 'B', ' '), 30, cv::Size(512,512)); 
	
	for (int img_num = 0; img_num != 10 * (400); img_num++){
		// copy 1 frame to cv::Mat
		for (unsigned long i =0; i != 512 * 512 * 3; i++){
			unsigned long idx = img_num * 512 * 512 * 3 + i;
			ptr_result_vedio_img[i] = memory_for_result_img[idx];
		}
		
		for (unsigned int ii = 0; ii != 512 * 512; ii++){
			ptr_rgb_vedio_img[ii * 3] = ptr_result_vedio_img[ii * 3];
			ptr_rgb_vedio_img[ii * 3 + 1] = ptr_result_vedio_img[ii * 3 + 1];
			ptr_rgb_vedio_img[ii * 3 + 2] = ptr_result_vedio_img[ii * 3 + 2];
		}
		
		//cv::cvtColor(rgb_vedio_img, rgb_vedio_img, CV_RGB2BGR);
		
		// Write the frame into the file 'outcpp.avi'
		//video.write(rgb_vedio_img);
		video << rgb_vedio_img;
		
		// Display the resulting frame    
		cv::imshow( "Result video img", rgb_vedio_img );
  
		// Press  ESC on keyboard to  exit
		char c = (char)cv::waitKey(30);
		if( c == 27 ) break;
	}
	
	video.release();
	*/
	
	
	
	// Stop the camera
    printf("Stopping acquisition...\n");
	xiStopAcquisition(xiH);
	xiCloseDevice(xiH);
	
	// release cpu memory
	delete[] jacobian_hessian_cpu_memory;
	
	delete[] level0_camera_matrix;
	delete[] level1_camera_matrix;
	delete[] level2_camera_matrix;
	
	delete[] level0_camera_matrix_inverse;
	delete[] level1_camera_matrix_inverse;
	delete[] level2_camera_matrix_inverse;
	
	releaseImageU8(&nvx_rgb_level0_gpu_memory);
	releaseImageU8(&nvx_rgb_level1_gpu_memory);
	releaseImageU8(&nvx_rgb_level2_gpu_memory);
	
	releaseImageU8(&level_0_grey_image);
	releaseImageU8(&level_1_grey_image);
	releaseImageU8(&level_2_grey_image);
	
	//
    // Release NVXCU objects
    //

    for (nvxcu_tmp_buf_t * buf : { &cu_gauss_pyr_buf_ }){
		if (buf->dev_ptr != nullptr) {
			cudaFree(buf->dev_ptr);
            buf->dev_ptr = nullptr;
        }

        if (buf->host_ptr != nullptr) {
        cudaFreeHost(buf->host_ptr);
        buf->host_ptr = nullptr;
        }
    }


    for (nvxcu_pitch_linear_pyramid_t * pyramid : { &cu_currPyr_8u_r, &cu_currPyr_8u_g, &cu_currPyr_8u_b })
    {
		releasePyramid(pyramid);
    }

    //
    // Release the CUDA stream
    //

    cudaStreamDestroy(cu_exec_stream_target.stream);
    cu_exec_stream_target.stream = NULL;
}
  
void pwp3d::Destory_all(){

	cudaGraphicsUnregisterResource(o0_level0_cuda_opengl_color_buffer_resource);
	cudaGraphicsUnregisterResource(o0_level0_cuda_opengl_depth_buffer_resource);
	
	cudaGraphicsUnregisterResource(o0_level1_cuda_opengl_color_buffer_resource);
	cudaGraphicsUnregisterResource(o0_level1_cuda_opengl_depth_buffer_resource);
	
	cudaGraphicsUnregisterResource(o0_level2_cuda_opengl_color_buffer_resource);
	cudaGraphicsUnregisterResource(o0_level2_cuda_opengl_depth_buffer_resource);
	
	cudaGraphicsUnregisterResource(cuda_overlay_camera_color_resource);
}

void pwp3d::framebuffer_size_callback_impl(GLFWwindow* window, int width, int height){
	this -> width = width;
	this -> height = height;
	
	glViewport(0, 0, width, height);
	
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)CAMERA_IMAGE_HEIGHT)/((float)CAMERA_IMAGE_WIDTH);
	auto tan_window = ((float)height)/(((float)width)/2.0f);
	
	auto h_scale = 1.0f;
	auto w_scale = 1.0f;
	
	if(tan_image >= tan_window){
		auto useful_image_width = (float)height / tan_image;
		w_scale = useful_image_width / (((float)width)/2.0f);
	}else{
		auto useful_image_height = (float)width / 2.0 * tan_image;
		h_scale = useful_image_height / ((float)height);
	}
	
	/* left screen vertices, index */
	const std::vector<float> left_eye_quad_vertices = {-1.0f * w_scale, -1.0f * h_scale, -0.0f, 0.0f, 1.0f, //left_bottom
												-1.0f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 0.0f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 0.0f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> left_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* right screen vertices, index */
	const std::vector<float> right_eye_quad_vertices = {-0.0f * w_scale, -1.0f * h_scale, 0.0f, 0.0f, 1.0f, //left_bottom
												-0.0f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 1.0f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 1.0f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> right_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
																											
	
	left_quad.Init(left_eye_quad_vertices, left_eye_quad_index);
	right_quad.Init(right_eye_quad_vertices, right_eye_quad_index);
}

void pwp3d::processInput_impl(GLFWwindow* window){
	if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);
        
    if (glfwGetKey(window, GLFW_KEY_F1) == GLFW_PRESS){
		// check if FULLSCREEN MODE
		if (glfwGetWindowMonitor( window ) == nullptr){					
			// backup windwo position and window size
			glfwGetWindowPos( window, &pre_window_pos[0], &pre_window_pos[1] );
			glfwGetWindowSize( window, &pre_window_size[0], &pre_window_size[1] );
        
			// get reolution of monitor
			const GLFWvidmode * mode = glfwGetVideoMode(glfwGetPrimaryMonitor());
        
			// swithc to full screen
			glfwSetWindowMonitor( window, glfwGetPrimaryMonitor(), 0, 0, mode->width, mode->height, 0 );
		}
	}
	
	if (glfwGetKey(window, GLFW_KEY_F2) == GLFW_PRESS){
		glfwSetWindowMonitor( window, nullptr,  pre_window_pos[0], pre_window_pos[1], pre_window_size[0], pre_window_size[1], 0 );
	}
	
	if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS){
		
		if (o0_render_key_pressed){
			o0_render_key_pressed = 0;
			o0_track_key_pressed = 0;
			o0_SE3_matrix = glm::mat4(1.0f);
			o0_SE3_matrix = glm::translate(o0_SE3_matrix, glm::vec3(0.0, 0.0, 1000.0));; // driller
			o0_histogram_initialize = 0;
		}
		
		//object1_model_mat4 = glm::translate(object1_model_mat4, glm::vec3(-0.0f, .0f, 500.0f)); 
		//object1_model_mat4 = glm::rotate(object1_model_mat4, 3.1415926f, glm::vec3(0.0f, 0.0f, 1.0f));
	}
	
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){

	}
	
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS){
		
		// save img
		static int num = 1;
		
		if (num % 10 == 0){
		cv::Mat img_gray(512, 512, CV_8UC1);
		auto img_gray_ptr = img_gray.ptr<unsigned char>(0);
		
		cv::Mat img_mask(512, 512, CV_8UC1);
		auto img_mask_ptr = img_mask.ptr<unsigned char>(0);

		copy_to_host_memory(img_gray_ptr, ptr_01, 512 * 512);
		copy_to_host_memory(img_mask_ptr, ptr_00, 512 * 512);
		
		cv::imwrite("img_gray_" + std::to_string(num) + ".jpg", img_gray);
		cv::imwrite("img_mask_" + std::to_string(num) + ".jpg", img_mask);
		
		}
		
		num++;
	}
	
	if (glfwGetKey(window, GLFW_KEY_N) == GLFW_PRESS){

	}
	
	
	
	if (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_B) == GLFW_PRESS){
		o0_render_key_pressed = 1;
	}
	
	if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS){
		
		if (o0_render_key_pressed){
			o0_track_key_pressed = 1;
		}
	}
        //glfwSetWindowShouldClose(window, true);
	//std::cout<<"test input call back success"<<std::endl;
}

void pwp3d::mouse_move_callback_impl(GLFWwindow* window, double x, double y){
	static auto old_x = 0.0;
	static auto old_y = 0.0;
	static auto rY = 0.0;
	static auto rX = 0.0;
	
	if (camera_first_move){
		old_x = x;
		old_y = y;
		camera_first_move = 0;
	}
	
	if ( camera_state == 1 ){
		rY += (y - old_y)/5.0f;
		rX += (old_x-x)/5.0f;
		
		openGL_target_camera.Rotate(rX,-rY, 0);
	
		old_x = x;
		old_y = y;
	}
}

void pwp3d::scroll_callback_impl(GLFWwindow* window, double dx, double dy){
	static auto old_y = 0.0;
	static auto dist = 0.0;
	
	dist += ( dy - old_y )/5.0f;
	openGL_target_camera.Zoom(dist);
	old_y = dy;
}

void pwp3d::mouse_botton_callback_impl(GLFWwindow* window, int which_button, int if_press, int not_used){
	if ( which_button == GLFW_MOUSE_BUTTON_LEFT ){
		if ( if_press == GLFW_PRESS ){
			 camera_first_move = 1;
			 camera_state = 1;
		}
		if ( if_press == GLFW_RELEASE ){
			camera_first_move = 0;
			camera_state = 0;
		}
	}
}


// ----------------------------------------------------------------------


void pwp3d::FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex, GLuint& depth_tex, int width, int height){
	// configour off-screen render frame buffer
	glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &color_tex);
    glBindTexture(GL_TEXTURE_2D, color_tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, width, height);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glGenTextures(1, &depth_tex);
    glBindTexture(GL_TEXTURE_2D, depth_tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, width, height);
    
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, color_tex, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depth_tex, 0);

    static const GLenum draw_buffers[] = { GL_COLOR_ATTACHMENT0 };
    glDrawBuffers(1, draw_buffers);
}

void pwp3d::FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex0, GLuint& color_tex1, GLuint& depth_tex, int width, int height){
	// configour off-screen render frame buffer
	glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &color_tex0);
    glBindTexture(GL_TEXTURE_2D, color_tex0);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, width, height);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    
    glGenTextures(1, &color_tex1);
    glBindTexture(GL_TEXTURE_2D, color_tex1);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, width, height); // single channel float format for depth value

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glGenTextures(1, &depth_tex);
    glBindTexture(GL_TEXTURE_2D, depth_tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, width, height);
    
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, color_tex0, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, color_tex1, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depth_tex, 0);

    static const GLenum draw_buffers[] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
    glDrawBuffers(2, draw_buffers);
}


/*
bool quit;
std::thread xiema_callback;

void startXiema() {
    quit = false;
    xiema_callback = std::thread(run);
}

void run() {

    while (!quit) {
        if (zed.grab() == SUCCESS) {
            // Retrieve a colored RGBA point cloud in GPU memory and update GL viewing window
            // width and height specify the total number of columns and rows for the point cloud dataset
            // In this example, we retrieve and display a half size point cloud using width and height parameters
            zed.retrieveMeasure(point_cloud, MEASURE_XYZRGBA, MEM_GPU, width, height);
            viewer.updatePointCloud(point_cloud);

        } else sl::sleep_ms(1);
    }
}

void close() {
    quit = true;

    // Stop callback
    zed_callback.join();

    // Exit point cloud viewer
    viewer.exit();

    // Free buffer and close the ZED
    point_cloud.free(MEM_GPU);
    zed.close();
}
*/

int main(int argc, char** argv){
	
	ros::init(argc, argv, "tracker_node");
	ros::NodeHandle nh;
	
	glfw3_window *My_app = new pwp3d(nh);
	
	My_app -> SetInstance(My_app);
	My_app -> CreateWindow(GL_WINDOW_WIDTH, GL_WINDOW_HEIGHT, "tracking application");
	My_app -> Initilize();
	My_app -> RunMainLoop();
	
	My_app -> Destory_all();
	
	delete My_app;	
	return 0;
}

