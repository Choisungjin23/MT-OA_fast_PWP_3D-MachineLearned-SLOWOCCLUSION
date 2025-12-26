// c++
#include <fstream>
#include <iostream>

// ros
#include <ros/ros.h>

// se3 -> SE3
#include <TooN/se3.h>

// Udp
#include <Udp/Udp_Engine.h>

// opencv
#include <opencv2/opencv.hpp>

// glfw3 warpper
#include <opengl/glfw_window.h>

// OpenGL Engine
#include <opengl/old/mesh.h>
#include <opengl/old/model.h>
#include <opengl/shader.h>
#include <opengl/texture2D.h>
#include <opengl/mesh.h>
#include <opengl/camera.h>
#include <opengl/axis.h>

// Glm matrix math
#include <glm/glm.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/string_cast.hpp>

// timer
#include <timer/timer.h>

// xiema camera
#include <m3api/xiApi.h>

// cuda kernal warpper
#include <CUDA/cuda_kernal_warpper.h>

// cuda data
#include <CUDA/cuda_data.h>

// cuda opengl interop
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

// hostogram
//#include <pwp3d/histogram.h>

const int CAMERA_IMAGE_WIDTH = 512;
const int CAMERA_IMAGE_HEIGHT = 512;

const int GL_WINDOW_WIDTH = 512 * 3;
const int GL_WINDOW_HEIGHT = 512;

// camera parameter
int camera_state = 0;
int camera_first_move = 0;

// mat4 for recognised object
glm::mat4 object1_model_mat4(1.0);
glm::mat4 object2_model_mat4(1.0);
glm::mat4 object3_model_mat4(1.0);

// flag for histogram calculating
int flag_if_model1_histogram_initialized = 0;
int flag_if_model2_histogram_initialized = 0;
int flag_if_model3_histogram_initialized = 0;

// flag for start/pause/end recognising

bool flag_model2 = 0;
bool flag_model2_recognise_start = 0;

// flag for recording start
bool flag_recording_start = 0;

bool flag_only_pwp = true;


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
    CTargetCamera target_cam;
    
    Shader draw_model_shader;
    Shader quad_shader;
    Shader axis_shader;
    
    //frame_buffer frame;
    
    // Axis
    axis original_axis;
    
    // cuda data
    cudaData cuda_data;
    
    // histogram engine
    //histogram histogram_engine;
    
    // Init framebuffer function
    void FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex, GLuint& depth_tex, int width, int height);
    void FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex0, GLuint& color_tex1, GLuint& depth_tex, int width, int height);
    
    // Framebuffer objects for object-1
    GLuint fbo_object_scene;
    GLuint object_scene_color0_texture;
    GLuint object_scene_color1_texture;
    GLuint object_scene_depth_texture;
    
    // Framebuffer objects for object-2
    GLuint fbo_object_scene_pwp3d;
    GLuint object_scene_color0_texture_pwp3d;
    GLuint object_scene_color1_texture_pwp3d;
    GLuint object_scene_depth_texture_pwp3d;
    
    // Framebuffer objects for object-3
    GLuint fbo_object_scene_texture;
	GLuint object_scene_color0_texture_texture;
    GLuint object_scene_color1_texture_texture;
    GLuint object_scene_depth_texture_texture;
    
	// Framebuffer objects for Visualized results
    GLuint fbo_world_scene;
    GLuint world_scene_color_texture;
    GLuint world_scene_depth_texture;
    
	// Texture for Visualize results
	Texture2D overlay_scene_color_tex;
	Texture2D overlay_scene_color_tex_pwp3d;
	Texture2D overlay_scene_color_tex_texture;
	
	// Mesh for Visualize results
	mesh left_quad;
	mesh middle_quad;
    mesh right_quad;
    
    // Cuda resources
    cudaGraphicsResource* cuda_object_color_resource;
    cudaGraphicsResource* cuda_object_depth_resource; // test depth interporate
	cudaGraphicsResource* cuda_overlay_scene_color_resource;
	
	// Cuda resources 2
    cudaGraphicsResource* cuda_object_color_resource_pwp3d;
    cudaGraphicsResource* cuda_object_depth_resource_pwp3d; // test depth interporate
	cudaGraphicsResource* cuda_overlay_scene_color_resource_pwp3d;
	
	// Cuda resources 3
    cudaGraphicsResource* cuda_object_color_resource_texture;
    cudaGraphicsResource* cuda_object_depth_resource_texture; // test depth interporate
	cudaGraphicsResource* cuda_overlay_scene_color_resource_texture;
	
};

pwp3d::pwp3d(ros::NodeHandle& nh_):n(nh_){
	cuda_object_color_resource = nullptr;
	cuda_object_depth_resource = nullptr;
	cuda_overlay_scene_color_resource = nullptr;
	//g_CUDAGraphicsResource[2] = { 0, 0 }; // need two resources, first is the texture image of the framebuffer, second is the depth texture of the framebuffer, both are read-only. 
}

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

void pwp3d::Initilize(){
	// Init shader
	draw_model_shader.Generate("/home/ubuntu/catkin_package/src/pwp3d_perception/shader/load_model.vert", "/home/ubuntu/catkin_package/src/pwp3d_perception/shader/load_model.frag");
	quad_shader.Generate("/home/ubuntu/catkin_package/src/pwp3d_perception/shader/quad_shader.vert", "/home/ubuntu/catkin_package/src/pwp3d_perception/shader/quad_shader.frag");
	axis_shader.Generate("/home/ubuntu/catkin_package/src/pwp3d_perception/shader/axis_shader.vert", "/home/ubuntu/catkin_package/src/pwp3d_perception/shader/axis_shader.frag");
	
	// Init camera
	//setup the camera position and target
	target_cam.SetPosition(glm::vec3(1.2,-2.2,-1.2));
	target_cam.SetTarget(glm::vec3(0,0,0));
	//also rotate the camera for proper orientation
	glm::vec3 look =  glm::normalize(target_cam.GetTarget()-target_cam.GetPosition());

	float yaw = glm::degrees(float(atan2(look.z, look.x)+M_PI/2));
	float pitch = glm::degrees(asin(look.y));
	auto rX = yaw;
	auto rY = pitch;

	target_cam.Rotate(rX,rY,0);
	
	// Init texture
	overlay_scene_color_tex.Generate(CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	overlay_scene_color_tex_pwp3d.Generate(CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	overlay_scene_color_tex_texture.Generate(CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	
	// Init framebuffer
	//frame.Generate(512, 512);
	FrameBuffer_Start_up(fbo_object_scene, object_scene_color0_texture, object_scene_color1_texture, object_scene_depth_texture, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	FrameBuffer_Start_up(fbo_object_scene_pwp3d, object_scene_color0_texture_pwp3d, object_scene_color1_texture_pwp3d, object_scene_depth_texture_pwp3d, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	FrameBuffer_Start_up(fbo_object_scene_texture, object_scene_color0_texture_texture, object_scene_color1_texture_texture, object_scene_depth_texture_texture, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	FrameBuffer_Start_up(fbo_world_scene, world_scene_color_texture, world_scene_depth_texture, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	
	// Register CUDA resource
    cudaGraphicsGLRegisterImage(&cuda_object_color_resource, object_scene_color0_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_object_depth_resource, object_scene_color1_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_overlay_scene_color_resource, overlay_scene_color_tex.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
    
    // Register CUDA resource
    cudaGraphicsGLRegisterImage(&cuda_object_color_resource_pwp3d, object_scene_color0_texture_pwp3d, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_object_depth_resource_pwp3d, object_scene_color1_texture_pwp3d, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_overlay_scene_color_resource_pwp3d, overlay_scene_color_tex_pwp3d.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
    
    // Register CUDA resource
    cudaGraphicsGLRegisterImage(&cuda_object_color_resource_texture, object_scene_color0_texture_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_object_depth_resource_texture, object_scene_color1_texture_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_overlay_scene_color_resource_texture, overlay_scene_color_tex_texture.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
	
	// Init cuda data
	cuda_data.Init(CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH);
	
	// Init aixs
	original_axis.Init();
	
	// Init quad coordinates
	// Init left and right eye quad mesh
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)CAMERA_IMAGE_HEIGHT)/((float)CAMERA_IMAGE_WIDTH);
	auto tan_window = ((float)GL_WINDOW_HEIGHT)/(((float)GL_WINDOW_WIDTH)/3.0f);
	
	auto h_scale = 1.0f;
	auto w_scale = 1.0f;
	/*
	if(tan_image >= tan_window){
		auto useful_image_width = (float)GL_WINDOW_HEIGHT / tan_image;
		w_scale = useful_image_width / (((float)GL_WINDOW_WIDTH)/3.0f);
	}else{
		auto useful_image_height = (float)GL_WINDOW_WIDTH / 3.0 * tan_image;
		h_scale = useful_image_height / ((float)GL_WINDOW_HEIGHT);
	}
	*/
	/* left screen vertices, index */
	const std::vector<float> left_eye_quad_vertices = {-1.0f * w_scale, -1.0f * h_scale, -0.0f, 0.0f, 1.0f, //left_bottom
												-1.0f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												 -0.333333f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 -0.333333f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> left_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* middle screen vertices, index */
	const std::vector<float> middle_eye_quad_vertices = {-0.333333f * w_scale, -1.0f * h_scale, 0.0f, 0.0f, 1.0f, //left_bottom
												-0.333333f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												0.333333f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 0.333333f * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> middle_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* right screen vertices, index */
	const std::vector<float> right_eye_quad_vertices = {0.333333f * w_scale, -1.0f * h_scale, 0.0f, 0.0f, 1.0f, //left_bottom
												0.333333f * w_scale, 1.0f * h_scale, 0.0f, 0.0f, 0.0f, // left_top
												1.0f * w_scale, -1.0f * h_scale, 0.0f, 1.0f, 1.0f, // right_bottom
												 1.0f  * w_scale, 1.0f * h_scale, 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> right_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
																											
	
	left_quad.Init(left_eye_quad_vertices, left_eye_quad_index);
	middle_quad.Init(middle_eye_quad_vertices, middle_eye_quad_index);
	right_quad.Init(right_eye_quad_vertices, right_eye_quad_index);
}

void pwp3d::RunMainLoop(){
	
	/////////////////////////////////////////////////
	///// Parameter For PWP3D_Tracking //////////////
	/////////////////////////////////////////////////
	const int i_num = 5;
	
	float model2_curve_setting = 1.2f; // [ >1.0 ] => driller
	
	float merge_alpha_f = 0.05f;
	float merge_alpha_b = 0.01f;
	
	// Parameter for IED algorithm
	float wn = .00000001f; // bias param
	float lamda = 0.000f; // damping param
	
	/////////////////////////////////////////
    //// Model and Model Init Posture ///////
    /////////////////////////////////////////
   
    Model Object_Model2("/home/ubuntu/catkin_package/src/pwp3d_perception/resources/objects/Armadillo/Armadillo.obj");
    //Model Object_Model2("/home/ubuntu/catkin_package/src/pwp3d_perception/resources/objects/drill/driller.obj");
    
    object1_model_mat4 = glm::translate(object1_model_mat4, glm::vec3(0.0, 0.0, 1.0));; // driller
    //object1_model_mat4 = glm::rotate(object1_model_mat4, 3.14f, glm::vec3(-1.0f, 0.0f, 0.0f)); // drillers
	object1_model_mat4 = glm::rotate(object1_model_mat4, 1.57f, glm::vec3(-1.0f, 0.5f, 0.0f)); // drillers
	object1_model_mat4 = glm::scale(object1_model_mat4, glm::vec3(.001f, 0.001f, 0.001f));
    
    object2_model_mat4 = object1_model_mat4;
    object3_model_mat4 = object1_model_mat4;
    
    /// Initial update matrix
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
	int frame_rates = 100;
	xiSetParamInt(xiH,XI_PRM_ACQ_TIMING_MODE, XI_ACQ_TIMING_MODE_FRAME_RATE_LIMIT);
	xiSetParamInt(xiH, XI_PRM_FRAMERATE, frame_rates);
	xiSetParamInt(xiH, XI_PRM_EXPOSURE, 1000000 / frame_rates); // 400Hz
	xiSetParamInt(xiH, XI_PRM_IMAGE_DATA_FORMAT, XI_RAW8);
	
	/// Instric Matrix
	float* device_memory_instric_matrix_K = new float[9];
	device_memory_instric_matrix_K[0] = 1284.71267;
	device_memory_instric_matrix_K[2] = 256.0;
	device_memory_instric_matrix_K[4] = 1284.26934;
	device_memory_instric_matrix_K[5] = 256.0;
	device_memory_instric_matrix_K[8] = 1.0;
	copy_to_device_memory(cuda_data.device_memory_instric_matrix_K, device_memory_instric_matrix_K, 9 * sizeof(float));
	
	float* device_memory_K_matrix_inverse = new float[9];
	device_memory_K_matrix_inverse[0] = 0.0008;
	device_memory_K_matrix_inverse[2] = -0.1994;
	device_memory_K_matrix_inverse[4] = 0.0008;
	device_memory_K_matrix_inverse[5] = -0.1993;
	device_memory_K_matrix_inverse[8] = 1.0;
	copy_to_device_memory(cuda_data.device_memory_K_matrix_inverse, device_memory_K_matrix_inverse, 9 * sizeof(float));
	
	///Exinstric Matrix
	/*
	glm::mat4 camera_extrinc_matrix(1.0);
	
	cv::FileStorage fs("/home/ubuntu-mate/catkin_research/src/vision_tools/camera_param/extrinsics.xml", cv::FileStorage::READ);
	cv::Mat rotation_mat, translation_mat;
	fs["camera_extrinsics_rotation_matrix"] >> rotation_mat;
	fs["camera_extrinsics_translate_vector"] >> translation_mat;

	if (!fs.isOpened() || rotation_mat.empty() || translation_mat.empty()) {
		cout << "Error: Couldn't load Extrinsic parameters from " << "/home/ubuntu-mate/catkin_research/src/vision_tools/camera_param/extrinsics.xml"
			<< endl;
		return -1;
	}
	fs.release();
	
	camera_extrinc_matrix[0][0] = rotation[0][0];
	camera_extrinc_matrix[0][1] = rotation[1][0];
	camera_extrinc_matrix[0][2] = rotation[2][0];
	camera_extrinc_matrix[0][3] = 0.0f;
		
	camera_extrinc_matrix[1][0] = rotation[0][1];
	camera_extrinc_matrix[1][1] = rotation[1][1];
	camera_extrinc_matrix[1][2] = rotation[2][1];
	camera_extrinc_matrix[1][3] = 0.0f;
			
	camera_extrinc_matrix[2][0] = rotation[0][2];
	camera_extrinc_matrix[2][1] = rotation[1][2];
	camera_extrinc_matrix[2][2] = rotation[2][2];
	camera_extrinc_matrix[2][3] = 0.0f;
		
	camera_extrinc_matrix[3][0] = translation[0];
	camera_extrinc_matrix[3][1] = translation[1];
	camera_extrinc_matrix[3][2] = translation[2];
	camera_extrinc_matrix[3][3] = 1.0f;
	*/
	//auto extrinc_param_ptr = result_image.ptr<>(0);
	
	//////////////////////////////
	//// OpenGL setting //////////
	//////////////////////////////
	
	/// Data For OpenGL COLOR and Depth image 
	cv::Mat img_mask_buffer(height, width, CV_8UC1);
    cv::Mat img_depth_buffer(height, width, CV_32FC1);
    cuda_data.host_memory_gl_mask_image = img_mask_buffer.ptr<unsigned char>(0);
	cuda_data.host_memory_gl_depth_image = img_depth_buffer.ptr<float>(0);
	
	/// View Matrix and Projection Matrix
	float zn = 0.1f;
	float zf = 1000.5f;
	
	/// Real-world camera View Matrix
	draw_model_shader.use();
	glm::mat4 realworld_camera_view_matrix(1.0f);
	realworld_camera_view_matrix[1][1] = -1.0f;
	realworld_camera_view_matrix[2][2] = -1.0f;
	draw_model_shader.setMat4("view", realworld_camera_view_matrix);
	
	/// Visualize View Matrix
	glm::mat4 visualize_camera_view_matrix = realworld_camera_view_matrix;
	
	// FrameBuffer Projection Matrix
	//auto framebuffer_project_matrix = glm::perspective(glm::radians(45.0f), (float)CAMERA_IMAGE_WIDTH / (float)CAMERA_IMAGE_HEIGHT, zn, zf);
	//framebuffer_project_matrix[1][1] *= -1.0f;
	
	glm::mat4 framebuffer_project_matrix(1.0f);
	framebuffer_project_matrix[0][0] = device_memory_instric_matrix_K[0] * 2.0 / 512.0;
	framebuffer_project_matrix[0][1] = 0.0f;
	framebuffer_project_matrix[0][2] = 0.0f;
	framebuffer_project_matrix[0][3] = 0.0f;
	
	framebuffer_project_matrix[1][0] = 0.0f;
	framebuffer_project_matrix[1][1] = -device_memory_instric_matrix_K[4] * 2.0 / 512.0;
	framebuffer_project_matrix[1][2] = 0.0f;
	framebuffer_project_matrix[1][3] = 0.0f;
	
	framebuffer_project_matrix[2][0] = 0.0f;
	framebuffer_project_matrix[2][1] = 0.0f;
	framebuffer_project_matrix[2][2] = ( zn + zf )/( zn - zf );
	framebuffer_project_matrix[2][3] = -1.0f;
	
	framebuffer_project_matrix[3][0] = 0.0f;
	framebuffer_project_matrix[3][1] = -0.0f;
	framebuffer_project_matrix[3][2] = 2 * zn * zf/( zn - zf );
	framebuffer_project_matrix[3][3] = 0.0f;
	
	draw_model_shader.setMat4("projection", framebuffer_project_matrix);
	draw_model_shader.unuse();
	
	/// Modify axis shader state
	axis_shader.use();
	axis_shader.setMat4("projection", framebuffer_project_matrix);
	//axis_shader.setMat4("view", realworld_camera_view_matrix);
	axis_shader.setMat4("model", glm::mat4(1.0f));
	axis_shader.unuse();
	
	/// Default Buffer Projection Matrix
	auto default_project_matrix = glm::perspective(glm::radians(45.0f), (float)CAMERA_IMAGE_WIDTH / (float)CAMERA_IMAGE_HEIGHT, zn, zf);
	
	
    /// Result Visualization 
    cv::Mat result_image;
	result_image.create(CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, CV_8UC3);
	auto result_image_ptr = result_image.ptr<unsigned char>(0);
	
	//////////////////////////
	/////// DEBUG ////////////
    //////////////////////////
    
    /////////////////////////////////////////////
    ////////////// CUDA Setting /////////////////
    /////////////////////////////////////////////
    
    int reduction_size = CAMERA_IMAGE_HEIGHT * CAMERA_IMAGE_WIDTH;
    		
	/// CUDA STREAM DEFINEATION
	
	//cudaStream_t stream_1, stream_2;
	//cudaStreamCreate(&stream_1);
	//cudaStreamCreate(&stream_2);
	
	//for (int i = 0; i != 27; i++) cudaStreamCreate(&streams[i]);
	//cublasHandle_t handle;
	//cublasCreate_v2(&handle);
	
	////////////////////////////////////////
	///// Data Structures for Twist ////////
	////////////////////////////////////////
	float* result_vector = new float[27]; // result from gpu memory
	
	cv::Mat hessian = cv::Mat::zeros(6, 6, CV_32FC1);
	cv::Mat jacobin_vector = cv::Mat::zeros(6, 1, CV_32FC1);
	cv::Mat twist = cv::Mat::zeros(6, 1, CV_32FC1);
	
	auto hessian_ptr = hessian.ptr<float>(0);
	auto jacobin_vector_ptr = jacobin_vector.ptr<float>(0);
	auto twist_ptr = twist.ptr<float>(0);
	
	// for recording result
	unsigned char* memory_for_result_img = new unsigned char[6291456000 / 2]; // 512 * 512 * 3 * 4 * 200[Hz] * 10
	
	/////////////////////////////////////////
	///////////// Main Loop Parameter////////
	/////////////////////////////////////////
	
	// for test architecture
	bool flag_new_frame = true;
	
	// for DEBUG
    cv::Mat image1_;
	image1_.create(512, 512, CV_8UC1);
	auto image1_ptr = image1_.ptr<unsigned char>(0);
	
	cv::Mat image2_;
	image2_.create(512, 512, CV_8UC1);
	auto image2_ptr = image2_.ptr<unsigned char>(0);
	
	// raw8 data ptr from camera
	unsigned char* gpu_memory_raw_image_ptr = nullptr;
	init_device_memory(gpu_memory_raw_image_ptr, 1032 * 772);
	
	// rgb24 data ptr from pre-estimated result
	unsigned char* gpu_memory_rgb24_pre_image_ptr = nullptr;
	init_device_memory(gpu_memory_rgb24_pre_image_ptr, 512 * 512 * 3);
	
	// gray image ptr for current frame
	unsigned char* gpu_memory_grey_image_now_ptr = nullptr;
	init_device_memory(gpu_memory_grey_image_now_ptr, 512 * 512);
	
	// gray image ptr for pre frame
	unsigned char* gpu_memory_grey_image_pre_ptr = nullptr;
	init_device_memory(gpu_memory_grey_image_pre_ptr, 512 * 512);
	
	printf("Starting acquisition...\n");
	xiStartAcquisition(xiH);
	while(!glfwWindowShouldClose(window)){
		// start timer
		auto start_time = glfwGetTime();
		
		// (Keyboard, Mouse)input processing
		// -----
		processInput(window);
		
		// Get camera image and Update to gpu
		xiGetImage(xiH, 1000, &camera_image);
		unsigned char* raw8_image_ptr = (unsigned char*)camera_image.bp;
		copy_to_device_memory(gpu_memory_raw_image_ptr, raw8_image_ptr, 1032 * 772);
		launch_kernal_image_debayer(cuda_data.device_memory_camera_rgb_image, gpu_memory_raw_image_ptr, 1032, 772, 260, 130, 512, 512);
		flag_new_frame = true;
		
		
		/// LOOP 1: PWP3D Process Start -----------------------------
		///----------------------------------------------------------
		/// ---------------------------------------------------------
		for (int k = 0; k!= i_num; k++){
			
			/// ---------------------------------------------------------
			/// ---------------------------------------------------------
			/// ONLY PWP3D
			
			// Draw image to 'object' framebuffer
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_object_scene_pwp3d);
		
			// modify view port
			glViewport(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
			// enable depth test(depth value sensing from OpenGL buffer)
			glEnable(GL_DEPTH_TEST);
		
			// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			// shader on
			draw_model_shader.use();
			draw_model_shader.setMat4("projection", framebuffer_project_matrix);
			draw_model_shader.setMat4("view", realworld_camera_view_matrix);
			draw_model_shader.unuse();
			
			/// if init model flag true	
			if (flag_model2){
				
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
				// render object model
				draw_model_shader.use();
				draw_model_shader.setMat4("model", object1_model_mat4);
				Object_Model2.Draw();
				draw_model_shader.unuse();
			
				// Get rendered color data then mapping to GPU
				cudaArray_t Arr_color;
				cudaGraphicsMapResources(1, &cuda_object_color_resource_pwp3d, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_object_color_resource_pwp3d, 0, 0);
				cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_color_memory_pwp3d, CAMERA_IMAGE_WIDTH * 4, Arr_color, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &cuda_object_color_resource_pwp3d, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
				
				// Get rendered depth data then mapping to GPU
				cudaArray_t Arr_depth;
				cudaGraphicsMapResources(1, &cuda_object_depth_resource_pwp3d, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_depth, cuda_object_depth_resource_pwp3d, 0, 0);
				cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_depth_memory_pwp3d, CAMERA_IMAGE_WIDTH * 4, Arr_depth, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &cuda_object_depth_resource_pwp3d, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
			}
			
			
			
			/// if start flag true	
			if (flag_model2 && flag_model2_recognise_start){
				
				// GPU Process start
				
				// *********************************************************
				// 1.binary the opengl color image use gpu
				launch_kernal_image_binary(gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_pre_ptr, cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_camera_rgb_image, gpu_memory_rgb24_pre_image_ptr, cuda_data.device_memory_gl_cuda_interop_color_memory_pwp3d, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, 10);
					
				launch_kernal_image_gaussian_blur(gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_now_ptr, 512, 512);
				launch_kernal_image_gaussian_blur(gpu_memory_grey_image_pre_ptr, gpu_memory_grey_image_pre_ptr, 512, 512);

				//launch_kernal_image_contour(cuda_data.device_memory_mask_contour_image, cuda_data.device_memory_mask_binary_image, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
				
				// 2.calculate histogram use gpu [only update when new frame come-in]
				if (flag_new_frame){
					//flag_new_frame = false;
					launch_kernal_calculate_histogram(merge_alpha_f, merge_alpha_b, 
													cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_mask_binary_image, 
													cuda_data.device_memory_histogram_not_normalized_f, cuda_data.device_memory_histogram_not_normalized_b, 
													cuda_data.device_memory_p_f, cuda_data.device_memory_p_b, 
													cuda_data.device_memory_total_pixel_f_and_b, 
													CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, flag_if_model1_histogram_initialized);
					if (flag_if_model1_histogram_initialized == 0) flag_if_model1_histogram_initialized = 1;
				}
				
				// 3.calculate image distance-transfrom in gpu [cost 1.6 [ms]]
				// TODO : Implement this in multi-thread in CPU.[cost > 5 [ms], give-up]
				/*
				cuda_data.host_memory_roi[0] = 0;
				cuda_data.host_memory_roi[1] = 0;
				cuda_data.host_memory_roi[2] = CAMERA_IMAGE_WIDTH;
				cuda_data.host_memory_roi[3] = CAMERA_IMAGE_HEIGHT;
				cuda_data.host_memory_roi[4] = CAMERA_IMAGE_WIDTH;
				cuda_data.host_memory_roi[5] = CAMERA_IMAGE_HEIGHT;
				launch_kernal_processDT(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, cuda_data.host_memory_roi,
										cuda_data.tmp_device_memory_dt_image_step1, cuda_data.tmp_device_memory_pos_y_step1, cuda_data.tmp_device_memory_dt_z_image, cuda_data.tmp_device_memory_dt_v_image);
				*/
				launch_raycast_sdf_kernal(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, 512, 512);
				
				// 4.calculate jacobin use gpu
				// Get depth data then upload to GPU
				//glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);
				//copy_to_device_memory(cuda_data.device_memory_gl_depth_image, cuda_data.host_memory_gl_depth_image, CAMERA_IMAGE_WIDTH * CAMERA_IMAGE_HEIGHT * sizeof(float));
				if (1){
				launch_kernal_process_JACOBIN(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
											cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
											cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
											cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
											cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
											cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
											cuda_data.device_memory_J_55, 
											model2_curve_setting, 
											cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
											cuda_data.device_memory_gl_cuda_interop_depth_memory_pwp3d, 
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
											cuda_data.device_memory_p_f, cuda_data.device_memory_p_b, 
											zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);							
				}else{
					launch_kernal_process_JACOBIN_Proposed(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
											cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
											cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
											cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
											cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
											cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
											cuda_data.device_memory_J_55, 
											model2_curve_setting, 1.0f,
											1.2f, 1.0f,// 0.006f, 0.1f for blancing energy.
											cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
											cuda_data.device_memory_gl_depth_image, 
											gpu_memory_disparty_image,
											gpu_memory_cut_grey_image_now_ptr, gpu_memory_cut_grey_image_pre_ptr, 
											gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_pre_ptr,
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
											cuda_data.device_memory_p_f_model2, cuda_data.device_memory_p_b_model2, 
											zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
				}
				
				
				// 5.calculate result matrix reduction use gpu. [TODO : Make this more nice/fast]
				
				launch_kernal_reduction_multi_array(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
													cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
													cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
													cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
													cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
													cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
													cuda_data.device_memory_J_55,
													cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
													cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
													cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
													cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
													cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
													cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
													cuda_data.device_memory_J_55, reduction_size);
				launch_kernal_merge_result_matrix(cuda_data.device_memory_result_matrix, 
												  cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
												  cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
												  cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
												  cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
												  cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
												  cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
												  cuda_data.device_memory_J_55);
				// GPU process END
			
			
				// copy jacobin vector and hessian matrix to host memory
				copy_to_host_memory(&result_vector[0], cuda_data.device_memory_result_matrix, 27 * sizeof(float));
			
				// assign jacobian
				jacobin_vector_ptr[0] = result_vector[0];
				jacobin_vector_ptr[1] = result_vector[1];
				jacobin_vector_ptr[2] = result_vector[2]; 
				jacobin_vector_ptr[3] = result_vector[3];
				jacobin_vector_ptr[4] = result_vector[4];
				jacobin_vector_ptr[5] = result_vector[5];
		
				// assign hessian row1
				hessian_ptr[0] = result_vector[6];
				hessian_ptr[1] = result_vector[7];
				hessian_ptr[2] = result_vector[8];
				hessian_ptr[3] = result_vector[9];
				hessian_ptr[4] = result_vector[10];
				hessian_ptr[5] = result_vector[11];
		
				// assign hessian row2
				hessian_ptr[6] = result_vector[7];
				hessian_ptr[7] = result_vector[12];
				hessian_ptr[8] = result_vector[13];
				hessian_ptr[9] = result_vector[14];
				hessian_ptr[10] = result_vector[15];
				hessian_ptr[11] = result_vector[16];
		
				// assign hessian row3
				hessian_ptr[12] = result_vector[8];
				hessian_ptr[13] = result_vector[13];
				hessian_ptr[14] = result_vector[17];
				hessian_ptr[15] = result_vector[18];
				hessian_ptr[16] = result_vector[19];
				hessian_ptr[17] = result_vector[20];
		
				// assign hessian row4
				hessian_ptr[18] = result_vector[9];
				hessian_ptr[19] = result_vector[14];
				hessian_ptr[20] = result_vector[18];
				hessian_ptr[21] = result_vector[21];
				hessian_ptr[22] = result_vector[22];
				hessian_ptr[23] = result_vector[23];
		
				// assign hessian row5
				hessian_ptr[24] = result_vector[10];
				hessian_ptr[25] = result_vector[15];
				hessian_ptr[26] = result_vector[19];
				hessian_ptr[27] = result_vector[22];
				hessian_ptr[28] = result_vector[24];
				hessian_ptr[29] = result_vector[25];
		
				// assign hessian row6
				hessian_ptr[30] = result_vector[11];
				hessian_ptr[31] = result_vector[16];
				hessian_ptr[32] = result_vector[20];
				hessian_ptr[33] = result_vector[23];
				hessian_ptr[34] = result_vector[25];
				hessian_ptr[35] = result_vector[26];
				
				// Leverberg-Maqd method
				hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
				hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
				hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
				hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
				hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
				hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
				// cholesky inverse calculation of hessian matrix
				cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);
				
				//////////////////////////////////////////////////////////////
				//////////// Prediction steps with Kalman-Filter /////////////
				//////////////////////////////////////////////////////////////
		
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
				object1_model_mat4 = update * object1_model_mat4;
			} 
			
		
			/// ---------------------------------------------------------
			/// ---------------------------------------------------------
			/// ONLY Texture
			
			// Draw image to 'object' framebuffer
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_object_scene_texture);
		
			// modify view port
			glViewport(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
			// enable depth test(depth value sensing from OpenGL buffer)
			glEnable(GL_DEPTH_TEST);
		
			// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			// shader on
			draw_model_shader.use();
			draw_model_shader.setMat4("projection", framebuffer_project_matrix);
			draw_model_shader.setMat4("view", realworld_camera_view_matrix);
			draw_model_shader.unuse();
			/// if init model flag true	
			if (flag_model2){
				
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
				// render object model
				draw_model_shader.use();
				draw_model_shader.setMat4("model", object2_model_mat4);
				Object_Model2.Draw();
				draw_model_shader.unuse();
			
				// Get rendered color data then mapping to GPU
				cudaArray_t Arr_color;
				cudaGraphicsMapResources(1, &cuda_object_color_resource_texture, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_object_color_resource_texture, 0, 0);
				cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_color_memory_texture, CAMERA_IMAGE_WIDTH * 4, Arr_color, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &cuda_object_color_resource_texture, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
				
				// Get rendered depth data then mapping to GPU
				cudaArray_t Arr_depth;
				cudaGraphicsMapResources(1, &cuda_object_depth_resource_texture, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_depth, cuda_object_depth_resource_texture, 0, 0);
				cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_depth_memory_texture, CAMERA_IMAGE_WIDTH * 4, Arr_depth, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &cuda_object_depth_resource_texture, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
			}
			
			
			/// if start flag true	
			if (flag_model2 && flag_model2_recognise_start){
				
				// GPU Process start
				
				// *********************************************************
				// 1.binary the opengl color image use gpu
				launch_kernal_image_binary(gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_pre_ptr, cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_camera_rgb_image, gpu_memory_rgb24_pre_image_ptr, cuda_data.device_memory_gl_cuda_interop_color_memory_texture, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, 10);
					
				launch_kernal_image_gaussian_blur(gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_now_ptr, 512, 512);
				launch_kernal_image_gaussian_blur(gpu_memory_grey_image_pre_ptr, gpu_memory_grey_image_pre_ptr, 512, 512);

				//launch_kernal_image_contour(cuda_data.device_memory_mask_contour_image, cuda_data.device_memory_mask_binary_image, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
				
				// 2.calculate histogram use gpu [only update when new frame come-in]
				if (flag_new_frame){
					//flag_new_frame = false;
					launch_kernal_calculate_histogram(merge_alpha_f, merge_alpha_b, 
													cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_mask_binary_image, 
													cuda_data.device_memory_histogram_not_normalized_f_model2, cuda_data.device_memory_histogram_not_normalized_b_model2, 
													cuda_data.device_memory_p_f_model2, cuda_data.device_memory_p_b_model2, 
													cuda_data.device_memory_total_pixel_f_and_b, 
													CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, flag_if_model2_histogram_initialized);
					if (flag_if_model2_histogram_initialized == 0) flag_if_model2_histogram_initialized = 1;
				}
				
				// 3.calculate image distance-transfrom in gpu [cost 1.6 [ms]]
				// TODO : Implement this in multi-thread in CPU.[cost > 5 [ms], give-up]
				/*
				cuda_data.host_memory_roi[0] = 0;
				cuda_data.host_memory_roi[1] = 0;
				cuda_data.host_memory_roi[2] = CAMERA_IMAGE_WIDTH;
				cuda_data.host_memory_roi[3] = CAMERA_IMAGE_HEIGHT;
				cuda_data.host_memory_roi[4] = CAMERA_IMAGE_WIDTH;
				cuda_data.host_memory_roi[5] = CAMERA_IMAGE_HEIGHT;
				launch_kernal_processDT(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, cuda_data.host_memory_roi,
										cuda_data.tmp_device_memory_dt_image_step1, cuda_data.tmp_device_memory_pos_y_step1, cuda_data.tmp_device_memory_dt_z_image, cuda_data.tmp_device_memory_dt_v_image);
				*/
				launch_raycast_sdf_kernal(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, 512, 512);
				
				// 4.calculate jacobin use gpu
				// Get depth data then upload to GPU
				//glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);
				//copy_to_device_memory(cuda_data.device_memory_gl_depth_image, cuda_data.host_memory_gl_depth_image, CAMERA_IMAGE_WIDTH * CAMERA_IMAGE_HEIGHT * sizeof(float));
				if (flag_only_pwp){
				launch_kernal_process_JACOBIN(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
											cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
											cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
											cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
											cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
											cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
											cuda_data.device_memory_J_55, 
											model2_curve_setting, 
											cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
											cuda_data.device_memory_gl_cuda_interop_depth_memory_texture, 
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
											cuda_data.device_memory_p_f_model2, cuda_data.device_memory_p_b_model2, 
											zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);							
				}else{
					launch_kernal_process_JACOBIN_Proposed(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
											cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
											cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
											cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
											cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
											cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
											cuda_data.device_memory_J_55, 
											model2_curve_setting, 1.0f,
											1.2f, 1.0f,// 0.006f, 0.1f for blancing energy.
											cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
											cuda_data.device_memory_gl_depth_image, 
											gpu_memory_disparty_image,
											gpu_memory_cut_grey_image_now_ptr, gpu_memory_cut_grey_image_pre_ptr, 
											gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_pre_ptr,
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
											cuda_data.device_memory_p_f_model2, cuda_data.device_memory_p_b_model2, 
											zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);	
				}
				
				
				// 5.calculate result matrix reduction use gpu. [TODO : Make this more nice/fast]
				
				launch_kernal_reduction_multi_array(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
													cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
													cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
													cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
													cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
													cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
													cuda_data.device_memory_J_55,
													cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
													cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
													cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
													cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
													cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
													cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
													cuda_data.device_memory_J_55, reduction_size);
				launch_kernal_merge_result_matrix(cuda_data.device_memory_result_matrix, 
												  cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
												  cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
												  cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
												  cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
												  cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
												  cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
												  cuda_data.device_memory_J_55);
				// GPU process END
			
			
				// copy jacobin vector and hessian matrix to host memory
				copy_to_host_memory(&result_vector[0], cuda_data.device_memory_result_matrix, 27 * sizeof(float));
			
				// assign jacobian
				jacobin_vector_ptr[0] = result_vector[0];
				jacobin_vector_ptr[1] = result_vector[1];
				jacobin_vector_ptr[2] = result_vector[2]; 
				jacobin_vector_ptr[3] = result_vector[3];
				jacobin_vector_ptr[4] = result_vector[4];
				jacobin_vector_ptr[5] = result_vector[5];
		
				// assign hessian row1
				hessian_ptr[0] = result_vector[6];
				hessian_ptr[1] = result_vector[7];
				hessian_ptr[2] = result_vector[8];
				hessian_ptr[3] = result_vector[9];
				hessian_ptr[4] = result_vector[10];
				hessian_ptr[5] = result_vector[11];
		
				// assign hessian row2
				hessian_ptr[6] = result_vector[7];
				hessian_ptr[7] = result_vector[12];
				hessian_ptr[8] = result_vector[13];
				hessian_ptr[9] = result_vector[14];
				hessian_ptr[10] = result_vector[15];
				hessian_ptr[11] = result_vector[16];
		
				// assign hessian row3
				hessian_ptr[12] = result_vector[8];
				hessian_ptr[13] = result_vector[13];
				hessian_ptr[14] = result_vector[17];
				hessian_ptr[15] = result_vector[18];
				hessian_ptr[16] = result_vector[19];
				hessian_ptr[17] = result_vector[20];
		
				// assign hessian row4
				hessian_ptr[18] = result_vector[9];
				hessian_ptr[19] = result_vector[14];
				hessian_ptr[20] = result_vector[18];
				hessian_ptr[21] = result_vector[21];
				hessian_ptr[22] = result_vector[22];
				hessian_ptr[23] = result_vector[23];
		
				// assign hessian row5
				hessian_ptr[24] = result_vector[10];
				hessian_ptr[25] = result_vector[15];
				hessian_ptr[26] = result_vector[19];
				hessian_ptr[27] = result_vector[22];
				hessian_ptr[28] = result_vector[24];
				hessian_ptr[29] = result_vector[25];
		
				// assign hessian row6
				hessian_ptr[30] = result_vector[11];
				hessian_ptr[31] = result_vector[16];
				hessian_ptr[32] = result_vector[20];
				hessian_ptr[33] = result_vector[23];
				hessian_ptr[34] = result_vector[25];
				hessian_ptr[35] = result_vector[26];
				
				// Leverberg-Maqd method
				hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
				hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
				hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
				hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
				hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
				hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
				// cholesky inverse calculation of hessian matrix
				cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);
				
				//////////////////////////////////////////////////////////////
				//////////// Prediction steps with Kalman-Filter /////////////
				//////////////////////////////////////////////////////////////
		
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
				object2_model_mat4 = update * object2_model_mat4;
			}
			
			
			/// ---------------------------------------------------------
			/// ---------------------------------------------------------
			/// PWP3D + Texture
			
			// Draw image to 'object' framebuffer
			glBindFramebuffer(GL_FRAMEBUFFER, fbo_object_scene);
		
			// modify view port
			glViewport(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
			// enable depth test(depth value sensing from OpenGL buffer)
			glEnable(GL_DEPTH_TEST);
		
			// render mode
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
			// shader on
			draw_model_shader.use();
			draw_model_shader.setMat4("projection", framebuffer_project_matrix);
			draw_model_shader.setMat4("view", realworld_camera_view_matrix);
			draw_model_shader.unuse();
		
			/// if init model flag true	
			if (flag_model2){
				
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
				// render object model
				draw_model_shader.use();
				draw_model_shader.setMat4("model", object3_model_mat4);
				Object_Model2.Draw();
				draw_model_shader.unuse();
			
				// Get rendered color data then mapping to GPU
				cudaArray_t Arr_color;
				cudaGraphicsMapResources(1, &cuda_object_color_resource, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_object_color_resource, 0, 0);
				cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_color_memory, CAMERA_IMAGE_WIDTH * 4, Arr_color, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &cuda_object_color_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
				
				// Get rendered depth data then mapping to GPU
				cudaArray_t Arr_depth;
				cudaGraphicsMapResources(1, &cuda_object_depth_resource, 0);
				cudaGraphicsSubResourceGetMappedArray(&Arr_depth, cuda_object_depth_resource, 0, 0);
				cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_depth_memory, CAMERA_IMAGE_WIDTH * 4, Arr_depth, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
				cudaGraphicsUnmapResources(1, &cuda_object_depth_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
			}
			
			/// if start flag true	
			if (flag_model2 && flag_model2_recognise_start){
				
				// GPU Process start
				
				// *********************************************************
				// 1.binary the opengl color image use gpu
				launch_kernal_image_binary(gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_pre_ptr, cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_camera_rgb_image, gpu_memory_rgb24_pre_image_ptr, cuda_data.device_memory_gl_cuda_interop_color_memory, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, 10);
					
				launch_kernal_image_gaussian_blur(gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_now_ptr, 512, 512);
				launch_kernal_image_gaussian_blur(gpu_memory_grey_image_pre_ptr, gpu_memory_grey_image_pre_ptr, 512, 512);

				//launch_kernal_image_contour(cuda_data.device_memory_mask_contour_image, cuda_data.device_memory_mask_binary_image, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
				
				// 2.calculate histogram use gpu [only update when new frame come-in]
				if (flag_new_frame){
					flag_new_frame = false;
					launch_kernal_calculate_histogram(merge_alpha_f, merge_alpha_b, 
													cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_mask_binary_image, 
													cuda_data.device_memory_histogram_not_normalized_f_model3, cuda_data.device_memory_histogram_not_normalized_b_model3, 
													cuda_data.device_memory_p_f_model3, cuda_data.device_memory_p_b_model3, 
													cuda_data.device_memory_total_pixel_f_and_b, 
													CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, flag_if_model3_histogram_initialized);
					if (flag_if_model3_histogram_initialized == 0) flag_if_model3_histogram_initialized = 1;
				}
				
				// 3.calculate image distance-transfrom in gpu [cost 1.6 [ms]]
				// TODO : Implement this in multi-thread in CPU.[cost > 5 [ms], give-up]
				/*
				cuda_data.host_memory_roi[0] = 0;
				cuda_data.host_memory_roi[1] = 0;
				cuda_data.host_memory_roi[2] = CAMERA_IMAGE_WIDTH;
				cuda_data.host_memory_roi[3] = CAMERA_IMAGE_HEIGHT;
				cuda_data.host_memory_roi[4] = CAMERA_IMAGE_WIDTH;
				cuda_data.host_memory_roi[5] = CAMERA_IMAGE_HEIGHT;
				launch_kernal_processDT(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, cuda_data.host_memory_roi,
										cuda_data.tmp_device_memory_dt_image_step1, cuda_data.tmp_device_memory_pos_y_step1, cuda_data.tmp_device_memory_dt_z_image, cuda_data.tmp_device_memory_dt_v_image);
				*/
				launch_raycast_sdf_kernal(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, 512, 512);
				
				// 4.calculate jacobin use gpu
				// Get depth data then upload to GPU
				//glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);
				//copy_to_device_memory(cuda_data.device_memory_gl_depth_image, cuda_data.host_memory_gl_depth_image, CAMERA_IMAGE_WIDTH * CAMERA_IMAGE_HEIGHT * sizeof(float));
				if (0){
				launch_kernal_process_JACOBIN(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
											cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
											cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
											cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
											cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
											cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
											cuda_data.device_memory_J_55, 
											model2_curve_setting, 
											cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
											cuda_data.device_memory_gl_cuda_interop_depth_memory, 
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
											cuda_data.device_memory_p_f_model3, cuda_data.device_memory_p_b_model3, 
											zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);							
				}else{
					launch_kernal_process_JACOBIN_Proposed(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
											cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
											cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
											cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
											cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
											cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
											cuda_data.device_memory_J_55, 
											model2_curve_setting, 1.0f,
											1.2f, 1.0f,// 0.006f, 0.1f for blancing energy.
											cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
											cuda_data.device_memory_gl_depth_image, 
											gpu_memory_disparty_image,
											gpu_memory_cut_grey_image_now_ptr, gpu_memory_cut_grey_image_pre_ptr, 
											gpu_memory_grey_image_now_ptr, gpu_memory_grey_image_pre_ptr,
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
											cuda_data.device_memory_p_f_model2, cuda_data.device_memory_p_b_model2, 
											zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);	
				}
				
				
				// 5.calculate result matrix reduction use gpu. [TODO : Make this more nice/fast]
				
				launch_kernal_reduction_multi_array(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
													cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
													cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
													cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
													cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
													cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
													cuda_data.device_memory_J_55,
													cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
													cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
													cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
													cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
													cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
													cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
													cuda_data.device_memory_J_55, reduction_size);
				launch_kernal_merge_result_matrix(cuda_data.device_memory_result_matrix, 
												  cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
												  cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
												  cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
												  cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
												  cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
												  cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
												  cuda_data.device_memory_J_55);
				// GPU process END
			
			
				// copy jacobin vector and hessian matrix to host memory
				copy_to_host_memory(&result_vector[0], cuda_data.device_memory_result_matrix, 27 * sizeof(float));
			
				// assign jacobian
				jacobin_vector_ptr[0] = result_vector[0];
				jacobin_vector_ptr[1] = result_vector[1];
				jacobin_vector_ptr[2] = result_vector[2]; 
				jacobin_vector_ptr[3] = result_vector[3];
				jacobin_vector_ptr[4] = result_vector[4];
				jacobin_vector_ptr[5] = result_vector[5];
		
				// assign hessian row1
				hessian_ptr[0] = result_vector[6];
				hessian_ptr[1] = result_vector[7];
				hessian_ptr[2] = result_vector[8];
				hessian_ptr[3] = result_vector[9];
				hessian_ptr[4] = result_vector[10];
				hessian_ptr[5] = result_vector[11];
		
				// assign hessian row2
				hessian_ptr[6] = result_vector[7];
				hessian_ptr[7] = result_vector[12];
				hessian_ptr[8] = result_vector[13];
				hessian_ptr[9] = result_vector[14];
				hessian_ptr[10] = result_vector[15];
				hessian_ptr[11] = result_vector[16];
		
				// assign hessian row3
				hessian_ptr[12] = result_vector[8];
				hessian_ptr[13] = result_vector[13];
				hessian_ptr[14] = result_vector[17];
				hessian_ptr[15] = result_vector[18];
				hessian_ptr[16] = result_vector[19];
				hessian_ptr[17] = result_vector[20];
		
				// assign hessian row4
				hessian_ptr[18] = result_vector[9];
				hessian_ptr[19] = result_vector[14];
				hessian_ptr[20] = result_vector[18];
				hessian_ptr[21] = result_vector[21];
				hessian_ptr[22] = result_vector[22];
				hessian_ptr[23] = result_vector[23];
		
				// assign hessian row5
				hessian_ptr[24] = result_vector[10];
				hessian_ptr[25] = result_vector[15];
				hessian_ptr[26] = result_vector[19];
				hessian_ptr[27] = result_vector[22];
				hessian_ptr[28] = result_vector[24];
				hessian_ptr[29] = result_vector[25];
		
				// assign hessian row6
				hessian_ptr[30] = result_vector[11];
				hessian_ptr[31] = result_vector[16];
				hessian_ptr[32] = result_vector[20];
				hessian_ptr[33] = result_vector[23];
				hessian_ptr[34] = result_vector[25];
				hessian_ptr[35] = result_vector[26];
				
				// Leverberg-Maqd method
				hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
				hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
				hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
				hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
				hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
				hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
				// cholesky inverse calculation of hessian matrix
				cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);
				
				//////////////////////////////////////////////////////////////
				//////////// Prediction steps with Kalman-Filter /////////////
				//////////////////////////////////////////////////////////////
		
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
				object3_model_mat4 = update * object3_model_mat4;
			}
		}
		
		/// ------
		///----------------------------------------------------------
		/// PWP3D Process End ---------------------------------
		
		copy_device_to_device_memory(gpu_memory_rgb24_pre_image_ptr, cuda_data.device_memory_camera_rgb_image, 512 * 512 * 3);
		/*
		copy_to_host_memory(image1_ptr, gpu_memory_grey_image_now_ptr, 512 * 512);
		copy_to_host_memory(image2_ptr, gpu_memory_grey_image_pre_ptr, 512 * 512);
		cv::imshow("pre image", image2_);
		cv::imshow("wenti image", image1_);
		cv::waitKey(1);
		*/
		//if (flag_first_frame) flag_first_frame = false;
		
		/*
		/// Draw all recognised objects
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
		
		draw_model_shader.use();
		if (flag_model1){
			draw_model_shader.setMat4("model", object1_model_mat4);
			Object_Model1.Draw();
		}
		
		if (flag_model2){
			draw_model_shader.setMat4("model", object1_model_mat4);
			Object_Model2.Draw();
		}
		
		
		draw_model_shader.unuse();
		
		// Get rendered color image and depth image in gpu
		{
			cudaArray_t Arr_color;
			cudaGraphicsMapResources(1, &cuda_object_color_resource, 0);
			cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_object_color_resource, 0, 0);
			cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_color_memory, CAMERA_IMAGE_WIDTH * 4, Arr_color, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);
			cudaGraphicsUnmapResources(1, &cuda_object_color_resource, 0);// Once completed, Dont forgot to Unmap opengl texture from gpu resources
		}
		
		*/
		/////////////////////////////////////////
		//////// World Scene Frame Buffer ///////
		/////////////////////////////////////////
		/*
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
		
		// update view matrix
		visualize_camera_view_matrix = target_cam.GetViewMatrix();
		
		/// render original axis
		glLineWidth(4.5f);
		
		// render world axis
		axis_shader.use();
		axis_shader.setMat4("model", glm::mat4(1.0f));
		axis_shader.setMat4("view", visualize_camera_view_matrix);
		original_axis.Draw();
		
		//glLineWidth(2.0f);
		// render object axis
		//axis_shader.setMat4("model", glm::translate(object1_model_mat4, glm::vec3(0.0f, 0.0f, .2f)));
		//original_axis.Draw();
		axis_shader.unuse();
		
		// render object model
		
		if (flag_model2){
			draw_model_shader.use();
			draw_model_shader.setMat4("view", visualize_camera_view_matrix);
			draw_model_shader.setMat4("model", object1_model_mat4);
			Object_Model2.Draw();
			draw_model_shader.unuse();
		}
		*/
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
		quad_shader.use();
		quad_shader.setMat4("projection", glm::mat4(1.0f));
		quad_shader.setMat4("view", glm::mat4(1.0f));
		static glm::mat4 left_model_tran_mat4 = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -1.0f));
		quad_shader.setMat4("model", left_model_tran_mat4);
		
		/// object 1
		///-------------------------------------------------------------
		///-------------------------------------------------------------
		// update left screen texture use CUDA
		launch_kernal_addweight(cuda_data.device_memory_gl_cuda_interop_color_memory_pwp3d, cuda_data.device_memory_camera_rgb_image, 0.3, 0.7, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		// Map opengl texture to gpu resources, then copy result to opengl texture
		
		cudaArray_t Arr_color;
		cudaGraphicsMapResources(1, &cuda_overlay_scene_color_resource_pwp3d, 0);
        cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_overlay_scene_color_resource_pwp3d, 0, 0);
        cudaMemcpy2DToArray(Arr_color, 0, 0, cuda_data.device_memory_gl_cuda_interop_color_memory_pwp3d, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);

		// Unmap opengl texture from gpu resources
		cudaGraphicsUnmapResources(1, &cuda_overlay_scene_color_resource_pwp3d, 0);
		
		/// object 2
		///-------------------------------------------------------------
		///-------------------------------------------------------------
		// update left screen texture use CUDA
		launch_kernal_addweight(cuda_data.device_memory_gl_cuda_interop_color_memory_texture, cuda_data.device_memory_camera_rgb_image, 0.3, 0.7, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		// Map opengl texture to gpu resources, then copy result to opengl texture
		
		//cudaArray_t Arr_color;
		cudaGraphicsMapResources(1, &cuda_overlay_scene_color_resource_texture, 0);
        cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_overlay_scene_color_resource_texture, 0, 0);
        cudaMemcpy2DToArray(Arr_color, 0, 0, cuda_data.device_memory_gl_cuda_interop_color_memory_texture, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);

		// Unmap opengl texture from gpu resources
		cudaGraphicsUnmapResources(1, &cuda_overlay_scene_color_resource_texture, 0);
		
		/// object 3
		///-------------------------------------------------------------
		///-------------------------------------------------------------
		// update left screen texture use CUDA
		launch_kernal_addweight(cuda_data.device_memory_gl_cuda_interop_color_memory, cuda_data.device_memory_camera_rgb_image, 0.3, 0.7, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		// Map opengl texture to gpu resources, then copy result to opengl texture
		
		//cudaArray_t Arr_color;
		cudaGraphicsMapResources(1, &cuda_overlay_scene_color_resource, 0);
        cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_overlay_scene_color_resource, 0, 0);
        cudaMemcpy2DToArray(Arr_color, 0, 0, cuda_data.device_memory_gl_cuda_interop_color_memory, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);

		// Unmap opengl texture from gpu resources
		cudaGraphicsUnmapResources(1, &cuda_overlay_scene_color_resource, 0);
		
		
			
		// bind texture image rendered as framebuffer
		
		
		// draw on default frame 
		/// Only pwp3d
		glBindTexture(GL_TEXTURE_2D, overlay_scene_color_tex_pwp3d.Get_ID());
		left_quad.Draw();
		
		
		/// Only Texture
		glBindTexture(GL_TEXTURE_2D, overlay_scene_color_tex_texture.Get_ID());
		middle_quad.Draw();
		
		
		/// PWP + Texture
		glBindTexture(GL_TEXTURE_2D, overlay_scene_color_tex.Get_ID());
		right_quad.Draw();
		
		quad_shader.unuse();
		
		// sending result to matlab use Udp
		/*
		float result_send[12] = {0.0f};

		result_send[0] = object1_model_mat4[0][0];
		result_send[1] = object1_model_mat4[0][1];
		result_send[2] = object1_model_mat4[0][2];
			
		result_send[3] = object1_model_mat4[1][0];
		result_send[4] = object1_model_mat4[1][1];
		result_send[5] = object1_model_mat4[1][2];
			
		result_send[6] = object1_model_mat4[2][0];
		result_send[7] = object1_model_mat4[2][1];
		result_send[8] = object1_model_mat4[2][2];
			
		result_send[9] = object1_model_mat4[3][0];
		result_send[10] = object1_model_mat4[3][1];
		result_send[11] = object1_model_mat4[3][2];
		
		Udp_Engine::Get_handle().Send_to(result_send, 12, "127.0.0.1", 9989);
		*/
		//recording img in gpu memory
		if (flag_recording_start){
			std::cout<<" In record Loop "<<std::endl;
			static unsigned long offset_index = 0;
			if (offset_index != 3145728000){// [6291456000] = 10s * 200[Hz] * 512[Height] * [512 * 3][Weight] * 4[RGBA]
				// left image[Only pwp3d]
				cudaMemcpy(&memory_for_result_img[offset_index], cuda_data.device_memory_gl_cuda_interop_color_memory_pwp3d, 512 * 512 * 4, cudaMemcpyDeviceToHost);
				
				// middle image
				cudaMemcpy(&memory_for_result_img[offset_index + 512 * 512 * 4], cuda_data.device_memory_gl_cuda_interop_color_memory_texture, 512 * 512 * 4, cudaMemcpyDeviceToHost);
				
				// right image
				cudaMemcpy(&memory_for_result_img[offset_index + 2 * 512 * 512 * 4], cuda_data.device_memory_gl_cuda_interop_color_memory, 512 * 512 * 4, cudaMemcpyDeviceToHost);
			}else{
				flag_recording_start = 0;
				break;
			}
			offset_index = offset_index + 512 * 512 * 4 * 3;
		}
		
		// measure time
		auto currentTime = glfwGetTime();
		//std::cout<<"time cost is : "<<1000*(currentTime-start_time)<<" [ms]"<<std::endl;
		
		// -------------------------------------------------------------------------------
		glfwSwapBuffers(window);  
		glfwPollEvents();   
	}
	
	std::cout<<" Break the main loop. "<<std::endl;
	free_device_memory(gpu_memory_raw_image_ptr);
	free_device_memory(gpu_memory_rgb24_pre_image_ptr);
	free_device_memory(gpu_memory_grey_image_now_ptr);
	free_device_memory(gpu_memory_grey_image_pre_ptr);
	
	//for (int i = 0; i != 27; i++) cudaStreamDestroy(streams[i]);
	/**/
	// post-processing for recording result
	std::cout<<" make the result vedio... "<<std::endl;
	
	// C4
	cv::Mat left_tmp_vedio_img(512, 512, CV_8UC4);
	auto ptr_left_tmp_vedio_img = left_tmp_vedio_img.ptr<unsigned char>(0);
	
	cv::Mat middle_tmp_vedio_img(512, 512, CV_8UC4);
	auto ptr_middle_tmp_vedio_img = middle_tmp_vedio_img.ptr<unsigned char>(0);
	
	cv::Mat right_tmp_vedio_img(512, 512, CV_8UC4);
	auto ptr_right_tmp_vedio_img = right_tmp_vedio_img.ptr<unsigned char>(0);
	
	// Define the codec and create VideoWriter object.The output is stored in 'outcpp.avi' file. 
	cv::VideoWriter left_video("left_outcpp.avi", CV_FOURCC('M','J','P','G'), 30, cv::Size(512,512)); 
	cv::VideoWriter middle_video("middle_outcpp.avi", CV_FOURCC('M','J','P','G'), 30, cv::Size(512,512)); 
	cv::VideoWriter right_video("right_outcpp.avi", CV_FOURCC('M','J','P','G'), 30, cv::Size(512,512)); 
	
	for (int img_num = 0; img_num != 10 * (100); img_num++){
		// copy 1 frame to cv::Mat
		/// left image
		for (unsigned long i =0; i != 512 * 512 * 4; i++){
			ptr_left_tmp_vedio_img[i] = memory_for_result_img[img_num * 512 * 512 * 3 * 4 + 0 * 512 * 512 * 4 + i];
			ptr_middle_tmp_vedio_img[i] = memory_for_result_img[img_num * 512 * 512 * 3 * 4 + 1 * 512 * 512 * 4 + i];
			ptr_right_tmp_vedio_img[i] = memory_for_result_img[img_num * 512 * 512 * 3 * 4 + 2 * 512 * 512 * 4 + i];
		}
		
		//cv::cvtColor(rgb_vedio_img, rgb_vedio_img, CV_RGB2BGR);
		cv::putText(left_tmp_vedio_img, "PWP3D Energy", cv::Point2f(100,100), cv::FONT_HERSHEY_PLAIN, 2,  cv::Scalar(255,255,0,255), 2);
		cv::putText(middle_tmp_vedio_img, "Texture Energy", cv::Point2f(100,100), cv::FONT_HERSHEY_PLAIN, 2,  cv::Scalar(255,255,0,255), 2);
		cv::putText(right_tmp_vedio_img, "PWP3D + Texture", cv::Point2f(100,100), cv::FONT_HERSHEY_PLAIN, 2,  cv::Scalar(255,255,0,255), 2);
		
		
		
		// Write the frame into the file 'outcpp.avi'
		//video.write(rgb_vedio_img);
		left_video << left_tmp_vedio_img;
		middle_video << middle_tmp_vedio_img;
		right_video << right_tmp_vedio_img;
		
		// Display the resulting frame    
		cv::imshow( "left video img", left_tmp_vedio_img );
		cv::imshow( "middle video img", middle_tmp_vedio_img );
		cv::imshow( "right video img", right_tmp_vedio_img );
  
		// Press  ESC on keyboard to  exit
		char c = (char)cv::waitKey(30);
		if( c == 27 ) break;
	}
	
	left_video.release();
	middle_video.release();
	right_video.release();
	
	
	delete[] result_vector;
	delete[] device_memory_instric_matrix_K;
	delete[] device_memory_K_matrix_inverse;
	delete[] memory_for_result_img;
	
	// Stop the camera
    printf("Stopping acquisition...\n");
	xiStopAcquisition(xiH);
	xiCloseDevice(xiH);
	
	
	/*cv::imwrite("save_img.jpg", img_mask_buffer);
	std::ofstream myfile;
	myfile.open ("dtfsfssfffssssssssssssss_result.txt");
	myfile << "cpu image depth" << std::endl;
	myfile << img_depth_buffer<< std::endl;
	myfile << "gpu image depth" << std::endl;
	myfile << test_gpu_depth_image<< std::endl;
	myfile.close();*/
}
  
void pwp3d::Destory_all(){
	cuda_data.Free();
	cudaGraphicsUnregisterResource(cuda_object_color_resource);
	cudaGraphicsUnregisterResource(cuda_object_depth_resource);
	cudaGraphicsUnregisterResource(cuda_overlay_scene_color_resource);
}

void pwp3d::framebuffer_size_callback_impl(GLFWwindow* window, int width, int height){
	this -> width = width;
	this -> height = height;
	
	glViewport(0, 0, width, height);
	
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)CAMERA_IMAGE_HEIGHT)/((float)CAMERA_IMAGE_WIDTH);
	auto tan_window = ((float)height)/(((float)width)/3.0f);
	/*
	auto h_scale = 1.0f;
	auto w_scale = 1.0f;
	
	if(tan_image >= tan_window){
		auto useful_image_width = (float)height / tan_image;
		w_scale = useful_image_width / (((float)width)/3.0f);
	}else{
		auto useful_image_height = (float)width / 3.0 * tan_image;
		h_scale = useful_image_height / ((float)height);
	}
	*/
	/* left screen vertices, index */
	const std::vector<float> left_eye_quad_vertices = {-1.0f, -1.0f, -0.0f, 0.0f, 1.0f, //left_bottom
												-1.0f , 1.0f, 0.0f, 0.0f, 0.0f, // left_top
												 -0.333333f , -1.0f , 0.0f, 1.0f, 1.0f, // right_bottom
												 -0.333333f , 1.0f , 0.0f, 1.0f, 0.0f}; // right_top
												 
	const std::vector<unsigned int> left_eye_quad_index = { 0, 1, 2,
															1, 3, 2 };
															
	/* right screen vertices, index */
	const std::vector<float> right_eye_quad_vertices = {-0.333333f , -1.0f , 0.0f, 0.0f, 1.0f, //left_bottom
												-0.333333f , 1.0f , 0.0f, 0.0f, 0.0f, // left_top
												 0.333333f , -1.0f , 0.0f, 1.0f, 1.0f, // right_bottom
												 0.333333f , 1.0f , 0.0f, 1.0f, 0.0f}; // right_top
												 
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
		
		if (flag_model2){
			flag_model2 = 0;
			flag_model2_recognise_start = 0;
			object1_model_mat4 = glm::mat4(1.0f);
			object1_model_mat4 = glm::translate(object1_model_mat4, glm::vec3(0.0, 0.0, 1.0));; // driller
			object1_model_mat4 = glm::rotate(object1_model_mat4, 1.57f, glm::vec3(-1.0f, 0.5f, 0.0f)); // drillers
			object1_model_mat4 = glm::scale(object1_model_mat4, glm::vec3(0.001,0.001,0.001));
			
			object2_model_mat4 = glm::mat4(1.0f);
			object2_model_mat4 = glm::translate(object2_model_mat4, glm::vec3(0.0, 0.0, 1.0));; // driller
			object2_model_mat4 = glm::rotate(object2_model_mat4, 1.57f, glm::vec3(-1.0f, 0.5f, 0.0f)); // drillers
			object2_model_mat4 = glm::scale(object2_model_mat4, glm::vec3(0.001,0.001,0.001));
			
			object3_model_mat4 = glm::mat4(1.0f);
			object3_model_mat4 = glm::translate(object3_model_mat4, glm::vec3(0.0, 0.0, 1.0));; // driller
			object3_model_mat4 = glm::rotate(object3_model_mat4, 1.57f, glm::vec3(-1.0f, 0.5f, 0.0f)); // drillers
			object3_model_mat4 = glm::scale(object3_model_mat4, glm::vec3(0.001,0.001,0.001));
			
			flag_if_model1_histogram_initialized = 0;
			flag_if_model2_histogram_initialized = 0;
			flag_if_model3_histogram_initialized = 0;
		}
		
		//object1_model_mat4 = glm::translate(object1_model_mat4, glm::vec3(-0.0f, .0f, 500.0f)); 
		//object1_model_mat4 = glm::rotate(object1_model_mat4, 3.1415926f, glm::vec3(0.0f, 0.0f, 1.0f));
	}
	
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){

	}
	
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_N) == GLFW_PRESS){
		cv::Mat img_openGL_color_buffer(512, 512, CV_8UC4);
		auto img_openGL_color_ptr = img_openGL_color_buffer.ptr<unsigned char>(0);
		
		cv::Mat img_openGL_depth_buffer(512, 512, CV_8UC4);
		auto img_openGL_depth_ptr = img_openGL_depth_buffer.ptr<unsigned char>(0);
		
		unsigned char* p = (unsigned char*)cuda_data.device_memory_gl_cuda_interop_depth_memory;
		copy_to_host_memory(img_openGL_color_ptr, cuda_data.device_memory_gl_cuda_interop_color_memory, 512 * 512 * 4);
		copy_to_host_memory(img_openGL_depth_ptr, p, 512 * 512 * 4);
		
		cv::imwrite("img_openGL_color_buffer.jpg", img_openGL_color_buffer);
		cv::imwrite("img_openGL_depth_buffer.jpg ", img_openGL_depth_buffer);
	}
	
	
	
	if (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS){
		flag_only_pwp = true;
	}
	
	if (glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS){
		flag_only_pwp = false;
	}
	
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_B) == GLFW_PRESS){
		flag_model2 = 1;
	}
	
	if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS){
		flag_recording_start = 1;
	}
	
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS){
		
		if (flag_model2){
			flag_model2_recognise_start = 1;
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
		
		target_cam.Rotate(rX,-rY, 0);
	
		old_x = x;
		old_y = y;
	}
}

void pwp3d::scroll_callback_impl(GLFWwindow* window, double dx, double dy){
	static auto old_y = 0.0;
	static auto dist = 0.0;
	
	dist += ( dy - old_y )/5.0f;
	target_cam.Zoom(dist);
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
	
	ros::init(argc, argv, "pwp3d_node");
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


