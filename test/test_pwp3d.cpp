// c++
#include <fstream>
#include <iostream>

// ros
#include <ros/ros.h>

// SE3
#include <TooN/se3.h>

// opencv
#include <opencv2/opencv.hpp>

// glfw3 warpper
#include <opengl/glfw_window.h>

// opengl engine
#include <opengl/old/mesh.h>
#include <opengl/old/model.h>
#include <opengl/shader.h>
#include <opengl/texture2D.h>
#include <opengl/mesh.h>
#include <opengl/camera.h>
#include <opengl/axis.h>

// glm math
#include <glm/glm.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/string_cast.hpp>

// timer
#include <timer/timer.h>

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

const int GL_WINDOW_WIDTH = 512 * 2;
const int GL_WINDOW_HEIGHT = 512;

// camera parameter
int camera_state = 0;
int camera_first_move = 0;

glm::mat4 model(1.0);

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
    
    // Framebuffer objects for object-1
    GLuint fbo_object_scene;
    GLuint object_scene_color_texture;
    GLuint object_scene_depth_texture;
	
	// Framebuffer objects for Visualized results
    GLuint fbo_world_scene;
    GLuint world_scene_color_texture;
    GLuint world_scene_depth_texture;
    
	// Texture for Visualize results
	Texture2D overlay_scene_color_tex;
	
	// Mesh for Visualize results
	mesh left_quad;
    mesh right_quad;
    
    // Cuda resources
    cudaGraphicsResource* cuda_object_color_resource;
	cudaGraphicsResource* cuda_overlay_scene_color_resource;
	cudaGraphicsResource* cuda_world_scene_color_resource;
    
    //////////////////////////
    // UTILS FUNCTION
    //////////////////////////
    float norm_(float* twist){
		auto tmp_ = sqrt(twist[0] * twist[0] + twist[1] * twist[1] + twist[2] * twist[2] + twist[3] * twist[3] + twist[4] * twist[4] + twist[5] * twist[5]);
		return tmp_;
	}
};

pwp3d::pwp3d(ros::NodeHandle& nh_):n(nh_){
	cuda_object_color_resource = nullptr;
	cuda_overlay_scene_color_resource = nullptr;
	cuda_world_scene_color_resource = nullptr;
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

void pwp3d::Initilize(){
	// Init shader
	draw_model_shader.Generate("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/load_model.vert", "/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/load_model.frag");
	quad_shader.Generate("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/quad_shader.vert", "/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/quad_shader.frag");
	axis_shader.Generate("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/axis_shader.vert", "/home/ubuntu-mate/catkin_research/src/pwp3d_perception/shader/axis_shader.frag");
	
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
	
	// Init framebuffer
	//frame.Generate(512, 512);
	FrameBuffer_Start_up(fbo_object_scene, object_scene_color_texture, object_scene_depth_texture, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	FrameBuffer_Start_up(fbo_world_scene, world_scene_color_texture, world_scene_depth_texture, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	
	// Register CUDA resource
    cudaGraphicsGLRegisterImage(&cuda_object_color_resource, object_scene_color_texture, GL_TEXTURE_2D, cudaGraphicsMapFlagsReadOnly);
    cudaGraphicsGLRegisterImage(&cuda_overlay_scene_color_resource, overlay_scene_color_tex.Get_ID(), GL_TEXTURE_2D, cudaGraphicsMapFlagsWriteDiscard);
    
	
	// Init cuda data
	cuda_data.Init(CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH);
	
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
    Model ourModel("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/drill/drill.obj");
	
	//////////////////////////////////////
	//////// Camera Instric Matrix ///////
	//////////////////////////////////////
	float* device_memory_instric_matrix_K = new float[9];
	device_memory_instric_matrix_K[0] = 256.1667;
	device_memory_instric_matrix_K[2] = 256.1667;
	device_memory_instric_matrix_K[4] = 256.1667;
	device_memory_instric_matrix_K[5] = 256.1667;
	device_memory_instric_matrix_K[8] = 1.0;
	copy_to_device_memory(cuda_data.device_memory_instric_matrix_K, device_memory_instric_matrix_K, 9 * sizeof(float));
	
	float* device_memory_K_matrix_inverse = new float[9];
	device_memory_K_matrix_inverse[0] = 0.0039;
	device_memory_K_matrix_inverse[2] = -1.0;
	device_memory_K_matrix_inverse[4] = 0.0039;
	device_memory_K_matrix_inverse[5] = -1.0;
	device_memory_K_matrix_inverse[8] = 1.0;
	copy_to_device_memory(cuda_data.device_memory_K_matrix_inverse, device_memory_K_matrix_inverse, 9 * sizeof(float));
	
	//cv::Mat camera_image(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8UC3);
	cv::Mat camera_image = cv::imread("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/test/test_img/test2.jpg");
	//cv::cvtColor(camera_image, camera_image, CV_BGR2RGB);
	auto camera_image_ptr = camera_image.ptr<unsigned char>(0);
	
	// define image mask and depth image
	cv::Mat img_mask_buffer(height, width, CV_8UC1);
    cv::Mat img_depth_buffer(height, width, CV_32FC1);
    cuda_data.host_memory_gl_mask_image = img_mask_buffer.ptr<unsigned char>(0);
	cuda_data.host_memory_gl_depth_image = img_depth_buffer.ptr<float>(0);
			
	/////////////////////////////////////////////
	////// CUDA STREAM DEFINEATION //////////////
	/////////////////////////////////////////////
	cudaStream_t stream_1, stream_2;
	cudaStreamCreate(&stream_1);
	cudaStreamCreate(&stream_2);
	//for (int i = 0; i != 27; i++) cudaStreamCreate(&streams[i]);
	//cublasHandle_t handle;
	//cublasCreate_v2(&handle);
	
	/////////////////////////////////////////////
	///// View Matrix and Projection Matrix /////
	/////////////////////////////////////////////
	float zn = 0.1f;
	float zf = 100.5f;
	
	// Real-world camera View Matrix
	draw_model_shader.use();
	glm::mat4 realworld_camera_view_matrix(1.0f);
	realworld_camera_view_matrix[1][1] = -1.0f;
	realworld_camera_view_matrix[2][2] = -1.0f;
	draw_model_shader.setMat4("view", realworld_camera_view_matrix);
	
	// Visualize View Matrix
	glm::mat4 visualize_camera_view_matrix = realworld_camera_view_matrix;
	
	// FrameBuffer Projection Matrix
	auto framebuffer_project_matrix = glm::perspective(glm::radians(45.0f), (float)CAMERA_IMAGE_WIDTH / (float)CAMERA_IMAGE_HEIGHT, zn, zf);
	framebuffer_project_matrix[1][1] *= -1.0f;
	draw_model_shader.setMat4("projection", framebuffer_project_matrix);
	draw_model_shader.unuse();
	
	// Modify axis shader state
	axis_shader.use();
	axis_shader.setMat4("projection", framebuffer_project_matrix);
	//axis_shader.setMat4("view", realworld_camera_view_matrix);
	axis_shader.setMat4("model", glm::mat4(1.0f));
	axis_shader.unuse();
	
	// Default Buffer Projection Matrix
	auto default_project_matrix = glm::perspective(glm::radians(45.0f), (float)CAMERA_IMAGE_WIDTH / (float)CAMERA_IMAGE_HEIGHT, zn, zf);
	
	/*
	glm::mat4 gl(1.0f);
	gl[0][0] = device_memory_instric_matrix_K[0] * 2.0 / 512.0;
	gl[0][1] = 0.0f;
	gl[0][2] = 0.0f;
	gl[0][3] = 0.0f;
	
	gl[1][0] = 0.0f;
	gl[1][1] = -device_memory_instric_matrix_K[0] * 2.0 / 512.0;
	gl[1][2] = 0.0f;
	gl[1][3] = 0.0f;
	
	gl[2][0] = 0.0f;
	gl[2][1] = 0.0f;
	gl[2][2] = ( zn + zf )/( zn - zf );
	gl[2][3] = -1.0f;
	
	gl[3][0] = 0.0f;
	gl[3][1] = -0.0f;
	gl[3][2] = 2 * zn * zf/( zn - zf );
	gl[3][3] = 0.0f;*/
	
	
	
    
    ///////////////////////////////
    //// Model Init Posture ///////
    ///////////////////////////////
	
	//model = glm::translate(model, glm::vec3(.31f, .45f, 2.0f)); // bowl.jpg
    //model = glm::rotate(model, float(M_PI), glm::vec3(1.0f, -.0f, 0.0f)); // bowl.jpg
    //model = glm::rotate(model, -0.5f, glm::vec3(1.0f, 0.0f, 0.0f)); // bowl.jpg
	  
	model = glm::translate(model, glm::vec3(-.35f, .40f, 2.0f)); // test2.jpg
    model = glm::rotate(model, 1.57f, glm::vec3(1.0f, -.0f, 0.0f)); // test2.jpg
    model = glm::rotate(model, 1.57f, glm::vec3(0.0f, 0.0f, 1.0f)); // test2.jpg
    
    //model = glm::translate(model, glm::vec3(.05f, .40f, 1.7f)); // test4.jpg
    //model = glm::rotate(model, 1.57f, glm::vec3(1.0f, -.0f, 0.0f)); // test4.jpg
    //model = glm::rotate(model, 1.57f - 1.5f, glm::vec3(0.0f, 0.0f, 1.0f)); // test4.jpg
    
    //model = glm::translate(model, glm::vec3(-.35f, .40f, 2.0f)); // ken
    //model = glm::rotate(model, 1.57f, glm::vec3(1.0f, -.0f, 0.0f)); // ken
    //model = glm::rotate(model, 1.57f, glm::vec3(0.0f, 0.0f, 1.0f)); // ken
    
    // initial update matrix
    glm::mat4 update(1.0);
    
    /////////////////////////////////////////
    /////// Result Visualization ////////////
    /////////////////////////////////////////
    cv::Mat result_image;
	result_image.create(CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, CV_8UC3);
	auto result_image_ptr = result_image.ptr<unsigned char>(0);
	
	//////////////////////////
	/////// DEBUG ////////////
    //////////////////////////
	
	////////////////////////////////////////
	///// Data Structures FOR Twist ////////
	////////////////////////////////////////
	float* result_vector = new float[27];
	
	cv::Mat hessian = cv::Mat::zeros(6, 6, CV_32FC1);
	cv::Mat jacobin_vector = cv::Mat::zeros(6, 1, CV_32FC1);
	cv::Mat twist = cv::Mat::zeros(6, 1, CV_32FC1);
	auto hessian_ptr = hessian.ptr<float>(0);
	auto jacobin_vector_ptr = jacobin_vector.ptr<float>(0);
	auto twist_ptr = twist.ptr<float>(0);
	
	////////////////////////////////////////
	///// Histogram Parameter //////////////
	////////////////////////////////////////
	int flag_if_histogram_initialized = 0;
	float merge_alpha_f = 0.001f;
	float merge_alpha_b = 0.002f;
	
	/////////////////////////////////////////
	///////////// Main Loop Parameter////////
	/////////////////////////////////////////
	const int i_num = 8;
	while(!glfwWindowShouldClose(window)){
		// start timer
		auto start_time = glfwGetTime();
		
		// input
		// -----
		processInput(window);

		// use framebuffer, then draw the model
		glBindFramebuffer(GL_FRAMEBUFFER, fbo_object_scene);
		
		// modify view port
		glViewport(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		// enable depth test
		glEnable(GL_DEPTH_TEST);
		
		// render mode
		glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		
		// shader on
		draw_model_shader.use();
		draw_model_shader.setMat4("projection", framebuffer_project_matrix);
		draw_model_shader.setMat4("view", realworld_camera_view_matrix);
		draw_model_shader.unuse();
		
		for (int k = 0; k!= i_num; k++){
			// ------
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
			// render the loaded model 
			draw_model_shader.use();
			draw_model_shader.setMat4("model", model);
			ourModel.Draw();
			draw_model_shader.unuse();
			// Map opengl texture to gpu resources
			cudaArray_t Arr_color;
			cudaGraphicsMapResources(1, &cuda_object_color_resource, 0);
            cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_object_color_resource, 0, 0);
            cudaMemcpy2DFromArray(cuda_data.device_memory_gl_cuda_interop_color_memory, CAMERA_IMAGE_WIDTH * 4, Arr_color, 0, 0, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);

			// Unmap opengl texture from gpu resources
			cudaGraphicsUnmapResources(1, &cuda_object_color_resource, 0);
			
			// 1 [ms]
			// download the mask image(3-channel is ok, but here choose 1-channel for speedup) and depth image
			//glReadPixels(0, 0, width, height, GL_RED, GL_UNSIGNED_BYTE,  img_mask_buffer.data);
			glReadPixels(0, 0, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT,  img_depth_buffer.data);
			
			// update image_mask and image_depth to GPU
			//copy_to_device_memory(cuda_data.device_memory_gl_mask_image, cuda_data.host_memory_gl_mask_image, 512 * 512);
			copy_to_device_memory(cuda_data.device_memory_gl_depth_image, cuda_data.host_memory_gl_depth_image, CAMERA_IMAGE_WIDTH * CAMERA_IMAGE_HEIGHT * sizeof(float));
		
			// update camera image to gpu 
			copy_to_device_memory(cuda_data.device_memory_camera_rgb_image, camera_image_ptr, CAMERA_IMAGE_WIDTH * CAMERA_IMAGE_HEIGHT * 3);

			// call gpu kernal to binary the image_mask(test pass)
			launch_kernal_image_binary(cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_gl_cuda_interop_color_memory, cuda_data.device_memory_total_pixel_f_and_b, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, 10);
			
			// call gpu kernal to extraected contour of image mask
			/*
			launch_kernal_image_contour(cuda_data.device_memory_mask_contour_image, cuda_data.device_memory_mask_binary_image, 512, 512);
			*/
			
			// 1.6 [ms]
			// call gpu kernal to calculate distance-transfrom of image_mask(test pass)
			cuda_data.host_memory_roi[0] = 0;
			cuda_data.host_memory_roi[1] = 0;
			cuda_data.host_memory_roi[2] = CAMERA_IMAGE_WIDTH;
			cuda_data.host_memory_roi[3] = CAMERA_IMAGE_HEIGHT;
			cuda_data.host_memory_roi[4] = CAMERA_IMAGE_WIDTH;
			cuda_data.host_memory_roi[5] = CAMERA_IMAGE_HEIGHT;
			launch_kernal_processDT(cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
									cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_mask_binary_image, cuda_data.host_memory_roi,
									cuda_data.tmp_device_memory_dt_image_step1, cuda_data.tmp_device_memory_pos_y_step1, cuda_data.tmp_device_memory_dt_z_image, cuda_data.tmp_device_memory_dt_v_image);
			
			// 1.6 [ms]
			// call gpu kernal to calculate histogram
			launch_kernal_calculate_histogram(merge_alpha_f, merge_alpha_b, 
											cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_mask_binary_image, 
											cuda_data.device_memory_histogram_not_normalized_f, cuda_data.device_memory_histogram_not_normalized_b, 
											cuda_data.device_memory_p_f, cuda_data.device_memory_p_b, 
											cuda_data.device_memory_total_pixel_f_and_b, 
											CAMERA_IMAGE_HEIGHT, CAMERA_IMAGE_WIDTH, flag_if_histogram_initialized);
			if (flag_if_histogram_initialized == 0) flag_if_histogram_initialized = 1;
			
			// calculate histogram of camera image use image_mask, then update result to gpu
			/*histogram_engine.Build_histogram(camera_image_ptr, cuda_data.host_memory_gl_mask_image, 512, 512);
			histogram_engine.Update_histogram();   
			histogram_engine.clear_buffer();
			copy_to_device_memory(cuda_data.device_memory_p_b, histogram_engine.normalised_b, histogram_engine.bins_all * sizeof(float));
			copy_to_device_memory(cuda_data.device_memory_p_f, histogram_engine.normalised_f, histogram_engine.bins_all * sizeof(float));*/
			
			// 1.9 [ms]
			// calculate J1~J6 of Energe function on gpu per pixel
			static float curve_num_s = 1.5f; // drill 
			//static float curve_num_s = 2.6f; // bowl
			launch_kernal_process_JACOBIN(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
										cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, 
										cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
										cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
										cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
										cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, 
										cuda_data.device_memory_J_55, 
										curve_num_s, 
										cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image, 
										cuda_data.device_memory_gl_depth_image, 
										cuda_data.device_memory_camera_rgb_image, cuda_data.device_memory_instric_matrix_K, cuda_data.device_memory_K_matrix_inverse, 
										cuda_data.device_memory_p_f, cuda_data.device_memory_p_b, 
										zf, zn, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT); 
			/*
			launch_kernal_calculate_H_e_and_delta_e(curve_num_s, cuda_data.device_memory_H_e, cuda_data.device_memory_delta_e, cuda_data.device_memory_dt_result_image, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
			launch_kernal_image_diff(cuda_data.device_memory_diff_x_image, cuda_data.device_memory_diff_y_image, cuda_data.device_memory_dt_result_image, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
			launch_kernal_calculateXYZ(cuda_data.device_memory_back_X, cuda_data.device_memory_back_Y, cuda_data.device_memory_back_Z,
										cuda_data.device_memory_gl_depth_image, cuda_data.device_memory_dt_result_image, cuda_data.device_memory_pos_x_dt_image, cuda_data.device_memory_pos_y_dt_image,
										cuda_data.device_memory_K_matrix_inverse, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, zn, zf);
			launch_kernal_calculate_J_and_JJT(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5,
										cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05,
										cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15,
										cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25,
										cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35,
										cuda_data.device_memory_J_44, cuda_data.device_memory_J_45,
										cuda_data.device_memory_J_55,
										cuda_data.device_memory_camera_rgb_image,
										cuda_data.device_memory_diff_x_image, cuda_data.device_memory_diff_y_image,
										cuda_data.device_memory_delta_e, cuda_data.device_memory_H_e,
										cuda_data.device_memory_p_f, cuda_data.device_memory_p_b, 
										cuda_data.device_memory_back_X, cuda_data.device_memory_back_Y, cuda_data.device_memory_back_Z,
										cuda_data.device_memory_instric_matrix_K,
										CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);*/

			// 2.3 [ms]
			// reduction matrix J*J^T and J^T
			/*
			launch_kernal_reduction_all_matrix(cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, 
												cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_05, cuda_data.device_memory_J_05, 
												cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, 
												cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, 
												cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, 
												cuda_data.device_memory_J_44, cuda_data.device_memory_J_44, 
												cuda_data.device_memory_J_55, 
												cuda_data.device_memory_result_matrix, streams);
			*/								
			
			
			static int reduction_size = CAMERA_IMAGE_HEIGHT * CAMERA_IMAGE_WIDTH;
			launch_kernal_matrix_reduction(cuda_data.device_memory_J0, cuda_data.device_memory_J0, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J1, cuda_data.device_memory_J1, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J2, cuda_data.device_memory_J2, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J3, cuda_data.device_memory_J3, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J4, cuda_data.device_memory_J4, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J5, cuda_data.device_memory_J5, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_00, cuda_data.device_memory_J_00, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_01, cuda_data.device_memory_J_01, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_02, cuda_data.device_memory_J_02, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_03, cuda_data.device_memory_J_03, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_04, cuda_data.device_memory_J_04, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_05, cuda_data.device_memory_J_05, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_11, cuda_data.device_memory_J_11, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_12, cuda_data.device_memory_J_12, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_13, cuda_data.device_memory_J_13, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_14, cuda_data.device_memory_J_14, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_15, cuda_data.device_memory_J_15, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_22, cuda_data.device_memory_J_22, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_23, cuda_data.device_memory_J_23, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_24, cuda_data.device_memory_J_24, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_25, cuda_data.device_memory_J_25, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_33, cuda_data.device_memory_J_33, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_34, cuda_data.device_memory_J_34, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_35, cuda_data.device_memory_J_35, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_44, cuda_data.device_memory_J_44, reduction_size);
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_45, cuda_data.device_memory_J_45, reduction_size);
		
			launch_kernal_matrix_reduction(cuda_data.device_memory_J_55, cuda_data.device_memory_J_55, reduction_size);
			launch_kernal_merge_result_matrix(cuda_data.device_memory_result_matrix, cuda_data.device_memory_J0, cuda_data.device_memory_J1, cuda_data.device_memory_J2, cuda_data.device_memory_J3, cuda_data.device_memory_J4, cuda_data.device_memory_J5, cuda_data.device_memory_J_00, cuda_data.device_memory_J_01, cuda_data.device_memory_J_02, cuda_data.device_memory_J_03, cuda_data.device_memory_J_04, cuda_data.device_memory_J_05, cuda_data.device_memory_J_11, cuda_data.device_memory_J_12, cuda_data.device_memory_J_13, cuda_data.device_memory_J_14, cuda_data.device_memory_J_15, cuda_data.device_memory_J_22, cuda_data.device_memory_J_23, cuda_data.device_memory_J_24, cuda_data.device_memory_J_25, cuda_data.device_memory_J_33, cuda_data.device_memory_J_34, cuda_data.device_memory_J_35, cuda_data.device_memory_J_44, cuda_data.device_memory_J_45, cuda_data.device_memory_J_55);
			
			// copy jacobin vector and hessian matrix to host memory
			copy_to_host_memory(&result_vector[0], cuda_data.device_memory_result_matrix, 27 * sizeof(float));
			
			// assign jacobin
			jacobin_vector_ptr[0] = result_vector[0];
			jacobin_vector_ptr[1] = result_vector[1];
			jacobin_vector_ptr[2] = result_vector[2]; 
			jacobin_vector_ptr[3] = result_vector[3];
			jacobin_vector_ptr[4] = result_vector[4];
			jacobin_vector_ptr[5] = result_vector[5];
		
			/////////////////////////////////////////
			// Improved LevenBerg-Marquardt Method //
			/////////////////////////////////////////
			static float wn = .01f; // IED parameter
			static float lamda = 0.003f; // ED parameter
		
			// assign row1
			hessian_ptr[0] = result_vector[6];
			hessian_ptr[1] = result_vector[7];
			hessian_ptr[2] = result_vector[8];
			hessian_ptr[3] = result_vector[9];
			hessian_ptr[4] = result_vector[10];
			hessian_ptr[5] = result_vector[11];
		
			// assign row2
			hessian_ptr[6] = result_vector[7];
			hessian_ptr[7] = result_vector[12];
			hessian_ptr[8] = result_vector[13];
			hessian_ptr[9] = result_vector[14];
			hessian_ptr[10] = result_vector[15];
			hessian_ptr[11] = result_vector[16];
		
			// assign row3
			hessian_ptr[12] = result_vector[8];
			hessian_ptr[13] = result_vector[13];
			hessian_ptr[14] = result_vector[17];
			hessian_ptr[15] = result_vector[18];
			hessian_ptr[16] = result_vector[19];
			hessian_ptr[17] = result_vector[20];
		
			// assign row4
			hessian_ptr[18] = result_vector[9];
			hessian_ptr[19] = result_vector[14];
			hessian_ptr[20] = result_vector[18];
			hessian_ptr[21] = result_vector[21];
			hessian_ptr[22] = result_vector[22];
			hessian_ptr[23] = result_vector[23];
		
			// assign row5
			hessian_ptr[24] = result_vector[10];
			hessian_ptr[25] = result_vector[15];
			hessian_ptr[26] = result_vector[19];
			hessian_ptr[27] = result_vector[22];
			hessian_ptr[28] = result_vector[24];
			hessian_ptr[29] = result_vector[25];
		
			// assign row6
			hessian_ptr[30] = result_vector[11];
			hessian_ptr[31] = result_vector[16];
			hessian_ptr[32] = result_vector[20];
			hessian_ptr[33] = result_vector[23];
			hessian_ptr[34] = result_vector[25];
			hessian_ptr[35] = result_vector[26];

			hessian_ptr[0] += lamda * hessian_ptr[0] + wn;
			hessian_ptr[7] += lamda * hessian_ptr[7] + wn;
			hessian_ptr[14] += lamda * hessian_ptr[14] + wn;
			hessian_ptr[21] += lamda * hessian_ptr[21] + wn;
			hessian_ptr[28] += lamda * hessian_ptr[28] + wn;
			hessian_ptr[35] += lamda * hessian_ptr[35] + wn;
		
			// cholesky inverse calculation of hessian matrix
			cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);
		
			/////////////////////////////////////////
			//////////// MAP se3 -> SE3 /////////////
			/////////////////////////////////////////
			TooN::Vector<6> v = TooN::makeVector(-twist_ptr[3], -twist_ptr[4], -twist_ptr[5], -twist_ptr[0], -twist_ptr[1], -twist_ptr[2]); // first 3-elements is translation, then is rotation 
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
		
			// update object-pose for next frame
			model = update * model;
			
		}
		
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
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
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
		
		glLineWidth(2.0f);
		// render object axis
		axis_shader.setMat4("model", glm::translate(model, glm::vec3(0.0f, 0.0f, .2f)));
		original_axis.Draw();
		axis_shader.unuse();
		
		// render object model 
		draw_model_shader.use();
		draw_model_shader.setMat4("view", visualize_camera_view_matrix);
		ourModel.Draw();
		draw_model_shader.unuse();
		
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
		
		// update left screen texture use CUDA
		launch_kernal_addweight(cuda_data.device_memory_gl_cuda_interop_color_memory, cuda_data.device_memory_camera_rgb_image, 0.3, 0.7, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
		
		// Map opengl texture to gpu resources, then copy result to opengl texture
		cudaArray_t Arr_color;
		cudaGraphicsMapResources(1, &cuda_overlay_scene_color_resource, 0);
        cudaGraphicsSubResourceGetMappedArray(&Arr_color, cuda_overlay_scene_color_resource, 0, 0);
        cudaMemcpy2DToArray(Arr_color, 0, 0, cuda_data.device_memory_gl_cuda_interop_color_memory, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_WIDTH * 4, CAMERA_IMAGE_HEIGHT, cudaMemcpyDeviceToDevice);

		// Unmap opengl texture from gpu resources
		cudaGraphicsUnmapResources(1, &cuda_overlay_scene_color_resource, 0);
			
		// bind left screen tex (overlay texture)
		glBindTexture(GL_TEXTURE_2D, overlay_scene_color_tex.Get_ID());// for test
		
		// draw on default frame 
		left_quad.Draw();
		
		// bind right screen tex (framebuffer texture)
		glBindTexture(GL_TEXTURE_2D, world_scene_color_texture);
		
		right_quad.Draw();
		
		quad_shader.unuse();
		
		auto currentTime = glfwGetTime();  
		std::cout<<"time cost is : "<<1000*(currentTime-start_time)<<" [ms]"<<std::endl;
		
		// -------------------------------------------------------------------------------
		glfwSwapBuffers(window);  
		glfwPollEvents();   
	}
	//for (int i = 0; i != 27; i++) cudaStreamDestroy(streams[i]);
	cudaStreamDestroy(stream_1);
	cudaStreamDestroy(stream_2);
	delete[] result_vector;
	delete[] device_memory_instric_matrix_K;
	delete[] device_memory_K_matrix_inverse;
	//delete[] streams;
	
	/*cv::imwrite("save_img.jpg", img_mask_buffer);
	std::ofstream myfile;
	myfile.open ("dt_result.txt");
	myfile << "cpu image depth" << std::endl;
	myfile << img_depth_buffer<< std::endl;
	myfile << "gpu image depth" << std::endl;
	myfile << test_gpu_depth_image<< std::endl;
	myfile.close();*/
}
  
void pwp3d::Destory_all(){
	cuda_data.Free();
	cudaGraphicsUnregisterResource(cuda_object_color_resource);
	cudaGraphicsUnregisterResource(cuda_overlay_scene_color_resource);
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
		model = glm::rotate(model, 0.1f, glm::vec3(0.0f, 0.0f, 1.0f));
	}
	
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS){
		model = glm::rotate(model, 0.1f, glm::vec3(0.0f, 0.0f, -1.0f));
	}
	
	/**/
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){
		model = glm::translate(model, glm::vec3(.0f, .01f, .0f));
	}
	
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS){
		model = glm::translate(model, glm::vec3(.0f, -.01f, .0f));
	}
	
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
		model = glm::translate(model, glm::vec3(-.01f, .0f, .0f));
	}
	
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
		model = glm::translate(model, glm::vec3(.01f, .0f, .0f));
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

