// ros
#include <ros/ros.h>

// boost thread
#include <boost/thread.hpp>
#include <boost/circular_buffer.hpp>

// opencv
#include <opencv2/opencv.hpp>

// opencv ros msg
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/image_encodings.h>

// glfw3 warpper
#include <opengl/glfw_window.h>

// opengl engine
#include <opengl/framebuffer.h>
#include <opengl/texture2D.h>
#include <opengl/mesh.h>
#include <opengl/shader.h>
#include <opengl/camera.h>

// glm math
#include <glm/glm.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/string_cast.hpp>

// timer
#include <timer/timer.h>

// openHMD
#include <openhmd.h>

class hmd_window:public glfw3_window{
	enum Zed_image_property{ WIDTH = 1280, HEIGHT = 720};
public:
	hmd_window(){}
	hmd_window(ros::NodeHandle& nh_);
	~hmd_window(){}
	
	void Initilize() override;
	void RunMainLoop() override;
	void Destory_all() override;
	
	void framebuffer_size_callback_impl(GLFWwindow* window, int width, int height) override;
	void processInput_impl(GLFWwindow* window) override;
	
private:
	// thread for retrive topic
	//boost::thread* ros_topic_thread = nullptr;
	
	// hmd context
	ohmd_context* ctx;
	
    // ros node
    ros::NodeHandle n;
    ros::Subscriber zed_mini_left_eye_image_sub;
    ros::Subscriber zed_mini_right_eye_image_sub;
    
    // ros topic callback function
    void left_eye_image_callback(const sensor_msgs::ImageConstPtr& msg);
    void right_eye_image_callback(const sensor_msgs::ImageConstPtr& msg);
    
    // circular buffer for sensor image
    boost::circular_buffer<cv::Mat> left_eye_image_circular_buffer;
    boost::circular_buffer<cv::Mat> right_eye_image_circular_buffer;
    
    // graphics component
    Texture2D left_eye_tex;
    Texture2D right_eye_tex;
    
    mesh left_quad;
    mesh right_quad;
    
    Shader quad_shader;
    
    Camera camera;
    // scale for image transfer
    float scale;
    float horizon_offset;
};

hmd_window::hmd_window(ros::NodeHandle& nh_):n(nh_),ctx(nullptr),left_eye_image_circular_buffer(8),right_eye_image_circular_buffer(8){
	zed_mini_left_eye_image_sub = n.subscribe("/zed/left/image_rect_color", 1, &hmd_window::left_eye_image_callback, this);
	zed_mini_right_eye_image_sub = n.subscribe("/zed/right/image_rect_color", 1, &hmd_window::right_eye_image_callback, this);
	
	// default image scale
	scale = 1.0f;
	horizon_offset = 0.0f;
}
	
	
// IMPL of ros call back function
void hmd_window::left_eye_image_callback(const sensor_msgs::ImageConstPtr& msg){
	//cv_bridge::CvImagePtr cv_ptr;
	auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
	
	// convert to opengl texture format
	static cv::Mat left_eye_img;
	cv::cvtColor( cv_ptr -> image , left_eye_img, CV_BGR2RGB );
	
	// push into circular buffer
	left_eye_image_circular_buffer.push_back(left_eye_img);
}

void hmd_window::right_eye_image_callback(const sensor_msgs::ImageConstPtr& msg){
	//cv_bridge::CvImagePtr cv_ptr;
	auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
	
	// convert to opengl texture format
	static cv::Mat right_eye_img;
	cv::cvtColor( cv_ptr -> image , right_eye_img, CV_BGR2RGB );
	
	//std::cout<<"zed compressed image size : WIDTH -> "<<right_eye_img.cols<<" , HEIGHT -> "<<right_eye_img.rows<<" . "<<std::endl;
	
	// push into circular buffer
	right_eye_image_circular_buffer.push_back(right_eye_img);
}

void hmd_window::Initilize(){
	// Init left and right eye quad mesh
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)Zed_image_property::HEIGHT)/((float)Zed_image_property::WIDTH);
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
	
	// Init Shader program
	quad_shader.Generate("/home/ubuntu-mate/catkin_research/src/hmd_perception/src/quad_shader.vert", "/home/ubuntu-mate/catkin_research/src/hmd_perception/src/quad_shader.frag");

	// Init texture object
	left_eye_tex.Generate(Zed_image_property::WIDTH, Zed_image_property::HEIGHT);
	right_eye_tex.Generate(Zed_image_property::WIDTH, Zed_image_property::HEIGHT);
	
	// Init camera
	camera.Generate(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f));
	
	// Open hmd device
	ohmd_context* ctx = ohmd_ctx_create();

	/* Probe for devices */
	int num_devices = ohmd_ctx_probe(ctx);
	if(num_devices < 0){
		//printf("failed to probe devices: %s\n", ohmd_ctx_get_error(ctx));
		std::cout<<"failed to probe devices : "<<ohmd_ctx_get_error(ctx)<<" ."<<std::endl;
		return;
	}
	/* Open the hmd divice */
	ohmd_list_open_device(ctx, 0);
	
	/* 
	 * API for update orientation sensor value of hmd
	 */
	//float quar_[] = {0.0, 0.0, 0.0, 1.0};
	//ohmd_ctx_update(ctx);
	//ohmd_device_getf(hmd, OHMD_ROTATION_QUAT, quar_);
}

void hmd_window::RunMainLoop(){
	// Open shader for specify view and projection matrix
	quad_shader.use();
	
	quad_shader.setMat4("view", camera.GetViewMatrix());
	// for now, ortho projection maybe better for oculus
	//quad_shader.setMat4("projection", glm::ortho(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 10.0f)); 
	//quad_shader.setMat4("projection", glm::perspective(glm::radians(45.0f), (float)width / (float)height, 0.1f, 300.0f)); // for now, unit is cm
	quad_shader.setMat4("projection", glm::mat4(1.0f)); // this is ok because the coordinates of quad are already in NDC space.
	quad_shader.unuse();
	
	while(!glfwWindowShouldClose(window)){
		// input
        // -----
        processInput(window);
        
		// render
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// update left eye texture
		// TODO : for now , each copy coat about 1~4 [ms]
		// may be use cuda memory?
		if (!left_eye_image_circular_buffer.empty()){
			left_eye_tex.Update(left_eye_image_circular_buffer[0].cols, left_eye_image_circular_buffer[0].rows, left_eye_image_circular_buffer[0].ptr<unsigned char>(0));
		}
		
		if (!right_eye_image_circular_buffer.empty()){
			right_eye_tex.Update(right_eye_image_circular_buffer[0].cols, right_eye_image_circular_buffer[0].rows, right_eye_image_circular_buffer[0].ptr<unsigned char>(0));
		}
		
		/* use quad shader */
		// calculate aproperate x-axis(horizen) offset to scale camera image
		quad_shader.use(); 
		//static float scale = 1.0f;
		auto model_gain_mat4 = glm::scale(glm::mat4(1.0f), glm::vec3(scale, scale, scale));
		float offset = -0.5f - (-1.0f * scale * 0.5f);
		
		// approperate ortho view matrix to the eage of camera view(quad's coordinates)
		//quad_shader.setMat4("projection", glm::ortho(-1.0f * (1.0f * scale + 2.0f * -offset), 1.0f * (1.0f * scale + 2.0f * -offset), -1.0f, 1.0f, 0.0f, 10.0f)); 
		
		// make sure the image is at center of view!
		auto left_model_tran_mat4 = glm::translate(model_gain_mat4, glm::vec3(offset + horizon_offset, 0.0f, 0.0f));
		quad_shader.setMat4("model", left_model_tran_mat4);

		// bind the texture for use
		left_eye_tex.Bind();
		left_quad.Draw();
		
		auto right_model_tran_mat4 = glm::translate(model_gain_mat4, glm::vec3(-offset - horizon_offset, 0.0f, 0.0f));
		quad_shader.setMat4("model", right_model_tran_mat4);
		right_eye_tex.Bind();
		right_quad.Draw();

		// -------------------------------------------------------------------------------
		glfwSwapBuffers(window);
		glfwPollEvents();
	}
}

void hmd_window::Destory_all(){
	//left_eye.Destory();
	// shutdown hmd device
	//ohmd_ctx_destroy(ctx);
}

void hmd_window::framebuffer_size_callback_impl(GLFWwindow* window, int width, int height){
	this -> width = width;
	this -> height = height;
	
	glViewport(0, 0, width, height);
	
	/* calculate aproperate quad coordinates */
	auto tan_image = ((float)Zed_image_property::HEIGHT)/((float)Zed_image_property::WIDTH);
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

void hmd_window::processInput_impl(GLFWwindow* window){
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
	
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){
		scale += 0.0025;
	}
	
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS){
		scale -= 0.0025;
	}
	
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
		horizon_offset += 0.0015;
	}
	
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
		horizon_offset -= 0.0015;
	}
	
	if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS){
		horizon_offset = 0.0f;
		scale = 1.0f;
	}
        //glfwSetWindowShouldClose(window, true);
	//std::cout<<"test input call back success"<<std::endl;
}

/* a simple receive function run on thread */
void image_receive_thread_func(){
	ros::Rate r(33); // 33 hz
    while (ros::ok()) {
		ros::spinOnce();
		r.sleep();
	}
}

int main(int argc, char** argv){
	
	ros::init(argc, argv, "hmd_oculus_host_node");
	ros::NodeHandle nh;
	
	boost::thread topic_thread(&image_receive_thread_func);
	
	glfw3_window *My_app = new hmd_window(nh);
	
	My_app -> SetInstance(My_app);
	//My_app -> CreateWindow(2160, 1200, "My_application."); // <- this is the default resolution of oculus hmd
	//My_app -> CreateWindow(2560, 720, "My_application."); // <- this is the two image resolution from ZED mini
	My_app -> CreateWindow(1920/2, 900, "My_application.");
	My_app -> Initilize();
	My_app -> RunMainLoop();
	
	topic_thread.join();
	My_app -> Destory_all();
	
	delete My_app;	
	return 0;
}
