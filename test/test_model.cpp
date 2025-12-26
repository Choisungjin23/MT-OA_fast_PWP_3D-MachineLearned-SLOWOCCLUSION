// ros
#include <ros/ros.h>

// glfw3 warpper
#include <opengl/glfw_window.h>

// opengl engine
#include <opengl/old/mesh.h>
#include <opengl/old/model.h>

#include <opengl/framebuffer.h>
//#include <opengl/mesh.h>

#include <opengl/shader.h>
#include <opengl/camera.h>
#include <opengl/axis.h>
#include <opengl/mesh.h>

// opencv
#include <opencv2/opencv.hpp>



// glm math
#include <glm/glm.hpp>

bool render_second_scene = 0;
bool render_second_scene_in_right = 0;

bool g_pressed = false;

class pwp3d:public glfw3_window{
	enum image_property{ WIDTH = 1024, HEIGHT = 512};
public:
	pwp3d(){}
	pwp3d(ros::NodeHandle& nh_);
	~pwp3d(){}
	
	void Initilize() override;
	void RunMainLoop() override;
	void Destory_all() override;
	
	void framebuffer_size_callback_impl(GLFWwindow* window, int width, int height) override;
	void processInput_impl(GLFWwindow* window) override;
	
private:

    // ros node
    ros::NodeHandle n;
    
    // graphics component
    //mesh default_buffer_quad;
    
    // drawing Shader
    Shader draw_model_shader;
    Shader axis_shader;
    Shader quad_shader;
    
    // quad mesh
	mesh left_quad;
    //mesh right_quad;
    mesh right_quad;
    
    
    CTargetCamera camera;
    
    /////////////////////////////////////
    
    
    GLuint left_fbo;
    GLuint left_color_texture;
    GLuint left_depth_texture;
    
    GLuint mid_fbo;
    GLuint mid_color_texture;
    GLuint mid_depth_texture;
    
    GLuint right_fbo;
    GLuint right_color_texture;
    GLuint right_depth_texture;
    
    // for drawing epipolar line
    GLuint camera_view_now_fbo;
    GLuint camera_view_now_color_texture;
    GLuint camera_view_now_depth_texture;
    
    GLuint camera_view_pre_fbo;
    GLuint camera_view_pre_color_texture;
    GLuint camera_view_pre_depth_texture;
    
    
    // function for framebuffer
    void FrameBuffer_Start_up(GLuint& fbo, GLuint& color_tex, GLuint& depth_tex, int width, int height);
};

pwp3d::pwp3d(ros::NodeHandle& nh_):n(nh_){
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
	//camera.Generate(glm::vec3(0.0f, 0.0f, -0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f));
	camera.SetPosition(glm::vec3(0 ,0 ,15.2));
	camera.SetTarget(glm::vec3(0,0,0));
	
	// init framebuffer
	FrameBuffer_Start_up(left_fbo, left_color_texture, left_depth_texture, 512, 512);
	FrameBuffer_Start_up(mid_fbo, mid_color_texture, mid_depth_texture, 512, 512);
	FrameBuffer_Start_up(right_fbo, right_color_texture, right_depth_texture, 512, 512);
	FrameBuffer_Start_up(camera_view_now_fbo, camera_view_now_color_texture, camera_view_now_depth_texture, 512, 512);
	FrameBuffer_Start_up(camera_view_pre_fbo, camera_view_pre_color_texture, camera_view_pre_depth_texture, 512, 512);

	// 
	/* calculate aproperate quad coordinates */
	/**/
	auto tan_image = ((float)HEIGHT)/((float)WIDTH / 2);
	auto tan_window = ((float)HEIGHT)/(((float)WIDTH)/2.0f);
	
	auto h_scale = 1.0f;
	auto w_scale = 1.0f;
	
	if(tan_image >= tan_window){
		auto useful_image_width = (float)HEIGHT / tan_image;
		w_scale = useful_image_width / (((float)WIDTH)/2.0f);
	}else{
		auto useful_image_height = (float)WIDTH / 2.0 * tan_image;
		h_scale = useful_image_height / ((float)HEIGHT);
	}
	
	//auto h_scale = 1.0f;
	//auto w_scale = 1.0f;
	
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
	// Open shader for specify view and projection matrix
	draw_model_shader.use();
	glm::mat4 camera_at_world_coordinates(1.0f);
	camera_at_world_coordinates[1][1] = -1.0f;
	camera_at_world_coordinates[2][2] = -1.0f;
	
	auto camera_at_camera_coordinates = glm::translate(camera_at_world_coordinates, glm::vec3(0.0f, 0.0f, 5.5));
	//draw_model_shader.setMat4("view", camera_at_world_coordinates);
	
	// camera instric matrix
	float c_focus = 1284.71267f;
	float zn = 0.1f;
	float zf = 100.0f;
	
	// set camera projection matrix
	glm::mat4 camera_project_matrix(1.0f);
	
	camera_project_matrix[0][0] = c_focus * 2.0 / 512.0;
	camera_project_matrix[0][1] = 0.0f;
	camera_project_matrix[0][2] = 0.0f;
	camera_project_matrix[0][3] = 0.0f;
	
	camera_project_matrix[1][0] = 0.0f;
	camera_project_matrix[1][1] = -c_focus * 2.0 / 512.0;
	camera_project_matrix[1][2] = 0.0f;
	camera_project_matrix[1][3] = 0.0f;
	
	camera_project_matrix[2][0] = 0.0f;
	camera_project_matrix[2][1] = 0.0f;
	camera_project_matrix[2][2] = ( zn + zf )/( zn - zf );
	camera_project_matrix[2][3] = -1.0f;
	
	camera_project_matrix[3][0] = 0.0f;
	camera_project_matrix[3][1] = -0.0f;
	camera_project_matrix[3][2] = 2 * zn * zf/( zn - zf );
	camera_project_matrix[3][3] = 0.0f;
	
	glm::mat3 k(1.0f);
	k[0][0] = c_focus;
	k[0][1] = 0.0f;
	k[0][2] = 0.0f;
	
	k[1][0] = 0.0f;
	k[1][1] = c_focus;
	k[1][2] = 0.0f;
	
	k[2][0] = 256.0f;
	k[2][1] = 256.0f;
	k[2][2] = 1.0f;
		
	//auto camera_project_matrix = glm::perspective(glm::radians(45.0f), (float)512 / (float)512, zn, zf);
	draw_model_shader.setMat4("projection", camera_project_matrix); // for now, unit is cm
	//draw_model_shader.setMat4("projection", glm::mat4(1.0f)); // this is ok because the coordinates of quad are already in NDC space.
	draw_model_shader.unuse();
    
    //Model ourModel("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/drill/drill.obj");
    Model ourModel("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/resources/objects/Armadillo/Armadillo.obj");
    
    // Axis
    axis world_axis;
    axis camera_axis;
    
    world_axis.Init();
    camera_axis.Init();
    
    axis_shader.use();
	axis_shader.setMat4("projection", camera_project_matrix);
	axis_shader.setMat4("view", camera_at_camera_coordinates);
	axis_shader.setMat4("model", glm::mat4(1.0f));
	axis_shader.unuse();
	
	// quad shader on
	quad_shader.use();
	quad_shader.setMat4("projection", glm::mat4(1.0f));
	quad_shader.setMat4("view", glm::mat4(1.0f));
	static glm::mat4 left_model_tran_mat4 = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -1.0f));
	quad_shader.setMat4("model", left_model_tran_mat4);
    
    // draw as wireframe
    //glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    
    auto model_pre_save = glm::mat4(1.0f);
    
    // set depth-test rendering mode
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    auto time_static = glfwGetTime();
	while(!glfwWindowShouldClose(window)){
		auto time_pass = (glfwGetTime() - time_static);
		// input
        // -----
        processInput(window);
        
        ///-----------------------------------------------------------
        /// object moves scene(only object, camera view)
        // render left frame buffer
        glBindFramebuffer(GL_FRAMEBUFFER, left_fbo);
        
        glViewport(0, 0, width/2, height);
        
		// render
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// render the loaded model
		draw_model_shader.use();
        glm::mat4 model(1.0);
         
        // set unit to cm
        model = glm::scale(model, glm::vec3(0.01f, 0.01f, 0.01f));
        
        auto t0 = glm::translate(glm::mat4(1.0), glm::vec3(0.0f, 0.0f, 5.0f));
        auto t1 = glm::translate(glm::mat4(1.0), glm::vec3(0.0f, 0.0f, 0.0f));
        auto r0 = glm::rotate(glm::mat4(1.0), 3.1415926f, glm::vec3(0.0f, 0.0f, 1.0f));
        auto r1 = glm::rotate(glm::mat4(1.0f), float(std::fmod(time_pass, 2 * 3.1415926)), glm::vec3(1.0f, 1.0f, 0.0f));
        draw_model_shader.setMat4("model",r0 * t1 * t0 * model * r1);
        
        draw_model_shader.setMat4("view", camera_at_world_coordinates);
        ourModel.Draw();
        draw_model_shader.unuse();
        
        ///--------------------------------------------------------------
        /// object moves scene(object and camera)
        // render right frame buffer
        glBindFramebuffer(GL_FRAMEBUFFER, mid_fbo);
        
        glViewport(0, 0, width/2, height);
        
		// render
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// render the loaded model
		draw_model_shader.use();
		draw_model_shader.setMat4("view", camera_at_camera_coordinates);
        ourModel.Draw();
        draw_model_shader.unuse();
		
        // render original axis
		glLineWidth(14.5f);
        axis_shader.use();
        axis_shader.setMat4("model", glm::mat4(1.0f));
        axis_shader.setMat4("view", camera_at_camera_coordinates);
        world_axis.Draw();
        axis_shader.unuse();
        
        ///--------------------------------------------------------------
        /// camera moves scene(object and camera)
        // render frame buffer
		glBindFramebuffer(GL_FRAMEBUFFER, right_fbo);
        
        glViewport(0, 0, width/2, height);
        
        // render
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// render the loaded model
		draw_model_shader.use();
		draw_model_shader.setMat4("model", r0 * t1 * t0 * model);
		draw_model_shader.setMat4("view", camera_at_camera_coordinates);
        ourModel.Draw();
        draw_model_shader.unuse();
        
        // render camera axis
        glLineWidth(14.5f);
        auto tt = glm::translate(glm::mat4(1.0), glm::vec3(0.0f, 0.0f, 5.0f));
        auto ttt = glm::translate(glm::mat4(1.0), glm::vec3(0.0f, 0.0f, -1.5f));
        axis_shader.use();
        axis_shader.setMat4("model", tt * r1 * ttt);
        axis_shader.setMat4("view", camera_at_camera_coordinates);
        world_axis.Draw();
        axis_shader.unuse();
        
        // --------------------------------------------------------------
        ///--------------------------------------------------------------
        /// epipolar line scene(current camera view)
        // render current camera view
        glBindFramebuffer(GL_FRAMEBUFFER, camera_view_now_fbo);
        
        glViewport(0, 0, width/2, height);
        
		// render
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// render the loaded model
		draw_model_shader.use();

        auto now_model = r0 * t1 * t0 * model * r1;
        draw_model_shader.setMat4("model",now_model);
        
        draw_model_shader.setMat4("view", camera_at_world_coordinates);
        ourModel.Draw();
        draw_model_shader.unuse();
        
        // read pixels from openGL drawing buffer
        // TODO : use CUDA-openGL-Interpoty for speed boost
		
        cv::Mat rgb_frame_now;
        rgb_frame_now.create(512, 512, CV_8UC3);
        glReadPixels(0, 0, 512, 512,  GL_BGR,  GL_UNSIGNED_BYTE,  rgb_frame_now.data);
               
		//cv::waitKey(1);
		
		// --------------------------------------------------------------
		// render pre camera view
		glBindFramebuffer(GL_FRAMEBUFFER, camera_view_pre_fbo);
        
        glViewport(0, 0, width/2, height);
        
		// render
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		// render the loaded model
		draw_model_shader.use();

        auto model_pre = model_pre_save;
        draw_model_shader.setMat4("model",model_pre);
        
        draw_model_shader.setMat4("view", camera_at_world_coordinates);
        ourModel.Draw();
        draw_model_shader.unuse();
        
        // read pixels from openGL drawing buffer
        // TODO : use CUDA-openGL-Interpoty for speed boost
		
        cv::Mat rgb_frame_pre;
        rgb_frame_pre.create(512, 512, CV_8UC3);
        glReadPixels(0, 0, 512, 512,  GL_BGR,  GL_UNSIGNED_BYTE,  rgb_frame_pre.data);
        
		// calc epipolar line
		auto e_T = model_pre * glm::inverse(now_model);
		
		// the virtual 'rotation' matrix
		glm::mat3 e_R(1.0);
		glm::vec3 e_t(1.0);
		
		e_R[0][0] = e_T[0][0];
		e_R[0][1] = e_T[0][1];
		e_R[0][2] = e_T[0][2];
			
		e_R[1][0] = e_T[1][0];
		e_R[1][1] = e_T[1][1];
		e_R[1][2] = e_T[1][2];
			
		e_R[2][0] = e_T[2][0];
		e_R[2][1] = e_T[2][1];
		e_R[2][2] = e_T[2][2];
		
		e_t[0] = e_T[3][0];
		e_t[1] = e_T[3][1];
		e_t[2] = e_T[3][2];
		
		auto e_bar = k * e_t;
		glm::mat3 e_cross = glm::mat3(1.0f);
		e_cross[0][0] = 0.0f;
		e_cross[0][1] = e_bar[2];
		e_cross[0][2] = -e_bar[1];
		
		e_cross[1][0] = -e_bar[2];
		e_cross[1][1] = 0.0f;
		e_cross[1][2] = e_bar[0];
		
		e_cross[2][0] = e_bar[1];
		e_cross[2][1] = -e_bar[0];
		e_cross[2][2] = 0.0f;
		
		// calculate 'Fundanmental Matrix' F
		auto F = e_cross * k * e_R * glm::inverse(k);
					/*
					float* ptr_F = &F[0][0];
					std::cout<<"F[0]: "<<ptr_F[0]<<std::endl;
					std::cout<<"F[1]: "<<ptr_F[1]<<std::endl;
					std::cout<<"F[2]: "<<ptr_F[2]<<std::endl;
					
					std::cout<<"F[3]: "<<ptr_F[3]<<std::endl;
					std::cout<<"F[4]: "<<ptr_F[4]<<std::endl;
					std::cout<<"F[5]: "<<ptr_F[5]<<std::endl;
					
					std::cout<<"F[6]: "<<ptr_F[6]<<std::endl;
					std::cout<<"F[7]: "<<ptr_F[7]<<std::endl;
					std::cout<<"F[8]: "<<ptr_F[8]<<std::endl;
					*/
					float* ptr_ = &now_model[0][0];
					std::cout<<"object2_model_mat4[0][0] : "<< ptr_[0] <<std::endl;
					std::cout<<"object2_model_mat4[0][1] : "<< ptr_[1] <<std::endl;
					std::cout<<"object2_model_mat4[0][2] : "<< ptr_[2] <<std::endl;
		
					std::cout<<"object2_model_mat4[1][0] : "<< ptr_[4] <<std::endl;
		std::cout<<"object2_model_mat4[1][1] : "<< ptr_[5] <<std::endl;
		std::cout<<"object2_model_mat4[1][2] : "<< ptr_[6] <<std::endl;
		
		std::cout<<"object2_model_mat4[2][0] : "<< ptr_[8] <<std::endl;
		std::cout<<"object2_model_mat4[2][1] : "<< ptr_[9] <<std::endl;
		std::cout<<"object2_model_mat4[2][2] : "<< ptr_[10] <<std::endl;
		
		std::cout<<"object2_model_mat4[3][0] : "<< ptr_[12] <<std::endl;
		std::cout<<"object2_model_mat4[3][1] : "<< ptr_[13] <<std::endl;
		std::cout<<"object2_model_mat4[3][2] : "<< ptr_[14] <<std::endl;
		
		// define some points
		auto point0 = glm::vec3(256, 200, 1.0f);
		auto point1 = glm::vec3(235, 182, 1.0f);
		auto point2 = glm::vec3(250, 222, 1.0f);
		
		// calc relative 'epipolar line'
		auto epipolar_line0 = F * point0;
		auto epipolar_line1 = F * point1;
		auto epipolar_line2 = F * point2;
		
		// draw points on [t-1] img
		auto cv_point0 = cv::Point(point0[0], point0[1]);
		auto cv_point1 = cv::Point(point1[0], point1[1]);
		auto cv_point2 = cv::Point(point2[0], point2[1]);
		
		cv::circle(rgb_frame_pre, cv_point0, 2, cv::Scalar(0,0,200), 3, 4);
		cv::circle(rgb_frame_pre, cv_point1, 2, cv::Scalar(0,200,0), 3, 4);
		cv::circle(rgb_frame_pre, cv_point2, 2, cv::Scalar(0,200,200), 3, 4);
		
		// draw lines on [t] img
		// epipolar line0
		auto l0_start_point_x = 0.0f;
		auto l0_start_point_y = 0.0f;
		l0_start_point_y = ( -epipolar_line0[2] - l0_start_point_x * epipolar_line0[0] ) / epipolar_line0[1];
		
		auto l0_finish_point_x = 512.0f;
		auto l0_finish_point_y = 0.0f;
		l0_finish_point_y = ( -epipolar_line0[2] - l0_finish_point_x * epipolar_line0[0] ) / epipolar_line0[1];
		
		auto l0_s_p = cv::Point(l0_start_point_x, l0_start_point_y);
		auto l0_f_p = cv::Point(l0_finish_point_x, l0_finish_point_y);
		
		// epipolar line1
		auto l1_start_point_x = 0.0f;
		auto l1_start_point_y = 0.0f;
		l1_start_point_y = ( -epipolar_line1[2] - l1_start_point_x * epipolar_line1[0] ) / epipolar_line1[1];
		
		auto l1_finish_point_x = 512.0f;
		auto l1_finish_point_y = 0.0f;
		l1_finish_point_y = ( -epipolar_line1[2] - l1_finish_point_x * epipolar_line1[0] ) / epipolar_line1[1];
		
		auto l1_s_p = cv::Point(l1_start_point_x, l1_start_point_y);
		auto l1_f_p = cv::Point(l1_finish_point_x, l1_finish_point_y);
		
		// epipolar line2
		auto l2_start_point_x = 0.0f;
		auto l2_start_point_y = 0.0f;
		l2_start_point_y = ( -epipolar_line2[2] - l2_start_point_x * epipolar_line2[0] ) / epipolar_line2[1];
		
		auto l2_finish_point_x = 512.0f;
		auto l2_finish_point_y = 0.0f;
		l2_finish_point_y = ( -epipolar_line2[2] - l2_finish_point_x * epipolar_line2[0] ) / epipolar_line2[1];
		
		auto l2_s_p = cv::Point(l2_start_point_x, l2_start_point_y);
		auto l2_f_p = cv::Point(l2_finish_point_x, l2_finish_point_y);
		
		// draw lines
		cv::line(rgb_frame_now, l0_s_p, l0_f_p, cv::Scalar(0,0,200), 3, 4);
		cv::line(rgb_frame_now, l1_s_p, l1_f_p, cv::Scalar(0,200,0), 3, 4);
		cv::line(rgb_frame_now, l2_s_p, l2_f_p, cv::Scalar(0,200,200), 3, 4);
		
		// draw text
		cv::putText(rgb_frame_pre, "[t-1]", cv::Point(50,50), cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0,200,0), 2, CV_AA);
		cv::putText(rgb_frame_now, "[t]", cv::Point(50,50), cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0,200,0), 2, CV_AA);
		
		if(g_pressed){
        cv::imshow("rgb_frame_pre buffer", rgb_frame_pre);
        cv::imshow("rgb_frame_now buffer", rgb_frame_now);
		cv::waitKey(1);
		}else{
			cvDestroyWindow("rgb_frame_pre buffer");
			cvDestroyWindow("rgb_frame_now buffer");
		}
		//--------------------------------------------------------------
		// switch to the default buffer
		
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		glViewport(0, 0, width, height);
		
		
		// ------
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		
		quad_shader.use();
		
		// bind left screen tex
		if (!render_second_scene){
			glBindTexture(GL_TEXTURE_2D, left_color_texture);
		}else{
			glBindTexture(GL_TEXTURE_2D, right_color_texture);
		}
		
		// draw left
		left_quad.Draw();
		
		//
		if (!render_second_scene_in_right){
			glBindTexture(GL_TEXTURE_2D, mid_color_texture);
		}else{
			glBindTexture(GL_TEXTURE_2D, left_color_texture);
		}
		

		right_quad.Draw();
		
		quad_shader.unuse();
		
		// draw on default frame
		//ourModel.Draw(draw_model_shader);

		// save pre results
		//static auto counter_ = 0;
		//counter_++;
		//if (!std::fmod(counter_, 1000)){
		  //if (counter_ == 100){
			model_pre_save = now_model;
		//}
		// -------------------------------------------------------------------------------
		glfwSwapBuffers(window);
		glfwPollEvents();
	}
}

void pwp3d::Destory_all(){
}

void pwp3d::framebuffer_size_callback_impl(GLFWwindow* window, int width, int height){
	this -> width = width;
	this -> height = height;
	
	glViewport(0, 0, width, height);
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
	
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){
		render_second_scene = 0;
	}
	
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS){
		render_second_scene = 1;
	}
	
	
	if (glfwGetKey(window, GLFW_KEY_Z) == GLFW_PRESS){
		render_second_scene_in_right = 0;
	}
	
	if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS){
		render_second_scene_in_right = 1;
	}
	
	
	if (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS){
		g_pressed = true;
	}
	
	if (glfwGetKey(window, GLFW_KEY_L) == GLFW_PRESS){
		g_pressed = false;
	}
	/*
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
		horizon_offset += 0.0015;
	}
	
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
		horizon_offset -= 0.0015;
	}
	
	if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS){
		horizon_offset = 0.0f;
		scale = 1.0f;
	}*/
        //glfwSetWindowShouldClose(window, true);
	//std::cout<<"test input call back success"<<std::endl;
}

/* a simple receive function run on thread */

int main(int argc, char** argv){
	
	ros::init(argc, argv, "test_model_node");
	ros::NodeHandle nh;
	
	glfw3_window *My_app = new pwp3d(nh);
	
	My_app -> SetInstance(My_app);
	My_app -> CreateWindow(1024, 512, "Demo_research");
	My_app -> Initilize();
	My_app -> RunMainLoop();
	
	My_app -> Destory_all();
	
	delete My_app;	
	return 0;
}
