#ifndef GLFW_BASE_CLASS___
#define GLFW_BASE_CLASS___

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#include <iostream>
#include <string>
#include <array>

/// a class simplify the dirty function of glfw3 and glad.
/// easy to create application

class glfw3_window{
	public:
		// constructor and deconstructor
		glfw3_window();
		virtual ~glfw3_window();
		virtual void CreateWindow(unsigned int width_, unsigned int height_, std::string window_name__);
		virtual void Initilize() = 0;
		virtual void RunMainLoop() = 0;
		virtual void Destory_all() = 0;
		GLFWwindow* GetCurrentWindow(){return window;}
		
		static void SetInstance(glfw3_window * framework);
	protected:
		// for calling 'c' style functions
		static glfw3_window *instance;
		GLFWwindow* window;
		std::array< int, 2 > pre_window_pos{0, 0};
		std::array< int, 2 > pre_window_size{0, 0};

		int width;
		int height;
		
		
		static void framebuffer_size_callback(GLFWwindow* window, int width, int height);
		virtual void framebuffer_size_callback_impl(GLFWwindow* window, int width, int height);
		static void processInput(GLFWwindow *window);
		virtual void processInput_impl(GLFWwindow *window);
		static void mouse_move_callback(GLFWwindow* window, double xpos, double ypos);
		virtual void mouse_move_callback_impl(GLFWwindow* window, double xpos, double ypos){};
		static void scroll_callback(GLFWwindow* window, double xoffset, double yoffset);
		virtual void scroll_callback_impl(GLFWwindow* window, double xoffset, double yoffset){};
		static void mouse_botton_callback(GLFWwindow* window, int which_button, int if_press, int not_used);
		virtual void mouse_botton_callback_impl(GLFWwindow* window, int which_button, int if_press, int not_used){};
};

glfw3_window *glfw3_window::instance = 0;
void glfw3_window::SetInstance(glfw3_window * framework){
	instance = framework;
}

glfw3_window::glfw3_window():window(NULL){
	//pre_window_pos[] = {0, 0};
	//pre_window_size[] = {0, 0};
}

glfw3_window::~glfw3_window(){
	glfwTerminate();
}


void glfw3_window::CreateWindow(unsigned int width_, unsigned int height_, std::string window_name__){
	this -> width = width_;
	this -> height = height_;
	
	// glfw: initialize and configure
    // ------------------------------
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
	glfwWindowHint(GLFW_RESIZABLE, true);
	
    // glfw window creation
    // --------------------
    window = glfwCreateWindow(width, height, window_name__.c_str(), nullptr, nullptr);
    if (window == nullptr)
    {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return;
    }
    glfwMakeContextCurrent(window);
    //glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    
    // register callbacks
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    
    glfwGetFramebufferSize(window, &width, &height);
    
    glfwSetCursorPosCallback(window, mouse_move_callback);
    
    glfwSetScrollCallback(window, scroll_callback);
    
    glfwSetMouseButtonCallback(window, mouse_botton_callback);

    // glad: load all OpenGL function pointers
    // ---------------------------------------
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return;
    }
}

void glfw3_window::framebuffer_size_callback(GLFWwindow* window, int width, int height){
	instance->framebuffer_size_callback_impl(window, width, height);
}

void glfw3_window::framebuffer_size_callback_impl(GLFWwindow* window, int width, int height){
	glViewport(0, 0, width, height);
	//std::cout<<"test framebuffer call back success"<<std::endl;
}

void glfw3_window::processInput(GLFWwindow* window){
	instance->processInput_impl(window);
}

void glfw3_window::processInput_impl(GLFWwindow* window){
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
        //glfwSetWindowShouldClose(window, true);
	//std::cout<<"test input call back success"<<std::endl;
}

void glfw3_window::mouse_move_callback(GLFWwindow* window, double xpos, double ypos){
	instance -> mouse_move_callback_impl(window, xpos, ypos);
}

void glfw3_window::scroll_callback(GLFWwindow* window, double xpos, double ypos){
	instance -> scroll_callback_impl(window, xpos, ypos);
}

void glfw3_window::mouse_botton_callback(GLFWwindow* window, int which_button, int if_press, int not_used){
	instance -> mouse_botton_callback_impl(window, which_button, if_press, not_used);
}
#endif
