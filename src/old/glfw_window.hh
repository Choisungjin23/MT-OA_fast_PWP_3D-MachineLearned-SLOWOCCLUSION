#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <string>

#include <glm/glm.hpp>

#include "companionWindow.hh"
#include "triangle.hh"
//#include "pointcloud.hh"
//#include "stereoCamera.hh"
/// a class simplify the dirty function of glfw3 and glad.
/// easy to create application
			
class glfw3_window{
	public:
		// constructor and deconstructor
		glfw3_window();
		~glfw3_window();
		void Init_conponents();
		void CreateWindow(unsigned int width_, unsigned int height_, std::string window_name__);
		void RunMainLoop();
		GLFWwindow* GetCurrentWindow();
		
		static void setInstance(glfw3_window * framework);
	private:
		// for calling 'c' style functions
		static glfw3_window *instance;
		
		int width;
		int height;
		GLFWwindow* window;
		void somecallbackfunction();
		
		static void framebuffer_size_callback(GLFWwindow* window, int width, int height);
		void framebuffer_size_callback_impl(GLFWwindow* window, int width, int height);
		static void processInput(GLFWwindow *window);
		void processInput_impl(GLFWwindow *window);
		
	/// conponent pattern for decouple
	public:
	conpanionWindow_component conpanion_window_object;
	triangle demo_triangle_object;
	//stereo_camera stereo_camera_object;
};
