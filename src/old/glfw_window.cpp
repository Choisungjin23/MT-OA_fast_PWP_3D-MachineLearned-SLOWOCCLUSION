#include "glfw_window.hh"
#include <iostream>
#include <vector>


glfw3_window *glfw3_window::instance = 0;

void glfw3_window::setInstance(glfw3_window * framework){
	instance = framework;
}

glfw3_window::glfw3_window():window(NULL), conpanion_window_object(), demo_triangle_object(){
	
}

glfw3_window::~glfw3_window(){
	glfwTerminate();
}

void glfw3_window::Init_conponents(){
	conpanion_window_object.Init();
	conpanion_window_object.Set_render_window(width,height);
	
	demo_triangle_object.Init();
	
	//stereo_camera_object.Init();
}

void glfw3_window::CreateWindow(unsigned int width_, unsigned int height_, std::string window_name__){
	width = width_;
	height = height_;
	// glfw: initialize and configure
    // ------------------------------
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // glfw window creation
    // --------------------
    window = glfwCreateWindow(width_, height_, window_name__.c_str(), NULL, NULL);
    if (window == NULL)
    {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return;
    }
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);

    // glad: load all OpenGL function pointers
    // ---------------------------------------
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return;
    }
}

void glfw3_window::RunMainLoop(){
	// render loop
	// draw as wireframe
    //glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    //stereo_camera_object.run();
    //stereo_camera_object.cuda_mapResources_on();
    // -----------
    while (!glfwWindowShouldClose(window))
    {
        // input
        // -----
        processInput(window);
        
        // render
        // ------
        glClearColor(0.2f, 0.3f, 0.9f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        
        //stereo_camera_object.update();
        
        // draw on framebuffer
        conpanion_window_object.Bind_frameBuffer(conpanionWindow_type::Left);
        //stereo_camera_object.update();
        //stereo_camera_object.draw_image(stereo_camera::stereo_camera_eye::Left);
        demo_triangle_object.Draw();
        
        conpanion_window_object.Generate_mutisampler(width, height, conpanionWindow_type::Left);
        
        conpanion_window_object.Bind_frameBuffer(conpanionWindow_type::Right);
        demo_triangle_object.Draw();
        conpanion_window_object.Generate_mutisampler(width, height, conpanionWindow_type::Right);

        // draw window on default framebuffer
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        conpanion_window_object.RenderCompanionWindow(width,height);
 
        // glfw: swap buffers and poll IO events (keys pressed/released, mouse moved etc.)
        // -------------------------------------------------------------------------------
        glfwSwapBuffers(window);
        glfwPollEvents();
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
	//std::cout<<"test input call back success"<<std::endl;
}
