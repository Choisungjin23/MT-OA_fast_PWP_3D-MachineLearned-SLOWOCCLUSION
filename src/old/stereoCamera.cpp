#include "stereoCamera.hh"

stereo_camera::stereo_camera(ThreadData *thread_data_):cimg_l(0), cimg_r(0){
	init_parameters.depth_mode = sl::DEPTH_MODE_NONE;
	init_parameters.camera_resolution = sl::RESOLUTION_HD720;
	
	thread_data = thread_data_;
}

stereo_camera::~stereo_camera(){
	
}

void stereo_camera::Init(){
	
	sl::ERROR_CODE err_ = thread_data->zed.open(init_parameters);
    if (err_ != sl::SUCCESS) {
        std::cout << "ERROR: " << sl::toString(err_) << std::endl;
        thread_data->zed.close();
        return;
	}
	
	ProgramID = CompileGLShader(
		// vertex shader
		"#version 330 core\n"
		"layout(location=0) in vec3 in_vertex;\n"
		"layout(location=1) in vec2 in_texCoord;\n"
		"uniform uint isLeft; \n"
		"out vec2 b_coordTexture; \n"
		"void main()\n"
		"{\n"
		"	if (isLeft == 1U)\n"
		"{\n"
		"	b_coordTexture = in_texCoord;\n"
		"	gl_Position = vec4(in_vertex.x, in_vertex.y, in_vertex.z,1);\n"
		"}\n"
		"else \n"
		"{\n"
		"	b_coordTexture = vec2(1.0 - in_texCoord.x, in_texCoord.y);\n"
		"	gl_Position = vec4(-in_vertex.x, in_vertex.y, in_vertex.z,1);\n"
		"}\n"
		"}\n",
    
		// fragment shader
		"#version 330 core\n"
		"uniform sampler2D u_textureZED; \n"
		"in vec2 b_coordTexture;\n"
		"	out vec4 out_color; \n"
		"	void main()\n"
		"	{\n"
		"		out_color = vec4(texture(u_textureZED, b_coordTexture).bgr,1); \n"
		"	}\n"
	);
	
	/// setup texture data
	dark_bckgrd = sl::uchar4(44, 44, 44, 255);
	glGenTextures(2, zedTextureID);
    for (int eye = 0; eye < 2; eye++) {
        // Generate OpenGL texture
        glBindTexture(GL_TEXTURE_2D, zedTextureID[eye]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, thread_data->zed.getResolution().width, thread_data->zed.getResolution().height, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        // Set size and default value to texture
        thread_data->zed_image[eye].alloc(thread_data->zed.getResolution().width, thread_data->zed.getResolution().height, sl::MAT_TYPE_8U_C4, sl::MEM_GPU);
        thread_data->zed_image[eye].setTo(dark_bckgrd, sl::MEM_GPU);
	}
	
	/// Register texture
    cudaError_t  err = cudaGraphicsGLRegisterImage(&cimg_l, zedTextureID[0], GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
    cudaError_t  err2 = cudaGraphicsGLRegisterImage(&cimg_r, zedTextureID[1], GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
    if (err != cudaSuccess || err2 != cudaSuccess)
        std::cout << "ERROR: cannot create CUDA texture : " << err << std::endl;

	cuCtxSetCurrent(thread_data->zed.getCUDAContext());
	
	/// setup VAO, VBO, EBO
    vertices = std::vector<float>{
        -1.0f, -1.0f, 0.0f, 
         1.0f, -1.0f, 0.0f,  
         1.0f,  1.0f, 0.0f,
         -1.0f, 1.0f, 0.0f   
    };
    
    texture_coordinates = std::vector<float>{
		0, 1, 1, 1, 1, 0, 0, 0
	};
	
	index = std::vector<float>{
		0, 1, 3, 0, 2, 3
	};
	
	glGenVertexArrays(1, &VAO);
    glGenBuffers(3, VBO_ID);
    //glGenBuffers(1, &VBO2);
    //glGenBuffers(1, &EBO);
    
    glBindVertexArray(VAO);
    // vertices
    glBindBuffer(GL_ARRAY_BUFFER, VBO_ID[0]);
	glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), &vertices[0], GL_STATIC_DRAW);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
	glEnableVertexAttribArray(0);
	//texture coordinates
	glBindBuffer(GL_ARRAY_BUFFER, VBO_ID[1]);
	glBufferData(GL_ARRAY_BUFFER, texture_coordinates.size() * sizeof(float), &texture_coordinates[0], GL_STATIC_DRAW);
	glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, 0);
	glEnableVertexAttribArray(1);
	//indexes
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, VBO_ID[2]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, index.size() * sizeof(float), &index[0], GL_STATIC_DRAW);
    
    glBindVertexArray(0);
    
    //glBindBuffer(GL_ARRAY_BUFFER, VBO1);
	
	
	
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	
	
	
    
	
	
	// note that this is allowed, the call to glVertexAttribPointer registered VBO as the vertex attribute's bound vertex buffer object so afterwards we can safely unbind

    // You can unbind the VAO afterwards so other VAO calls won't accidentally modify this VAO, but this rarely happens. Modifying other
    // VAOs requires a call to glBindVertexArray anyways so we generally don't unbind VAOs (nor VBOs) when it's not directly necessary.
    
    
    // Set thread variables
    thread_data->run = true;
	thread_data->new_frame = true;
}

void stereo_camera::run(){
	
	
	// Launch camera
	//std::thread runner(&stereo_camera::__zed_runner__, this);
}

void stereo_camera::cuda_mapResources_on(){
	cudaGraphicsMapResources(1, &cimg_l, 0);
	cudaGraphicsMapResources(1, &cimg_r, 0);
}

void stereo_camera::update(){
	
	if (thread_data->new_frame) {
		// Update the ZED frame counter
		//std::cout<<"yeh, there is a new frame come."<<std::endl;
        thread_data->mtx.lock();
        cudaArray_t arrIm;
        cudaGraphicsSubResourceGetMappedArray(&arrIm, cimg_l, 0, 0);
        cudaMemcpy2DToArray(arrIm, 0, 0, thread_data->zed_image[0].getPtr<sl::uchar1>(sl::MEM_GPU), thread_data->zed_image[0].getStepBytes(sl::MEM_GPU), thread_data->zed_image[0].getWidth() * 4, thread_data->zed_image[0].getHeight(), cudaMemcpyDeviceToDevice);

        cudaGraphicsSubResourceGetMappedArray(&arrIm, cimg_r, 0, 0);
        cudaMemcpy2DToArray(arrIm, 0, 0, thread_data->zed_image[1].getPtr<sl::uchar1>(sl::MEM_GPU), thread_data->zed_image[1].getStepBytes(sl::MEM_GPU), thread_data->zed_image[0].getWidth() * 4, thread_data->zed_image[0].getHeight(), cudaMemcpyDeviceToDevice);
        thread_data->mtx.unlock();
		thread_data->new_frame = false;
	}
	
}

void stereo_camera::draw_image(stereo_camera_eye eye_type_){
	switch(eye_type_){
		case stereo_camera_eye::Left:
			glUseProgram(ProgramID);
			// Bind the isLeft value
            glUniform1ui(glGetUniformLocation(ProgramID, "isLeft"), 1U);
			glBindTexture(GL_TEXTURE_2D, zedTextureID[0]);
			glBindVertexArray(VAO);
 
            // Draw the ZED image
			glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
			glBindVertexArray(0);
			break;
			
		case stereo_camera_eye::Right:
			glBindTexture(GL_TEXTURE_2D, zedTextureID[1]);
            // Bind the isLeft value
            glUniform1ui(glGetUniformLocation(ProgramID, "isLeft"), 0U);
            // Draw the ZED image
			glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
			break;
	}
}

GLuint stereo_camera::CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader ){
	GLuint unProgramID = glCreateProgram();

	GLuint nSceneVertexShader = glCreateShader(GL_VERTEX_SHADER);
	glShaderSource( nSceneVertexShader, 1, &pchVertexShader, NULL);
	glCompileShader( nSceneVertexShader );

	GLint vShaderCompiled = GL_FALSE;
	glGetShaderiv( nSceneVertexShader, GL_COMPILE_STATUS, &vShaderCompiled);
	if ( vShaderCompiled != GL_TRUE)
	{
		//dprintf("%s - Unable to compile vertex shader %d!\n", pchShaderName, nSceneVertexShader);
		glDeleteProgram( unProgramID );
		glDeleteShader( nSceneVertexShader );
		return 0;
	}
	glAttachShader( unProgramID, nSceneVertexShader);
	glDeleteShader( nSceneVertexShader ); // the program hangs onto this once it's attached

	GLuint  nSceneFragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource( nSceneFragmentShader, 1, &pchFragmentShader, NULL);
	glCompileShader( nSceneFragmentShader );

	GLint fShaderCompiled = GL_FALSE;
	glGetShaderiv( nSceneFragmentShader, GL_COMPILE_STATUS, &fShaderCompiled);
	if (fShaderCompiled != GL_TRUE)
	{
		//dprintf("%s - Unable to compile fragment shader %d!\n", pchShaderName, nSceneFragmentShader );
		glDeleteProgram( unProgramID );
		glDeleteShader( nSceneFragmentShader );
		return 0;	
	}

	glAttachShader( unProgramID, nSceneFragmentShader );
	glDeleteShader( nSceneFragmentShader ); // the program hangs onto this once it's attached

	glLinkProgram( unProgramID );

	GLint programSuccess = GL_TRUE;
	glGetProgramiv( unProgramID, GL_LINK_STATUS, &programSuccess);
	if ( programSuccess != GL_TRUE )
	{
		//dprintf("%s - Error linking program %d!\n", pchShaderName, unProgramID);
		glDeleteProgram( unProgramID );
		return 0;
	}

	glUseProgram( unProgramID );
	glUseProgram( 0 );

	return unProgramID;
}

		

		
