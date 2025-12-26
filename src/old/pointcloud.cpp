#include "pointcloud.hh"

PointCloud::PointCloud():
    hasNewPCL_(false), initialized_(false) {}

PointCloud::~PointCloud() {
    close();
}

void PointCloud::close() {
    if (initialized_) {
        initialized_ = false;
        matGPU_.free();
        glDeleteBuffers(1, &bufferGLID_);
    }
}

void PointCloud::Init(unsigned int width, unsigned int height, CUcontext ctx) {
	ProgramID = CompileGLShader(
		// vertex shader
		"#version 330 core\n"
		"layout(location = 0) in vec4 in_VertexRGBA;\n"
		"uniform mat4 u_mvpMatrix;\n"
		"out vec3 b_color;\n"
		"vec4 decomposeFloat(const in float value)\n"
		"{\n"
		"   uint rgbaInt = floatBitsToUint(value);\n"
		"	uint bIntValue = (rgbaInt / 256U / 256U) % 256U;\n"
		"	uint gIntValue = (rgbaInt / 256U) % 256U;\n"
		"	uint rIntValue = (rgbaInt) % 256U; \n"
		"	return vec4(rIntValue / 255.0f, gIntValue / 255.0f, bIntValue / 255.0f, 1.0); \n"
		"}\n"
		"void main() {\n"
	// Decompose the 4th channel of the XYZRGBA buffer to retrieve the color of the point (1float to 4uint)
		"   b_color = decomposeFloat(in_VertexRGBA.a).xyz;\n"
		"	gl_Position = u_mvpMatrix * vec4(in_VertexRGBA.xyz, 1);\n"
		"}\n",
	// fragment shader
		"#version 330 core\n"
		"in vec3 b_color;\n"
		"layout(location = 0) out vec4 out_Color;\n"
		"void main() {\n"
		"   out_Color = vec4(b_color, 1);\n"
		"}\n"
		);
	
    width_ = width;
    height_ = height;
    cuda_zed_ctx = ctx;
    glGenBuffers(1, &bufferGLID_);
    glBindBuffer(GL_ARRAY_BUFFER, bufferGLID_);
    glBufferData(GL_ARRAY_BUFFER, width_ * height_ * 4 * sizeof(float), 0, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // Set current Cuda context, as this function is called in a thread which doesn't handle the Cuda context
    cuCtxSetCurrent(cuda_zed_ctx);

    cudaError_t err = cudaGraphicsGLRegisterBuffer(&bufferCudaID_, bufferGLID_, cudaGraphicsRegisterFlagsNone);
    if (err != cudaSuccess)
        std::cerr << "Error: CUDA - OpenGL Interop failed (" << err << ")" << std::endl;

    shader_ = Shader(POINTCLOUD_VERTEX_SHADER, POINTCLOUD_FRAGMENT_SHADER);
    shMVPMatrixLoc_ = glGetUniformLocation(shader_.getProgramId(), "u_mvpMatrix");

    matGPU_.alloc(width_, height_, sl::MAT_TYPE_32F_C4, sl::MEM_GPU);
    initialized_ = true;
}

void PointCloud::pushNewPC(sl::Mat &matXYZRGBA) {
    if (initialized_) {
        cuCtxSetCurrent(cuda_zed_ctx);
        matGPU_.setFrom(matXYZRGBA, sl::COPY_TYPE_GPU_GPU);
        hasNewPCL_ = true;
    }
}

void PointCloud::update() {
    if (hasNewPCL_ && initialized_) {
        cudaError_t err = cudaGraphicsMapResources(1, &bufferCudaID_, 0);
        if (err != cudaSuccess)
            std::cerr << "Error: CUDA MapResources (" << err << ")" << std::endl;

        err = cudaGraphicsResourceGetMappedPointer((void**) &xyzrgbaMappedBuf_, &numBytes_, bufferCudaID_);
        if (err != cudaSuccess)
            std::cerr << "Error: CUDA GetMappedPointer (" << err << ")" << std::endl;

        err = cudaMemcpy(xyzrgbaMappedBuf_, matGPU_.getPtr<sl::float4>(sl::MEM_GPU), numBytes_, cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess)
            std::cerr << "Error: CUDA MemCpy (" << err << ")" << std::endl;

        err = cudaGraphicsUnmapResources(1, &bufferCudaID_, 0);
        if (err != cudaSuccess)
            std::cerr << "Error: CUDA UnmapResources (" << err << ")" << std::endl;

        hasNewPCL_ = false;
    }
}

void PointCloud::draw(const sl::Transform& vp) {
    if (initialized_) {
        glUseProgram(ProgramID);
        glUniformMatrix4fv(shMVPMatrixLoc_, 1, GL_FALSE, vp.m);

        glBindBuffer(GL_ARRAY_BUFFER, bufferGLID_);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, 0);
        glEnableVertexAttribArray(0);

        glDrawArrays(GL_POINTS, 0, width_ * height_);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glUseProgram(0);
    }
}

unsigned int PointCloud::getWidth() {
    return width_;
}

unsigned int PointCloud::getHeight() {
    return height_;
}

void PointCloud::CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader ){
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
