#ifndef POINTCLOUD_HH
#define POINTCLOUD_HH

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include <sl/Camera.hpp>

#include <iostream>
#include <vector>

class PointCloud {
public:
    PointCloud();
    ~PointCloud();

    // Initialize Opengl and Cuda buffers
    // Warning: must be called in the Opengl thread
    void Init(unsigned int width, unsigned int height, CUcontext ctx);
    // Push a new point cloud
    // Warning: can be called from any thread but the mutex "mutexData" must be locked
    void pushNewPC(sl::Mat &matXYZRGBA);
    // Update the Opengl buffer
    // Warning: must be called in the Opengl thread
    void update();
    // Draw the point cloud
    // Warning: must be called in the Opengl thread
    void draw(const sl::Transform& vp);
    // Close (disable update)
    void close();

    unsigned int getWidth();
    unsigned int getHeight();

    std::mutex mutexData;
    CUcontext cuda_zed_ctx;
private:
    unsigned int width_ = 0;
    unsigned int height_ = 0;

    sl::Mat matGPU_;
    bool hasNewPCL_ = false;
    bool initialized_ = false;
    //Shader shader_;
    GLuint shMVPMatrixLoc_;
    size_t numBytes_;
    float* xyzrgbaMappedBuf_;
    GLuint bufferGLID_;
    cudaGraphicsResource* bufferCudaID_;
    
private:
		GLuint ProgramID;
		GLuint CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader );
};

#endif
