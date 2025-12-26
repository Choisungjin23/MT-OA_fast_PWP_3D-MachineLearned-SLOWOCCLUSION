#ifndef CAMERA_DATA_H
#define CAMERA_DATA_H

#include <stdio.h>
#include <glm/glm.hpp>
#include <m3api/xiApi.h> // xiema camera
#include "./Parameter.hpp"

class CameraData
{
    private:
        int camera_number ;
        void SetDefaultInstrinsicMatrix() ;
        void SetExtrinsicCameraMatrix() ;
        void SetUpDeviceMemory() ;
        void LoadMatrixFromFile(float* camera_matrix, std::string matrix_type) ;
                

    public:
        CameraData(int cam_num) ;
        
        void SetupClassVariable();
        void CleanUpMemory();
        
        unsigned char* raw_image ;
        unsigned char* visualizing_image ;
        float* intrinsic_matrix ;
        float* h_extrinsic_matrix ;
        float* d_extrinsic_matrix ;
        float* h_extrinsic_matrix_inv ;
        float* d_extrinsic_matrix_inv ;
        glm::mat4 gl_extrinsic_matrix ;
        glm::mat4 gl_view_matrix ;

       
};

#endif