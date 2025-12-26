#include "../include/CameraLevelData.hpp"
#include <opencv2/opencv.hpp>

using namespace std;

CameraLevelData::CameraLevelData(int cam_num, int level_num)
{
    camera_number = cam_num ;
    level_number = level_num ;
    flag_initialize = false ;
    gl_instrinsic_matrix = glm::mat4(1.f) ;
    gl_extrinsic_matrix = glm::mat4(1.f) ;

    h_intrinsic_camera_matrix = new float[9];
    h_intrinsic_camera_matrix_inv = new float[9];
    d_intrinsic_camera_matrix = nullptr ;
    d_intrinsic_camera_matrix_inv = nullptr ;
    extrinsic_camera_matrix = new float[16];
    extrinsic_camera_matrix_inv = new float[16];
    d_extrinsic_camera_matrix = nullptr ;
    d_extrinsic_camera_matrix_inv = nullptr ;
    
    rgb_image = nullptr ;
    gray_image_current = nullptr ;
    gray_image_before = nullptr ;
    depth_image = nullptr ;
    mask_image = nullptr ;
    occ_mask_image = nullptr ;
    contour_image = nullptr ;
    histogram_f_notNormalize = nullptr ;
    histogram_b_notNormalize = nullptr ;
    histogram_f_Normalize = nullptr ;
    histogram_b_Normalize = nullptr ;
    histogramAreas_f_b = nullptr ;   
}

void CameraLevelData::SetUpClassMember(float* default_intrinsic)
{
    SetUpVariable() ;

    //カメラ行列のセットアップを行う。
    SetInstrinsicCameraMatrix(default_intrinsic);
    
    //deviceメモリの場合は、デバイスメモリの確保を行う。
    SetUpDeviceMemory() ;
    
}

void CameraLevelData::SetUpDeviceMemory()
{
    init_device_memory(d_intrinsic_camera_matrix, 4 * 9);
    init_device_memory(d_intrinsic_camera_matrix_inv, 4 * 9);
    init_device_memory(d_extrinsic_camera_matrix, 4 * 16);
    init_device_memory(d_extrinsic_camera_matrix_inv, 4 * 16);
    init_device_memory(rgb_image, width * height * 3);
    init_device_memory(gray_image_current, width * height);
    init_device_memory(gray_image_before, width * height);
    init_device_memory(depth_image, 4 * width * height);
    init_device_memory(mask_image, width * height);
    init_device_memory(occ_mask_image, width * height);
    init_device_memory(contour_image, 4 * width * height);
    init_device_memory(histogram_f_notNormalize, 4 * 32 * 32 * 32);
    init_device_memory(histogram_b_notNormalize, 4 * 32 * 32 * 32);
    init_device_memory(histogram_f_Normalize, 4 * 32 * 32 * 32);
    init_device_memory(histogram_b_Normalize, 4 * 32 * 32 * 32);
    init_device_memory(histogramAreas_f_b, 4 * 2);
    
    
    copy_to_device_memory(d_intrinsic_camera_matrix, h_intrinsic_camera_matrix, 9 * sizeof(float));
	copy_to_device_memory(d_intrinsic_camera_matrix_inv, h_intrinsic_camera_matrix_inv, 9 * sizeof(float));
    copy_to_device_memory(d_extrinsic_camera_matrix, extrinsic_camera_matrix, 16 * sizeof(float));
	copy_to_device_memory(d_extrinsic_camera_matrix_inv, extrinsic_camera_matrix_inv, 16 * sizeof(float));
	
    cout<<"camera matrix"<<endl;
    cout<<h_intrinsic_camera_matrix[0]<<", "<<h_intrinsic_camera_matrix[1]<<", "<<h_intrinsic_camera_matrix[2]<<endl;
    cout<<h_intrinsic_camera_matrix[3]<<", "<<h_intrinsic_camera_matrix[4]<<", "<<h_intrinsic_camera_matrix[5]<<endl;
    cout<<h_intrinsic_camera_matrix[6]<<", "<<h_intrinsic_camera_matrix[7]<<", "<<h_intrinsic_camera_matrix[8]<<endl;
}

void CameraLevelData::SetUpVariable()
{
    switch (level_number)
    {
    case 0:
        dspl_num = 1 ;
        break;
    case 1:
        dspl_num = 2 ;
        break;
    case 2:
        dspl_num = 4 ;
        break;
    default:
        dspl_num = 0 ;
        break;
    }
    height = CAMERA_IMAGE_HEIGHT / dspl_num ;
    width = CAMERA_IMAGE_WIDTH / dspl_num ;

}

//キャリブレーションで得られた投影行列をfloat配列にセットする関数(画素数：1032*772)。
void CameraLevelData::SetInstrinsicCameraMatrix(float* default_intrinsic)
{
	h_intrinsic_camera_matrix[0] = default_intrinsic[0] / dspl_num ;
	h_intrinsic_camera_matrix[1] = 0.0f;
	h_intrinsic_camera_matrix[2] = (default_intrinsic[2] - 260) / dspl_num ;
	h_intrinsic_camera_matrix[3] = 0.0f;
	h_intrinsic_camera_matrix[4] = default_intrinsic[4]/ dspl_num ;
	h_intrinsic_camera_matrix[5] = (default_intrinsic[5] - 130 )/ dspl_num ;
	h_intrinsic_camera_matrix[6] = 0.0f;
	h_intrinsic_camera_matrix[7] = 0.0f;
	h_intrinsic_camera_matrix[8] = default_intrinsic[8];

    h_intrinsic_camera_matrix_inv[0] = dspl_num / default_intrinsic[0] ;
	h_intrinsic_camera_matrix_inv[1] = 0.0f;
	h_intrinsic_camera_matrix_inv[2] = - (default_intrinsic[2] - 260) / default_intrinsic[0] ;
	h_intrinsic_camera_matrix_inv[3] = 0.0f;
	h_intrinsic_camera_matrix_inv[4] = dspl_num / default_intrinsic[4] ;
	h_intrinsic_camera_matrix_inv[5] = - (default_intrinsic[5] - 130 )  / default_intrinsic[4] ;
	h_intrinsic_camera_matrix_inv[6] = 0.0f;
	h_intrinsic_camera_matrix_inv[7] = 0.0f;
	h_intrinsic_camera_matrix_inv[8] = 1.0f;

    gl_instrinsic_matrix[0][0] = h_intrinsic_camera_matrix[0] * 2.0 / height;
	gl_instrinsic_matrix[0][1] = 0.0f;
	gl_instrinsic_matrix[0][2] = 0.0f;
	gl_instrinsic_matrix[0][3] = 0.0f;
	gl_instrinsic_matrix[1][0] = 0.0f;
	gl_instrinsic_matrix[1][1] = -h_intrinsic_camera_matrix[4] * 2.0 / height;
	gl_instrinsic_matrix[1][2] = 0.0f;
	gl_instrinsic_matrix[1][3] = 0.0f;
	gl_instrinsic_matrix[2][0] = 0.0f;
	gl_instrinsic_matrix[2][1] = 0.0f;
	gl_instrinsic_matrix[2][2] = ( zn + zf )/( zn - zf );
	gl_instrinsic_matrix[2][3] = -1.0f;
	gl_instrinsic_matrix[3][0] = 0.0f;
	gl_instrinsic_matrix[3][1] = -0.0f;
	gl_instrinsic_matrix[3][2] = 2 * zn * zf/( zn - zf );
	gl_instrinsic_matrix[3][3] = 0.0f;


}

void CameraLevelData::CleanUpMemory()
{
    
    delete[] h_intrinsic_camera_matrix;
    delete[] h_intrinsic_camera_matrix_inv;
    delete[] extrinsic_camera_matrix;
    delete[] extrinsic_camera_matrix_inv ;

    free_device_memory(d_intrinsic_camera_matrix);
    free_device_memory(d_intrinsic_camera_matrix_inv);
    free_device_memory(rgb_image);
    free_device_memory(gray_image_current);
    free_device_memory(gray_image_before);
    free_device_memory(depth_image);
    free_device_memory(mask_image);
    free_device_memory(occ_mask_image);
    free_device_memory(contour_image);
    free_device_memory(histogram_f_notNormalize);
    free_device_memory(histogram_b_notNormalize);
    free_device_memory(histogram_f_Normalize);
    free_device_memory(histogram_b_Normalize);
    free_device_memory(histogramAreas_f_b);
    
}
