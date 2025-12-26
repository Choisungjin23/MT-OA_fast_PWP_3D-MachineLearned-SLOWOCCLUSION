#include "../include/CameraData.hpp"
#include "../include/CUDA/cuda_kernal_warpper.h"
#include <opencv2/opencv.hpp>

CameraData::CameraData(int cam_num)
{
    camera_number = cam_num ;
    
    raw_image = nullptr ;
    visualizing_image = nullptr ;
    intrinsic_matrix = new float[9] ;
    h_extrinsic_matrix = new float[16];
    d_extrinsic_matrix = nullptr ;
    h_extrinsic_matrix_inv = new float[16];
    d_extrinsic_matrix_inv = nullptr ;
    gl_view_matrix = glm::mat4(1.f) ;
    gl_extrinsic_matrix = glm::mat4(1.f) ;
}

void CameraData::SetupClassVariable()
{
    //カメラ行列のセットアップを行う。
    SetDefaultInstrinsicMatrix();
    SetExtrinsicCameraMatrix();
    
    //deviceメモリの場合は、デバイスメモリの確保を行う。
    SetUpDeviceMemory() ;
    
}


//キャリブレーションで得られた投影行列をfloat配列にセットする関数(画素数：1032*772)。
void CameraData::SetDefaultInstrinsicMatrix()
{
	float parameter_value[9]; //キャリブレーションの値を保持する変数定義。
	LoadMatrixFromFile(parameter_value, "intrinsic");
	
	intrinsic_matrix[0] = parameter_value[0] ;
	intrinsic_matrix[1] = parameter_value[1] ;
	intrinsic_matrix[2] = parameter_value[2] ;
	intrinsic_matrix[3] = parameter_value[3] ;
	intrinsic_matrix[4] = parameter_value[4] ;
	intrinsic_matrix[5] = parameter_value[5] ;
	intrinsic_matrix[6] = parameter_value[6] ;
	intrinsic_matrix[7] = parameter_value[7] ;
	intrinsic_matrix[8] = parameter_value[8] ;
}

void CameraData::SetExtrinsicCameraMatrix()
{
    float parameter_value[16]; //キャリブレーションの値を保持する変数定義。

	LoadMatrixFromFile(parameter_value, "extrinsic");
	
    //1. 同時変換行列（カメラ　TO　基準）の代入。
    //ステレオキャリブレーションで得られた値を代入。
	h_extrinsic_matrix[0] = parameter_value[0];
	h_extrinsic_matrix[1] = parameter_value[1];
	h_extrinsic_matrix[2] = parameter_value[2];
	h_extrinsic_matrix[3] = parameter_value[3];
	h_extrinsic_matrix[4] = parameter_value[4];
	h_extrinsic_matrix[5] = parameter_value[5];
	h_extrinsic_matrix[6] = parameter_value[6];
	h_extrinsic_matrix[7] = parameter_value[7];
	h_extrinsic_matrix[8] = parameter_value[8];
    h_extrinsic_matrix[9] = parameter_value[9];
	h_extrinsic_matrix[10] = parameter_value[10];
	h_extrinsic_matrix[11] = parameter_value[11];
	h_extrinsic_matrix[12] = parameter_value[12];
	h_extrinsic_matrix[13] = parameter_value[13];
	h_extrinsic_matrix[14] = parameter_value[14];
	h_extrinsic_matrix[15] = parameter_value[15];

    //2. 同時変換行列（基準　TO　カメラ）の代入。
    //逆行列を計算する。
    //OpenCVに代入→逆行列の計算（Inv）→floatに再代入する。
    cv::Mat calib_rotate=cv::Mat::zeros(3,3, CV_32FC1); //キャリブレーションで得た外部行列（回転行列）。
	cv::Mat calib_trans=cv::Mat::zeros(3,1, CV_32FC1); //並行ベクトル。
	calib_rotate.at<float>(0,0)=h_extrinsic_matrix[0];
	calib_rotate.at<float>(0,1)=h_extrinsic_matrix[1];
	calib_rotate.at<float>(0,2)=h_extrinsic_matrix[2];
	calib_rotate.at<float>(1,0)=h_extrinsic_matrix[4];
	calib_rotate.at<float>(1,1)=h_extrinsic_matrix[5];
	calib_rotate.at<float>(1,2)=h_extrinsic_matrix[6];
	calib_rotate.at<float>(2,0)=h_extrinsic_matrix[8];
	calib_rotate.at<float>(2,1)=h_extrinsic_matrix[9];
	calib_rotate.at<float>(2,2)=h_extrinsic_matrix[10];
    calib_trans.at<float>(0,0)=h_extrinsic_matrix[3];
	calib_trans.at<float>(1,0)=h_extrinsic_matrix[7];
	calib_trans.at<float>(2,0)=h_extrinsic_matrix[11];
    cv::Mat calib_rotate_inv=cv::Mat::zeros(3,3, CV_32FC1); //カメラ2のopenglカメラ行列。
	cv::Mat calib_trans_inv=cv::Mat::zeros(3,1, CV_32FC1);
	calib_rotate_inv=calib_rotate.inv(); //カメラ２の基準座標系。
	calib_trans_inv=-calib_rotate.inv()*calib_trans;
    h_extrinsic_matrix_inv[0]=calib_rotate_inv.at<float>(0,0);
	h_extrinsic_matrix_inv[1]=calib_rotate_inv.at<float>(0,1);
	h_extrinsic_matrix_inv[2]=calib_rotate_inv.at<float>(0,2);
	h_extrinsic_matrix_inv[3]=calib_trans_inv.at<float>(0,0);
	h_extrinsic_matrix_inv[4]=calib_rotate_inv.at<float>(1,0);
	h_extrinsic_matrix_inv[5]=calib_rotate_inv.at<float>(1,1);
	h_extrinsic_matrix_inv[6]=calib_rotate_inv.at<float>(1,2);
	h_extrinsic_matrix_inv[7]=calib_trans_inv.at<float>(1,0);
    h_extrinsic_matrix_inv[8]=calib_rotate_inv.at<float>(2,0);
	h_extrinsic_matrix_inv[9]=calib_rotate_inv.at<float>(2,1);
	h_extrinsic_matrix_inv[10]=calib_rotate_inv.at<float>(2,2);
	h_extrinsic_matrix_inv[11]=calib_trans_inv.at<float>(2,0);
    h_extrinsic_matrix_inv[12]=0.0f;
	h_extrinsic_matrix_inv[13]=0.0f;
	h_extrinsic_matrix_inv[14]=0.0f;
	h_extrinsic_matrix_inv[15]=1.0f;

    //3. 同時変換行列（OpeｎGL）の代入。
    //opneglのビュー行列を代入する。
	cv::Mat camera_rotate_opengl=cv::Mat::zeros(3,3, CV_32FC1); 
	camera_rotate_opengl.at<float>(0,0)=1.0f;
	camera_rotate_opengl.at<float>(1,1)=-1.0f;
	camera_rotate_opengl.at<float>(2,2)=-1.0f;
	//opengl用外部パラメータ。
	cv::Mat calib_rotate_opengl=cv::Mat::zeros(3,3, CV_32FC1); //カメラ2のopenglカメラ行列。
	cv::Mat calib_trans_opengl=cv::Mat::zeros(3,1, CV_32FC1);
	calib_rotate_opengl=calib_rotate.inv()*camera_rotate_opengl; //カメラ２の基準座標系。
	calib_trans_opengl=camera_rotate_opengl*calib_trans;
	gl_extrinsic_matrix[0][0] = calib_rotate_opengl.at<float>(0,0);
	gl_extrinsic_matrix[1][0] = calib_rotate_opengl.at<float>(1,0);
	gl_extrinsic_matrix[2][0] = calib_rotate_opengl.at<float>(2,0);
	gl_extrinsic_matrix[3][0] = calib_trans_opengl.at<float>(0,0); 
	gl_extrinsic_matrix[0][1] = calib_rotate_opengl.at<float>(0,1);
	gl_extrinsic_matrix[1][1] = calib_rotate_opengl.at<float>(1,1);
	gl_extrinsic_matrix[2][1] = calib_rotate_opengl.at<float>(2,1);
	gl_extrinsic_matrix[3][1] = calib_trans_opengl.at<float>(1,0);
	gl_extrinsic_matrix[0][2] = calib_rotate_opengl.at<float>(0,2);
	gl_extrinsic_matrix[1][2] = calib_rotate_opengl.at<float>(1,2);
	gl_extrinsic_matrix[2][2] = calib_rotate_opengl.at<float>(2,2);
	gl_extrinsic_matrix[3][2] = calib_trans_opengl.at<float>(2,0);
	gl_extrinsic_matrix[0][3] = 0.0f;
	gl_extrinsic_matrix[1][3] = 0.0f;
	gl_extrinsic_matrix[2][3] = 0.0f;
	gl_extrinsic_matrix[3][3] = 1.0f;

    gl_view_matrix = gl_extrinsic_matrix;
}


void CameraData::SetUpDeviceMemory()
{
    init_device_memory(raw_image, INPUT_CAMERA_HEIGHT * INPUT_CAMERA_WIDTH );
    init_device_memory(visualizing_image, 4 * CAMERA_IMAGE_HEIGHT * CAMERA_IMAGE_WIDTH );
    init_device_memory(d_extrinsic_matrix, 16 * sizeof(float));
    init_device_memory(d_extrinsic_matrix_inv, 16 * sizeof(float));
    
    copy_to_device_memory(d_extrinsic_matrix, h_extrinsic_matrix, 16 * sizeof(float)) ;
    copy_to_device_memory(d_extrinsic_matrix_inv, h_extrinsic_matrix_inv, 16 * sizeof(float)) ;
}


void CameraData::LoadMatrixFromFile(float* camera_matrix, std::string matrix_type) {
    std::string parameter_type;
    std::string str_cam_number;
    std::string file_path;

    if (1 == camera_number) str_cam_number = "cam1/"; //内部パラメータのmファイルのパスを指定。
    if (2 == camera_number) str_cam_number = "cam2/"; //外部パラメータのmファイルのパスを指定。
    if (3 == camera_number) str_cam_number = "cam3/"; //外部パラメータのmファイルのパスを指定。

    if ("intrinsic" == matrix_type) file_path = RESOURCE_PATH + "/calibration_parameter/intrinsic_matrix/" + str_cam_number + "intrinsicMatrix.m";    //内部パラメータのmファイルのパスを指定。
    if ("extrinsic" == matrix_type) file_path = RESOURCE_PATH + "/calibration_parameter/stereo_matrix/" + str_cam_number + "extrinsicMatrix.m";         //外部パラメータのmファイルのパスを指定。

    std::ifstream file(file_path);
    if (!file) {
        std::cerr << "ファイルを開けません" << std::endl;
    }

    std::vector<std::vector<float>> matrix;
    std::string line;
    while (std::getline(file, line)) {
        replace(line.begin(), line.end(), '[', ' ');
        std::istringstream iss(line);
        std::vector<float> row;
        float value;
        char comma; // コンマやセミコロンを読み飛ばすための変数

        while (iss >> value) {
            row.push_back(value);
            iss >> comma; // コンマやセミコロンを読み飛ばす
        }

        matrix.push_back(row);
    }

    file.close();

    // マトリックスの中身を表示
    int i = 0;
    for (const auto& row : matrix) {
        for (const float& value : row) {
            camera_matrix[i] = value;
            i++;
        }
    }
}

void CameraData::CleanUpMemory()
{
    
    delete[] intrinsic_matrix;
    delete[] h_extrinsic_matrix;
    delete[] h_extrinsic_matrix_inv;
    
    free_device_memory(raw_image);
    free_device_memory(visualizing_image);
    free_device_memory(d_extrinsic_matrix);
    free_device_memory(d_extrinsic_matrix_inv);
    
}
