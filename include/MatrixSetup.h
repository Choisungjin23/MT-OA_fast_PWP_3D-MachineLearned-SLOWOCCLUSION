#ifndef MATRIX_SETUP_H
#define MATRIX_SETUP_H

#include<stdio.h>
#include<cuda.h>
#include<opencv2/opencv.hpp>
#include <glm/glm.hpp>

using namespace cv;

//キャリブレーションで得た値を、行列に代入する関数。
void calibration_setup(Mat& calibration_rotate_mat, Mat& calibration_trans_mat, 
                    float rotate_11, float rotate_12, float rotate_13, 
                    float rotate_21, float rotate_22, float rotate_23, 
                    float rotate_31, float rotate_32, float rotate_33, 
                    float trans_1, float trans_2, float trans_3)
{
    calibration_rotate_mat.at<float>(0,0)=rotate_11;
	calibration_rotate_mat.at<float>(0,1)=rotate_12;
	calibration_rotate_mat.at<float>(0,2)=rotate_13;
	
	calibration_rotate_mat.at<float>(1,0)=rotate_21;
	calibration_rotate_mat.at<float>(1,1)=rotate_22;
	calibration_rotate_mat.at<float>(1,2)=rotate_23;

	calibration_rotate_mat.at<float>(2,0)=rotate_31;
	calibration_rotate_mat.at<float>(2,1)=rotate_32;
	calibration_rotate_mat.at<float>(2,2)=rotate_33;

    calibration_trans_mat.at<float>(0,0)=trans_1;
	calibration_trans_mat.at<float>(1,0)=trans_2;
	calibration_trans_mat.at<float>(2,0)=trans_3;
}

//カメラ1to2と2to3から、1to3の同時変換を計算する。
void calibration_calc(Mat& calibration_rotate_mat_out, Mat& calibration_trans_mat_out,
					Mat& calibration_rotate_mat_in_1, Mat& calibration_trans_mat_in_1,
					Mat& calibration_rotate_mat_in_2, Mat& calibration_trans_mat_in_2)
{
	float in_1_rot_11=calibration_rotate_mat_in_1.at<float>(0,0);
	float in_1_rot_12=calibration_rotate_mat_in_1.at<float>(0,1);
	float in_1_rot_13=calibration_rotate_mat_in_1.at<float>(0,2);
	float in_1_rot_21=calibration_rotate_mat_in_1.at<float>(1,0);
	float in_1_rot_22=calibration_rotate_mat_in_1.at<float>(1,1);
	float in_1_rot_23=calibration_rotate_mat_in_1.at<float>(1,2);
	float in_1_rot_31=calibration_rotate_mat_in_1.at<float>(2,0);
	float in_1_rot_32=calibration_rotate_mat_in_1.at<float>(2,1);
	float in_1_rot_33=calibration_rotate_mat_in_1.at<float>(2,2);

	float in_1_trans_1=calibration_trans_mat_in_1.at<float>(0,0);
	float in_1_trans_2=calibration_trans_mat_in_1.at<float>(1,0);
	float in_1_trans_3=calibration_trans_mat_in_1.at<float>(2,0);

	float in_2_rot_11=calibration_rotate_mat_in_2.at<float>(0,0);
	float in_2_rot_12=calibration_rotate_mat_in_2.at<float>(0,1);
	float in_2_rot_13=calibration_rotate_mat_in_2.at<float>(0,2);
	float in_2_rot_21=calibration_rotate_mat_in_2.at<float>(1,0);
	float in_2_rot_22=calibration_rotate_mat_in_2.at<float>(1,1);
	float in_2_rot_23=calibration_rotate_mat_in_2.at<float>(1,2);
	float in_2_rot_31=calibration_rotate_mat_in_2.at<float>(2,0);
	float in_2_rot_32=calibration_rotate_mat_in_2.at<float>(2,1);
	float in_2_rot_33=calibration_rotate_mat_in_2.at<float>(2,2);

	float in_2_trans_1=calibration_trans_mat_in_2.at<float>(0,0);
	float in_2_trans_2=calibration_trans_mat_in_2.at<float>(1,0);
	float in_2_trans_3=calibration_trans_mat_in_2.at<float>(2,0);

	std::cout<<"同時変換行列"<<std::endl;
	
    calibration_rotate_mat_out.at<float>(0,0)=in_1_rot_11*in_2_rot_11 + in_1_rot_12*in_2_rot_21 + in_1_rot_13*in_2_rot_31;
	calibration_rotate_mat_out.at<float>(0,1)=in_1_rot_11*in_2_rot_12 + in_1_rot_12*in_2_rot_22 + in_1_rot_13*in_2_rot_32;
	calibration_rotate_mat_out.at<float>(0,2)=in_1_rot_11*in_2_rot_13 + in_1_rot_12*in_2_rot_23 + in_1_rot_13*in_2_rot_33;
	
	calibration_rotate_mat_out.at<float>(1,0)=in_1_rot_21*in_2_rot_11 + in_1_rot_22*in_2_rot_21 + in_1_rot_23*in_2_rot_31;
	calibration_rotate_mat_out.at<float>(1,1)=in_1_rot_21*in_2_rot_12 + in_1_rot_22*in_2_rot_22 + in_1_rot_23*in_2_rot_32;
	calibration_rotate_mat_out.at<float>(1,2)=in_1_rot_21*in_2_rot_13 + in_1_rot_22*in_2_rot_23 + in_1_rot_23*in_2_rot_33;

	calibration_rotate_mat_out.at<float>(2,0)=in_1_rot_31*in_2_rot_11 + in_1_rot_32*in_2_rot_21 + in_1_rot_33*in_2_rot_31;
	calibration_rotate_mat_out.at<float>(2,1)=in_1_rot_31*in_2_rot_12 + in_1_rot_32*in_2_rot_22 + in_1_rot_33*in_2_rot_32;
	calibration_rotate_mat_out.at<float>(2,2)=in_1_rot_31*in_2_rot_13 + in_1_rot_32*in_2_rot_23 + in_1_rot_33*in_2_rot_33;

    calibration_trans_mat_out.at<float>(0,0)=in_1_rot_11*in_2_trans_1 + in_1_rot_12*in_2_trans_2 + in_1_rot_13*in_2_trans_3 + in_1_trans_1;
	calibration_trans_mat_out.at<float>(1,0)=in_1_rot_21*in_2_trans_1 + in_1_rot_22*in_2_trans_2 + in_1_rot_23*in_2_trans_3 + in_1_trans_2;
	calibration_trans_mat_out.at<float>(2,0)=in_1_rot_31*in_2_trans_1 + in_1_rot_32*in_2_trans_2 + in_1_rot_33*in_2_trans_3 + in_1_trans_3;

	std::cout<<calibration_rotate_mat_out.at<float>(0,0)<<" "<<calibration_rotate_mat_out.at<float>(1,0)<<" "<<calibration_rotate_mat_out.at<float>(2,0)<<std::endl;
}

//カメラの内部行列を定義。
void inner_matrix_setup(float* inner_matrix, float* inner_matrix_inverse, int level)
{
	int num;
	if(0==level) num=1;
	else if(1==level) num=2;
	else num=4;

	inner_matrix[0] = 1284.71267/num;
	inner_matrix[2] = 256.0/num;
	inner_matrix[4] = 1284.26934/num;
	inner_matrix[5] = 256.0/num;
	inner_matrix[8] = 1.0;
	// inverse
	inner_matrix_inverse[0] = 0.0008*num;
	inner_matrix_inverse[2] = -0.1994;
	inner_matrix_inverse[4] = 0.0008*num;
	inner_matrix_inverse[5] = -0.1993;
	inner_matrix_inverse[8] = 1.0;
}

//カメラ２の射影行列を定義（計算）。
//疑似逆行列も計算する。
void projection_mat_setup_cam2(Mat& projection_mat, Mat& projection_pseudo_mat, float* inner_mat, Mat& calibration_rotate, Mat& calibration_trans)
{
	projection_mat.at<float>(0,0)=inner_mat[0]*calibration_rotate.at<float>(0,0)+inner_mat[2]*calibration_rotate.at<float>(2,0);
	projection_mat.at<float>(0,1)=inner_mat[0]*calibration_rotate.at<float>(0,1)+inner_mat[2]*calibration_rotate.at<float>(2,1);
	projection_mat.at<float>(0,2)=inner_mat[0]*calibration_rotate.at<float>(0,2)+inner_mat[2]*calibration_rotate.at<float>(2,2);
	projection_mat.at<float>(0,3)=inner_mat[0]*calibration_trans.at<float>(0,0)+inner_mat[2]*calibration_trans.at<float>(2,0);

	projection_mat.at<float>(1,0)=inner_mat[4]*calibration_rotate.at<float>(1,0)+inner_mat[5]*calibration_rotate.at<float>(2,0);
	projection_mat.at<float>(1,1)=inner_mat[4]*calibration_rotate.at<float>(1,1)+inner_mat[5]*calibration_rotate.at<float>(2,1);
	projection_mat.at<float>(1,2)=inner_mat[4]*calibration_rotate.at<float>(1,2)+inner_mat[5]*calibration_rotate.at<float>(2,2);
	projection_mat.at<float>(1,3)=inner_mat[4]*calibration_trans.at<float>(1,0)+inner_mat[5]*calibration_trans.at<float>(2,0);

	projection_mat.at<float>(2,0)=calibration_rotate.at<float>(2,0);
	projection_mat.at<float>(2,1)=calibration_rotate.at<float>(2,1);
	projection_mat.at<float>(2,2)=calibration_rotate.at<float>(2,2);
	projection_mat.at<float>(2,3)=calibration_trans.at<float>(2,0);

	cv::invert(projection_mat, projection_pseudo_mat, cv::DECOMP_SVD);
}

//カメラ２の射影行列をcudaメモリに代入。
void projection_mat_cuda_setup(float* projection_cuda_mat, float* projection_cuda_inverse_mat, Mat& projection_mat, Mat& projection_pseudo_mat)
{
	projection_cuda_mat[0] = projection_mat.at<float>(0,0);
	projection_cuda_mat[1] = projection_mat.at<float>(0,1);
	projection_cuda_mat[2] = projection_mat.at<float>(0,2);
	projection_cuda_mat[3] = projection_mat.at<float>(0,3);

	projection_cuda_mat[4] = projection_mat.at<float>(1,0);
	projection_cuda_mat[5] = projection_mat.at<float>(1,1);
	projection_cuda_mat[6] = projection_mat.at<float>(1,2);
	projection_cuda_mat[7] = projection_mat.at<float>(1,3);

	projection_cuda_mat[8] = projection_mat.at<float>(2,0);
	projection_cuda_mat[9] = projection_mat.at<float>(2,1);
	projection_cuda_mat[10] = projection_mat.at<float>(2,2);
	projection_cuda_mat[11] = projection_mat.at<float>(2,3);

	// inverse
	projection_cuda_inverse_mat[0] = projection_pseudo_mat.at<float>(0,0);
	projection_cuda_inverse_mat[1] = projection_pseudo_mat.at<float>(0,1);
	projection_cuda_inverse_mat[2] = projection_pseudo_mat.at<float>(0,2);
	
	projection_cuda_inverse_mat[3] = projection_pseudo_mat.at<float>(1,0);
	projection_cuda_inverse_mat[4] = projection_pseudo_mat.at<float>(1,1);
	projection_cuda_inverse_mat[5] = projection_pseudo_mat.at<float>(1,2);

	projection_cuda_inverse_mat[6] = projection_pseudo_mat.at<float>(2,0);
	projection_cuda_inverse_mat[7] = projection_pseudo_mat.at<float>(2,1);
	projection_cuda_inverse_mat[8] = projection_pseudo_mat.at<float>(2,2);

	projection_cuda_inverse_mat[9] = projection_pseudo_mat.at<float>(3,0);
	projection_cuda_inverse_mat[10] = projection_pseudo_mat.at<float>(3,1);
	projection_cuda_inverse_mat[11] = projection_pseudo_mat.at<float>(3,2);
}

//opengl用の投影行列を定義。
void projection_mat_opengl(glm::mat4& projection_mat_opengl, float* inner_matrix, float zn, float zf)
{
	projection_mat_opengl[0][0] = inner_matrix[0] * 2.0 / 512.0;
	projection_mat_opengl[0][1] = 0.0f;
	projection_mat_opengl[0][2] = 0.0f;
	projection_mat_opengl[0][3] = 0.0f;
	
	projection_mat_opengl[1][0] = 0.0f;
	projection_mat_opengl[1][1] = -inner_matrix[4] * 2.0 / 512.0;
	projection_mat_opengl[1][2] = 0.0f;
	projection_mat_opengl[1][3] = 0.0f;
	
	projection_mat_opengl[2][0] = 0.0f;
	projection_mat_opengl[2][1] = 0.0f;
	projection_mat_opengl[2][2] = ( zn + zf )/( zn - zf );
	projection_mat_opengl[2][3] = -1.0f;
	
	projection_mat_opengl[3][0] = 0.0f;
	projection_mat_opengl[3][1] = -0.0f;
	projection_mat_opengl[3][2] = 2 * zn * zf/( zn - zf );
	projection_mat_opengl[3][3] = 0.0f;
}

//カメラ２の同時変換行列を代入する関数。
void homog_trans_mat_setup(float* homog_trans_mat, Mat rotate, Mat trans)
{
	homog_trans_mat[0]=rotate.at<float>(0,0);
	homog_trans_mat[1]=rotate.at<float>(0,1);
	homog_trans_mat[2]=rotate.at<float>(0,2);
	homog_trans_mat[3]=trans.at<float>(0,0);
	
	homog_trans_mat[4]=rotate.at<float>(1,0);
	homog_trans_mat[5]=rotate.at<float>(1,1);
	homog_trans_mat[6]=rotate.at<float>(1,2);
	homog_trans_mat[7]=trans.at<float>(1,0);

	homog_trans_mat[8]=rotate.at<float>(2,0);
	homog_trans_mat[9]=rotate.at<float>(2,1);
	homog_trans_mat[10]=rotate.at<float>(2,2);
	homog_trans_mat[11]=trans.at<float>(2,0);

	homog_trans_mat[12]=0.0f;
	homog_trans_mat[13]=0.0f;
	homog_trans_mat[14]=0.0f;
	homog_trans_mat[15]=1.0f;
}
/*
void homog_trans_mat_setup(float* homog_trans_mat, Mat rotate, Mat trans)
{
	homog_trans_mat[0]=rotate.at<float>(0,0);
	homog_trans_mat[1]=rotate.at<float>(0,1);
	homog_trans_mat[2]=rotate.at<float>(0,2);
	homog_trans_mat[3]=trans.at<float>(0,0);
	
	homog_trans_mat[4]=-rotate.at<float>(1,0);
	homog_trans_mat[5]=-rotate.at<float>(1,1);
	homog_trans_mat[6]=-rotate.at<float>(1,2);
	homog_trans_mat[7]=-trans.at<float>(1,0);

	homog_trans_mat[8]=-rotate.at<float>(2,0);
	homog_trans_mat[9]=-rotate.at<float>(2,1);
	homog_trans_mat[10]=-rotate.at<float>(2,2);
	homog_trans_mat[11]=-trans.at<float>(2,0);

	homog_trans_mat[12]=0.0f;
	homog_trans_mat[13]=0.0f;
	homog_trans_mat[14]=0.0f;
	homog_trans_mat[15]=1.0f;
}
*/
#endif