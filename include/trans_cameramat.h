#ifndef TRANS_CAMERAMAT_H
#define TRANS_CAMERAMAT_H

#include <stdio.h>
#include <iostream>

//キャリブレーションから得たカメラ行列を、opengl座標系へ変換する関数。
void trans_camera_matrix(float& in_rot_00, float& in_rot_01, float& in_rot_02, 
                        float& in_rot_10, float& in_rot_11, float& in_rot_12, 
	                    float& in_rot_20, float& in_rot_21, float& in_rot_22,
	                    float& in_trans_0, float& in_trans_1, float& in_trans_2,
                        float& out_rot_00, float& out_rot_01, float& out_rot_02, 
                        float& out_rot_10, float& out_rot_11, float& out_rot_12, 
	                    float& out_rot_20, float& out_rot_21, float& out_rot_22,
	                    float& out_trans_0, float& out_trans_1, float& out_trans_2) {
                            
	float b_00, b_01, b_02, b_03;
	float b_10, b_11, b_12, b_13;
	float b_20, b_21, b_22, b_23;
	float b_30, b_31, b_32, b_33;
		
	b_00 = 1;
	b_01 = 0;
	b_02 = 0;
	b_03 = 0;
	b_10 = 0;
	b_11 = -1;
	b_12 = 0;
	b_13 = 0;
	b_20 = 0;
	b_21 = 0;
	b_22 = -1;
	b_23 = 0;
	b_30 = 0;
	b_31 = 0;
	b_32 = 0;
	b_33 = 1;
	
	//回転行列．
	out_rot_00 = in_rot_00 * b_00 + in_rot_10 * b_10 + in_rot_20 * b_20 ;
    out_rot_01 = in_rot_00 * b_01 + in_rot_10 * b_11 + in_rot_20 * b_21 ;
	out_rot_02 = in_rot_00 * b_02 + in_rot_10 * b_12 + in_rot_20 * b_22 ;

	out_rot_10 = in_rot_01 * b_00 + in_rot_11 * b_10 + in_rot_21 * b_20 ;
	out_rot_11 = in_rot_01 * b_01 + in_rot_11 * b_11 + in_rot_21 * b_21 ;
	out_rot_12 = in_rot_01 * b_02 + in_rot_11 * b_12 + in_rot_21 * b_22 ;

	out_rot_20 = in_rot_02 * b_00 + in_rot_12 * b_10 + in_rot_22 * b_20 ;
	out_rot_21 = in_rot_02 * b_01 + in_rot_12 * b_11 + in_rot_22 * b_21 ;
	out_rot_22 = in_rot_02 * b_02 + in_rot_12 * b_12 + in_rot_22 * b_22 ;

	//平行移動ベクトル．
	out_trans_0 = b_00 * in_trans_0 + b_10 * in_trans_1 + b_20 * in_trans_2 ;
	out_trans_1 = b_01 * in_trans_0 + b_11 * in_trans_1 + b_21 * in_trans_2 ;
	out_trans_2 = b_02 * in_trans_0 + b_12 * in_trans_1 + b_22 * in_trans_2 ;

}

//カメラ1から2への回転行列の逆行列。
void rotate_inv(float& in_rot_11, float& in_rot_12, float& in_rot_13, 
                float& in_rot_21, float& in_rot_22, float& in_rot_23, 
	            float& in_rot_31, float& in_rot_32, float& in_rot_33,
                float& out_rot_11, float& out_rot_12, float& out_rot_13, 
                float& out_rot_21, float& out_rot_22, float& out_rot_23, 
	            float& out_rot_31, float& out_rot_32, float& out_rot_33)
{
	float det=(in_rot_11*in_rot_22*in_rot_33)+(in_rot_12*in_rot_23*in_rot_31)+(in_rot_13*in_rot_21*in_rot_32)-(in_rot_13*in_rot_22*in_rot_31)-(in_rot_12*in_rot_21*in_rot_33)-(in_rot_11*in_rot_23*in_rot_32);
	out_rot_11=(1/(det+0.00001f))*(in_rot_22*in_rot_33-in_rot_23*in_rot_32);
	out_rot_12=-(1/(det+0.00001f))*(in_rot_12*in_rot_33-in_rot_13*in_rot_32);
	out_rot_13=(1/(det+0.00001f))*(in_rot_12*in_rot_23-in_rot_13*in_rot_22);
	out_rot_21=-(1/(det+0.00001f))*(in_rot_21*in_rot_33-in_rot_23*in_rot_31);
	out_rot_22=(1/(det+0.00001f))*(in_rot_11*in_rot_33-in_rot_13*in_rot_31);
	out_rot_23=-(1/(det+0.00001f))*(in_rot_11*in_rot_23-in_rot_13*in_rot_21);
	out_rot_31=(1/(det+0.00001f))*(in_rot_21*in_rot_32-in_rot_22*in_rot_31);
	out_rot_32=-(1/(det+0.00001f))*(in_rot_11*in_rot_32-in_rot_12*in_rot_31);
	out_rot_33=(1/(det+0.00001f))*(in_rot_11*in_rot_22-in_rot_12*in_rot_21);
}

//-(2R1)^-1*2q1を求める関数（カメラ2から1への同時座標系の並進成分）。
void trans_inv(float& in_trans_1, float& in_trans_2, float& in_trans_3,
			   float& out_trans_1, float& out_trans_2, float& out_trans_3,
			   float& in_rot_11, float& in_rot_12, float& in_rot_13, 
               float& in_rot_21, float& in_rot_22, float& in_rot_23, 
	           float& in_rot_31, float& in_rot_32, float& in_rot_33)
{
	out_trans_1=-(in_rot_11*in_trans_1+in_rot_12*in_trans_2+in_rot_13*in_trans_3);
	out_trans_2=-(in_rot_21*in_trans_1+in_rot_22*in_trans_2+in_rot_23*in_trans_3);
	out_trans_3=-(in_rot_31*in_trans_1+in_rot_32*in_trans_2+in_rot_33*in_trans_3);
}
#endif