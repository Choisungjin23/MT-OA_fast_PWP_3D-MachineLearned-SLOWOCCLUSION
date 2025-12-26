#ifndef CAMERA_LEVEL_DATA_H
#define CAMERA_LEVEL_DATA_H

#include <stdio.h>
#include <m3api/xiApi.h> // xiema camera
#include <glm/glm.hpp> // Glm matrix math
#include <string>
#include <iostream>
#include "../include/CUDA/cuda_kernal_warpper.h"

//パラメータファイルから直接値を参照したいが、現状ではインクルード重複のため参照できない。
#include "../include/Parameter.hpp"
//カメラとレベルを反映させたデータを保持するclass。
//カメラ、レベルごとにそれぞれの変数を定義すると非常に煩雑になると考え、classにまとめている。

//宣言の際の引数：（１）カメラ番号、（２）レベル番号、（３）メモリタイプ（デバイスかホスト）。
class CameraLevelData
{
    private:
        //メソッド。
        void SetUpVariable() ;
        void SetUpDeviceMemory() ;  //必ずSetUpVariableのあとに実行する（変数定義をSetUpVariableで行ってるため）。
        void SetInstrinsicCameraMatrix(float* default_intrinsic) ;
       
        //事前にわかる基本的な情報(プログラム内で不変)。
        int camera_number ;
        int dspl_num ;

    public:
        CameraLevelData(int cam_num, int level_num) ;
        //メソッド。
        void SetUpClassMember(float* default_intrinsic);
        void CleanUpMemory();
        
        int level_number ;
        int width ;
        int height ;
        
        bool flag_initialize ;
        //カメラの行列関係。
        float* h_intrinsic_camera_matrix ;            //camera内部行列のホストメモリ。
        float* h_intrinsic_camera_matrix_inv ;        //camera内部逆行列のホストメモリ。
        float* d_intrinsic_camera_matrix ;            //camera内部行列のデバイスメモリ。
        float* d_intrinsic_camera_matrix_inv ;        //camera内部逆行列のデバイスメモリ。
        float* extrinsic_camera_matrix ;            //カメラ→基準座標系。
        float* extrinsic_camera_matrix_inv ;        //基準座標系→カメラ。
        float* d_extrinsic_camera_matrix ;            //カメラ→基準座標系。
        float* d_extrinsic_camera_matrix_inv ;        //基準座標系→カメラ。
        glm::mat4 gl_instrinsic_matrix;             //openglの内部行列。
        glm::mat4 gl_extrinsic_matrix;             //openglの内部行列。
        //画像関係の変数。
        unsigned char* rgb_image;                   //RGB画像。
        unsigned char* gray_image_current ;                 //グレースケール画像。
        unsigned char* gray_image_before ;                      //グレースケール画像。
        float* depth_image ;                     //デプス画像。
        unsigned char* mask_image ;                      //マスク画像。
        unsigned char* occ_mask_image;                  //occlusion mask image
        char* contour_image ;                   //輪郭（レベルセット）画像。
        //ヒストグラム関係。
        float* histogram_f_notNormalize ;               //正規化前の前景ヒストグラム。
        float* histogram_b_notNormalize ;               //正規化前の背景ヒストグラム。
        float* histogram_f_Normalize ;                  //正規化後の前景ヒストグラム。
        float* histogram_b_Normalize ;                  //正規化後の背景ヒストグラム。
        int* histogramAreas_f_b ;                       //前景と背景の領域面積。
       
};
#endif