#ifndef COMMON_PARAMETER_H
#define COMMON_PARAMETER_H

#include <stdio.h>
#include <experimental/filesystem> 

using namespace std;
namespace fs = std::experimental::filesystem;

const std::string MODEL_NAME = "kendama";

//フォルダのパス（１つ階層上）。
const std::string PROJECT_PATH = fs::current_path().string() + "/..";    //コレを用いる。
const std::string RESOURCE_PATH = PROJECT_PATH + "/resources";    //コレを用いる。
const std::string MODEL_PATH = PROJECT_PATH + "/resources/objects/" + MODEL_NAME + "/" + MODEL_NAME + ".obj";

//物体の初期位置。
const float OBJ_INITIAL_X = 0.0f;
const float OBJ_INITIAL_Y = 0.0f;
const float OBJ_INITIAL_Z = 900.0f; //bunny 1000

//////////////////////////////////////////////////////////
////////////計算関係のパラメータ//////////////////////////
//////////////////////////////////////////////////////////
//計算の反復回数。
const int ITER_NUMBER = 6;
//計算に用いられるパラメータ。
const float S_PWP_ENERGY = 1.2f;          //pwp項のヘビサイド関数のs.
const float WEIGHT_PWP_ENERGY = 1.0f;     //pwp項の重み.
const float S_TEXTURE_ENERGY = 1.2f;      //texture項のヘビサイド関数のs.
const float WEIGHT_TEXTURE_ENERGY = 0.2f; //texture項の重み.
const float F_HISTOGRAM_PARAM = 0.001f;   //ヒストグラム更新のfパラメータ.
const float B_HISTOGRAM_PARAM = 0.002f;   //ヒストグラム更新のbパラメータ.

constexpr int F_HISTOGRAM_PARAM_CH_POW = 5;
constexpr int F_HISTOGRAM_PARAM_CH_NUM = 8;
//最適化のパラメータ.
const float W_LM = 0.01f;      //レーベンバーグ・マーカート法のwn.
const float LAMBDA_LM = 0.00f;    //レーベンバーグ・マーカート法のλ.
//レベルセット関数のパラメータ。
const char LEVELSET_FORE_NUM = 5 ;
const char LEVELSET_BACK_NUM = 10 ;

//openGLの画角パラメータ（空間の奥行き距離）.
const float zn = 0.001f; //近くのクリッピング平面。
const float zf = 5000.0f; //遠くのクリッピング平面。

////////////////////////////////////////////////////////
///////////カメラの設定/////////////////////////////////
////////////////////////////////////////////////////////
//カメラ関係のパラメータ。
const int CAMERA_IMAGE_WIDTH = 512;     //処理するカメラの幅。
const int CAMERA_IMAGE_HEIGHT = 512;    //処理するカメラの高さ。
const int GL_WINDOW_WIDTH = 512 * 3;    //画面に表示するウィンドウの幅。
const int GL_WINDOW_HEIGHT = 512;       //画面に表示するウィンドウの高さ。
// const int INPUT_CAMERA_WIDTH = 1032;
// const int INPUT_CAMERA_HEIGHT = 772;
const int INPUT_CAMERA_WIDTH = 1280;
const int INPUT_CAMERA_HEIGHT = 1024;

const int LEVEL0_WIDTH = 512;
const int LEVEL0_HEIGHT = 512;
const int LEVEL1_WIDTH = 256;
const int LEVEL1_HEIGHT = 256;
const int LEVEL2_WIDTH = 128;
const int LEVEL2_HEIGHT = 128;

const int FRAME_RATE = 350; //カメラのフレームレート。

const int iter_num_level0 = 1 ;
const int iter_num_level1 = 2 ;
const int iter_num_level2 = 3 ;

enum class ProcessType { Initialize, Buffer, Tracking };  //enum classにすることで名前の衝突を回避できる。

#endif

