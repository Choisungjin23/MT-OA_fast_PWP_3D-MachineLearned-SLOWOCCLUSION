#ifndef PWP3D_H
#define PWP3D_H


//#define DEBUG_OCCL_EDGE_VIEW // canny debug view
//#define DEBUG_COLOR_BASED_OCCL_VIEW // color based fg/bg/occl debug view
//#define DEBUG_OCCL_SEGMENTATION
//#define OCCL_DATASET_MODE
//#define OCCL_DEBUG_LOG// gpu debug log for occlusion detect

#define OCCL_OCC_MASK_LOG // c out for occlusion pixel ignored
#define OCCL_LR_MODEL_USE // use logistic regression model for occlusion edge classification
//#define RECORD_FRAMES //final recording with occlusion status

#include "matplotlib-cpp.hpp"
#include <vector>
#include<chrono>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <iomanip>
#include <opencv2/ximgproc.hpp> // Structured Edge
#include <opencv2/highgui.hpp> // Im show
#include <math/twist_exp.h>
#include <Udp/Udp_Engine.h> // udp
#include <opencv2/opencv.hpp> // opencv
#include <opengl/glfw_window.h> // glfw3 warpper
#include <opengl/mesh.h> // OpenGL Engine, mesh-base class
#include <opengl/model.h> // OpenGL Engine, draw 3D model
#include <opengl/shader.h> // OpenGL Engine, shader maneger
#include <opengl/texture2D.h> // OpenGL Engine, texture manager
#include <opengl/mesh_quad.h> // OpenGL Engine, draw screen quad
#include <opengl/mesh_axis.h> // OpenGL Engine, draw axis
#include <opengl/target_camera.h> // OpenGL Engine, target camera
#include <math.h>
#include <omp.h>
#include <thread>
#include <iostream>
#include <fstream>
#include <time.h>
#include <experimental/filesystem> 

#include <glm/glm.hpp> // Glm matrix math

#include <m3api/xiApi.h> // xiema camera

#include <CUDA/cuda_kernal_warpper.h> // cuda kernal warpper

#include <cuda.h>	// cuda opengl interop
#include <cuda_runtime.h> // cuda runtime
#include <cuda_gl_interop.h> // cuda opengl interop
//#include <NVX/nvxcu.h> // visionworks-nvx api
//#include <cuda_visionworks_type.h> // cuda-visionworks type conventer

//#include "struct_thread.h"
#include"trans_cameramat.h"
#include"MatrixSetup.h"
#include"mat_calc.h"
#include "../include/FrameBufferMain.hpp"
#include "../include/FrameBuffer.hpp"
#include "../include/XimeaData.hpp"
#include "../include/CameraLevelData.hpp"
#include "../include/JacobianLevel.hpp"
#include "../include/CameraData.hpp"
#include "../include/Parameter.hpp"
#include "../include/IOFile.hpp"
#include <cmath>  // std::exp

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}
#endif

namespace fs = std::experimental::filesystem;


//machine learning dataset related

struct EdgeFeatureSample {
    // 1) cut edge 관련
    float f_penetration;    // 경계에서 얼마나 깊이 안쪽으로 들어왔는지 (px)
    float f_edge_len_norm;  // edge 길이 / 객체 외곽 길이

    // 2) 두 영역의 면적/형상
    float f_region_area_A;  // regionA 픽셀 수
    float f_region_area_B;  // regionB 픽셀 수
    float f_area_ratio;     // min/ max 면적 비
    float f_aspect_A;       // regionA bounding box aspect ratio
    float f_aspect_B;       // regionB bounding box aspect ratio

    // 3) DT 기반 "far edge" 비율
    float f_far_ratio_A;    // ratioA
    float f_far_ratio_B;    // ratioB
    float f_far_diff;       // ratioA - ratioB

    // 4) 나중을 위한 color feature 자리 (지금은 0으로 채워도 됨)
    float f_color_bad_A;    // occlusion 후보 비율 (regionA)
    float f_color_bad_B;    // occlusion 후보 비율 (regionB)
    float f_color_diff;     // f_color_bad_A - f_color_bad_B
};  




// Logistic Regression model related sturcture
struct LRModel {
    std::vector<float> mean;   // size=13
    std::vector<float> stdv;   // size=13
    std::vector<float> coef;   // size=13
    float intercept = 0.0f;

    bool valid() const {
        return mean.size()==13 && stdv.size()==13 && coef.size()==13;
    }

    static inline float sigmoid(float x){
        if (x > 60.0f) x = 60.0f;
        if (x < -60.0f) x = -60.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }

    static inline void ToVec13(const EdgeFeatureSample& f, float x[13]) {
        x[0]=f.f_penetration;
        x[1]=f.f_edge_len_norm;
        x[2]=f.f_region_area_A;
        x[3]=f.f_region_area_B;
        x[4]=f.f_area_ratio;
        x[5]=f.f_aspect_A;
        x[6]=f.f_aspect_B;
        x[7]=f.f_far_ratio_A;
        x[8]=f.f_far_ratio_B;
        x[9]=f.f_far_diff;
        x[10]=f.f_color_bad_A;
        x[11]=f.f_color_bad_B;
        x[12]=f.f_color_diff;
    }

    inline float predict_proba(const EdgeFeatureSample& f) const {
        if (!valid()) return 0.0f;
        float x[13]; ToVec13(f, x);

        float s = intercept;
        for(int i=0;i<13;i++){
            float z = (stdv[i] > 1e-9f) ? (x[i] - mean[i]) / stdv[i] : 0.0f;
            s += coef[i] * z;
        }
        return sigmoid(s);
    }
};

struct OcclCandidateEdgeInfo {
    int lbl = -1;
    double span = 0.0;
    int edge_px = 0;
    float proba = 0.0f;

    cv::Mat edge_mask;
    cv::Mat regionA;
    cv::Mat regionB;
    cv::Mat occ_mask;
    EdgeFeatureSample feat{};
};



#ifdef OCCL_LR_MODEL_USE
inline void LoadLRModel_Hardcoded(LRModel& m)
{
    m.mean = {
        2.457787361816599f,
        0.32720243942479876f,
        4166.682072307119f,
        383.3868803578084f,
        0.11745096825945911f,
        0.6296356580415592f,
        0.7809372606478628f,
        0.40650738171463885f,
        0.2348093638634653f,
        0.17169802570862205f,
        0.2950656222269089f,
        0.1898305652412491f,
        0.10523505175212829f
    };

    m.stdv = {
        1.8158498741311202f,
        0.1183976474440197f,
        754.9568620218356f,
        505.154114351686f,
        0.1871838535071994f,
        0.14314484967803948f,
        0.7856613329872778f,
        0.13695428957213132f,
        0.27558228493717657f,
        0.2727019746636472f,
        0.3557132430151423f,
        0.129228395691404f,
        0.40076207248310175f
    };

    m.coef = {
        0.10986434781986877f,
        0.3031958577040242f,
        -0.8828971128091394f,
        3.071423087446483f,
        -0.7637460792639913f,
        0.047527801654911876f,
        -0.4872305646210732f,
        -1.6204546583204082f,
        0.07338292472163302f,
        -0.8879589404338121f,
        2.651189715474152f,
        2.00485333323287f,
        1.706680990901475f
    };

    m.intercept = -0.35715753409738277f;

    std::cout << "[OCCL_LR] model loaded. valid=" << m.valid()
              << " intercept=" << m.intercept << std::endl;
}
#endif








class pwp3d:public glfw3_window{
	// enum image_property{ WIDTH = 512, HEIGHT = 512};
public:
	pwp3d();
	~pwp3d(){}
	
	void Initilize() override;
	void RunMainLoop() override;
	void Destory_all() override;
	
	void processInput_impl(GLFWwindow* window) override;
	
private:
   //処理画像を取得する関数。
	void ProcessingImageGet();	
	void RGBImageGet(unsigned char* raw_image, CameraLevelData& level0, CameraLevelData& level1, CameraLevelData& level2, CameraData& cam_data);
	void CurrentGrayImageGet(CameraLevelData& level0, CameraLevelData& level1, CameraLevelData& level2);
	void PreGrayImageGet(CameraLevelData& level0, CameraLevelData& level1, CameraLevelData& level2);
	//処理を行うレベルを取得する関数。
	int ProcessLevelNumber(int iter_num) ;		
	//処理タイプ①：追跡の初期化。
	void InitializeProcess();					
	//処理タイプ②：物体の投影。
	void BufferProcess(Model& model, int level_num);	//バッファを行う関数。
	void BufferFunction(Model& model, FrameBuffer fbo_level, CameraData& cam_num, CameraLevelData& cam_level_num);
	//処理タイプ③：物体の追跡。
	void TrackingProcess(Model& model, int level_num);	//追跡を行う関数。
	void JacobianCalculation(CameraData& cam_1, CameraLevelData& cam1_level, JacobianLevel& j_level);
	//推定結果を表示する関数。
	void DisplayImage();
	// occlusion edge detect function visualization
	static void CannyDetectOcclusion(const cv::Mat& mask_render_cpu, const cv::Mat& real_edge_cpu);
	
    void ColorConsistencyRefCPU(const cv::Mat& rgb_cpu,const cv::Mat& mask_cpu,const std::vector<float>& hist_ref,int bin_per_ch,float thresh_pf,cv::Mat& vis_out);
	void ColorConsistencyRefGPU(const cv::Mat& rgb_cpu,const cv::Mat& mask_cpu,const std::vector<float>& hist_ref,int bin_per_ch,float thresh_pf,cv::Mat& vis_out);
	void DistanceTransformBandGPU(const cv::Mat& mask_render_cpu,const cv::Mat& edge_cpu,cv::Mat& dist_map_out);
	void DebugOcclusionDump(const cv::Mat& frame_cpu,const cv::Mat& mask_render_cpu,const cv::Mat& edge_cpu,const std::vector<float>& fg_hist_ref,int bins_per_ch,float color_thresh_pf,const cv::Mat& occ_mask,const cv::Mat& debug_vis,float best_p,bool ok,int frame_id = -1,const char* out_dir = "occ_debug",bool show = true,bool save = false);
    bool OcclusionEdgeSegmentation(const cv::Mat& mask_render_cpu,
	const cv::Mat& edge_cpu,cv::Mat& occ_region_mask,cv::Mat& debug_vis,EdgeFeatureSample* out_feat = nullptr);
	bool OcclCandidateEdge(const cv::Mat& rgb_cpu,const cv::Mat& mask_render_cpu,const cv::Mat& edge_cpu,const std::vector<float>& fg_hist_ref,int bins_per_ch,float color_thresh_pf,const LRModel& lr_model,float lr_threshold,cv::Mat& occ_region_mask_out,cv::Mat& debug_vis_out,float* out_best_p = nullptr);
    
    bool isTerminate ;	//ループを終了するフラグ。
	
	//画像を保存する変数。
	void SaveImage(unsigned char* save_image, string image_name, int image_size, int number);
	
	// mat4 for object
	glm::mat4 ObjectPose;	//推定姿勢。
	glm::mat4 pose_simulation;			//シミュレーションデータの姿勢。
	glm::mat4 pose_update;
	
	float* d_jacobian_hessian ;
	float* h_jacobian_hessian ; // result from gpu memory
	cv::Mat hessian ;
	cv::Mat jacobin_vector ;
	cv::Mat twist ;
	float* hessian_ptr ;
	float* jacobin_vector_ptr ;
	float* twist_ptr ;

	//追加機能、コレがなくてもトラッキング自体には支障なし。
	void udpsend_thread();		//UDP通信
	float result_send_1[12];
	float result_send_2[12];
	void AutoTracking(double current_time);	//自動で追跡を開始する機能。


	// mask history variable for occlusion edge(previous mask for occlusion edge) debug
	
	cv::Mat prev_mask_level1;      // stored mask for level1 (approx N frames ago)
    bool has_prev_mask_level1 = false;
    int  frame_counter_for_mask = 0;
    int  mask_update_interval   = 1;   

	//#define DEBUG_OCCL_EDGE_VIEW
	std::vector<float> fg_hist_ref_level1;
    bool has_fg_hist_ref_level1 = false;
    	unsigned char* d_color_consistency_rgb = nullptr;
	unsigned char* d_color_consistency_mask = nullptr;
	unsigned char* d_color_consistency_vis = nullptr;
	float* d_color_consistency_hist = nullptr;
	size_t color_consistency_rgb_bytes = 0;
	size_t color_consistency_mask_bytes = 0;
	size_t color_consistency_vis_bytes = 0;
	size_t color_consistency_hist_bytes = 0;
	int color_consistency_width = 0;
	int color_consistency_height = 0;
	int color_consistency_bins_per_ch = 0;
	unsigned char* d_dt_mask = nullptr;
	unsigned char* d_dt_edge = nullptr;
	unsigned char* d_dt_band = nullptr;
	unsigned char* d_dt_edge_band = nullptr;
	float* d_dt_map = nullptr;
	int* d_dt_pos_x = nullptr;
	int* d_dt_pos_y = nullptr;
	float* d_dt_step1 = nullptr;
	int* d_dt_pos_y_step1 = nullptr;
	float* d_dt_z = nullptr;
	int* d_dt_v = nullptr;
	size_t dt_u8_bytes = 0;
	size_t dt_f32_bytes = 0;
	size_t dt_i32_bytes = 0;

	//dataset for machine learning

    // ===== [NEW] Occlusion dataset logging members =====
    std::ofstream occl_csv_;   // CSV 파일 핸들
    int occl_sample_id = 0;    // 0,1,2,3,...

    void InitOcclDatasetLogging();                          // CSV/폴더 초기화
    void LogEdgeSample(const EdgeFeatureSample& f,
                       int sample_id,
                       int label);                          // 1 sample 기록
                       
     #ifdef OCCL_LR_MODEL_USE                  
    bool occl_ml_done_this_frame_ = false;
    LRModel occl_lr_;
	#endif

	#ifdef RECORD_FRAMES
	struct RecordItem {
		cv::Mat rgb;
		cv::Mat mask;
		cv::Mat full_mask;
		int frame_id = 0;
		double t_glfw = 0.0;
		float ratio = 0.0f;
		int is_occluded = 0;
		int level = -1;
	};

	std::thread record_thread_;
	std::mutex record_mutex_;
	std::condition_variable record_cv_;
	std::deque<RecordItem> record_queue_;
	std::atomic<bool> record_thread_running_{false};
	std::ofstream record_csv_;
	fs::path record_root_dir_;
	int record_frame_id_ = 0;

	void StartRecordThread();
	void StopRecordThread();
	void RecordThreadMain();
	void EnqueueRecordFrame(const cv::Mat& rgb,
	                        const cv::Mat& mask,
	                        const cv::Mat& full_mask,
	                        double t_glfw,
	                        float ratio,
	                        int is_occluded,
	                        int level);
	void Recordframe(const cv::Mat& rgb,
	                 const cv::Mat& mask,
	                 const cv::Mat& full_mask,
	                 double t_glfw,
	                 float ratio,
	                 int is_occluded,
	                 int level);
	#endif



	
	ProcessType processType ;		//処理の種類（初期化、バッファ、追跡）を保持するenum型変数。
	
	//物体投影を行うクラス。
	FrameBufferMain fbo_buffer ;	
	FrameBuffer fb_cam1_level0 ;	
	FrameBuffer fb_cam1_level1 ;
	FrameBuffer fb_cam1_level2 ;
	//ximeaのカメラから画像を取得するクラス（カメラごと独立していないのが課題）。
	XimeaData xicam ;
	//カメラのデータを保持するクラス。
	CameraData cam1 ;
	//カメラとレベルのデータを保持するクラス。
	CameraLevelData cam1_level0;
	CameraLevelData cam1_level1;
	CameraLevelData cam1_level2;
	//レベルごとの最適化の変数を保持するクラス。
	JacobianLevel j_level0;
	JacobianLevel j_level1;
	JacobianLevel j_level2;

	//データをファイルに書き込むクラス。
	IOFile ofs ;
};
pwp3d::pwp3d():
	ObjectPose(1.0f), pose_simulation(1.0f), pose_update(1.0),
	fb_cam1_level0(0), fb_cam1_level1(1), fb_cam1_level2(2), 
	cam1(1), 
	cam1_level0(1, 0), cam1_level1(1, 1), cam1_level2(1, 2),
	j_level0(0), j_level1(1), j_level2(2)
{
	isTerminate = 0 ;

	result_send_1[12] = {0.0f};
	result_send_2[12] = {0.0f};

	h_jacobian_hessian = new float[27];
	d_jacobian_hessian = nullptr;
	hessian = cv::Mat::zeros(6, 6, CV_32FC1);
	jacobin_vector = cv::Mat::zeros(6, 1, CV_32FC1);
	twist = cv::Mat::zeros(6, 1, CV_32FC1);
	
	#if defined(DEBUG_COLOR_BASED_OCCL_VIEW)|| defined(OCCL_DATASET_MODE)
    has_fg_hist_ref_level1 = false;
    fg_hist_ref_level1.clear();
	#endif

	#ifdef OCCL_DATASET_MODE
    occl_sample_id = 0;
	#endif
	
}


//////////////////////////////////////////////////////////////////////////////////////////
//変数の初期化を行う関数。
void pwp3d::Initilize(){
	fbo_buffer.Initialize();
	fb_cam1_level0.FrameBufferStartUp(cam1.gl_extrinsic_matrix);
	fb_cam1_level1.FrameBufferStartUp(cam1.gl_extrinsic_matrix);
	fb_cam1_level2.FrameBufferStartUp(cam1.gl_extrinsic_matrix);
	
	cam1.SetupClassVariable();
	
	cam1_level0.SetUpClassMember(cam1.intrinsic_matrix);
	cam1_level1.SetUpClassMember(cam1.intrinsic_matrix);
	cam1_level2.SetUpClassMember(cam1.intrinsic_matrix);
	
	j_level0.SetUpClassMember();
	j_level1.SetUpClassMember();
	j_level2.SetUpClassMember();

	init_device_memory(d_jacobian_hessian, 27 * 4);
	
	processType = ProcessType::Initialize ;
	InitializeProcess();
	
	hessian_ptr = hessian.ptr<float>(0);
	jacobin_vector_ptr = jacobin_vector.ptr<float>(0);
	twist_ptr = twist.ptr<float>(0);

	#ifdef OCCL_DATASET_MODE
    	InitOcclDatasetLogging();
    #endif
    #ifdef OCCL_LR_MODEL_USE
    LoadLRModel_Hardcoded(occl_lr_);
    #endif

	#ifdef RECORD_FRAMES
	StartRecordThread();
	#endif

}

//////////////////////////////////////////////////////////////////////////////////////////
//PWP3Dの主要な処理の関数
//概要：取得画像から物体の姿勢推定を行い、推定結果を画像で表示する。
//////////////////////////////////////////////////////////////////////////////////////////
void pwp3d::RunMainLoop(){

	Model model_data(MODEL_PATH);	//対象物体モデルのobjファイルの読み込み。
	xicam.XimeaCamSet();			//ximeaカメラのセットアップ。

	while(!isTerminate){
		processInput(window);
	
		auto start_time = glfwGetTime();
		ProcessingImageGet();

        bool did_tracking_this_frame = false;
        double track_t0 = 0.0;

		for (int iter = 0; iter!= ITER_NUMBER; iter++){
			int process_level = ProcessLevelNumber(iter) ;	//処理するレベル。
			
			switch (processType)	//ボタンの押下状態に応じて処理を変更する。
			{
				case ProcessType::Initialize:
					InitializeProcess() ;
					break ;
				case ProcessType::Buffer:		//物体バッファのみを行う関数（Bボタン押下）。
					BufferProcess(model_data, process_level);
					break;
				case ProcessType::Tracking:		//物体追跡を行う関数（Pボタン押下）。

					if(!did_tracking_this_frame){
                        did_tracking_this_frame = true;
                        track_t0 = glfwGetTime(); 
                    }
                    TrackingProcess(model_data, process_level);
                    break;
				default:
					break;
			}
			if(5==iter) ofs.InputPoseData(ObjectPose);		
		}
        
        if(did_tracking_this_frame){
            // OpenGL과 CUDA 작업이 완전히 끝날 때까지 대기 (이게 없으면 부정확함)
            glFinish();
            CUDA_CHECK(cudaDeviceSynchronize());

            double track_t1 = glfwGetTime();
            double dt_ms = (track_t1 - track_t0) * 1000.0; // 밀리초 단위

            // 보기 편하게 20프레임마다 평균 Hz 출력
            static double acc_ms = 0.0;
            static int acc_n = 0;
            acc_ms += dt_ms;
            acc_n++;

            const int PRINT_EVERY = 20;
            if(acc_n >= PRINT_EVERY){
                double avg_ms = acc_ms / acc_n;
                double hz = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;
                
                // 터미널에 출력 (이 값을 논문에 사용)
                std::cout << "[Proposed Method Speed] avg: " << avg_ms 
                          << " ms, freq: " << hz << " Hz" << std::endl;
                
                acc_ms = 0.0;
                acc_n = 0;
            }
        }
		DisplayImage();
        auto currentTime = glfwGetTime();



		
		#if defined(DEBUG_OCCL_EDGE_VIEW) || defined(DEBUG_OCCL_SEGMENTATION)
    // count frames
    	frame_counter_for_mask++;

    // only update prev_mask every N frames
   		 if (frame_counter_for_mask >= mask_update_interval) {
        	frame_counter_for_mask = 0;  // reset

        	cv::Mat current_mask(256, 256, CV_8UC1);
        	copy_to_host_memory(current_mask.data, cam1_level1.mask_image, 256 * 256);

        	current_mask.copyTo(prev_mask_level1);
        	has_prev_mask_level1 = true;
    	}
		#endif


		AutoTracking(currentTime) ;

		glfwSwapBuffers(window);  
		glfwPollEvents();   
	}
	std::cout<<" Break the main loop. "<<std::endl;
	xicam.XimeaClose();
}
//////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////

//キーボード入力。
void pwp3d::processInput_impl(GLFWwindow* window){
	if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS){
        isTerminate = 1 ;
        glfwSetWindowShouldClose(window, true);
	}
        
    if (glfwGetKey(window, GLFW_KEY_F1) == GLFW_PRESS){
		// check if FULLSCREEN MODE
		if (glfwGetWindowMonitor( window ) == nullptr){					
			// backup windwo position and window size
			glfwGetWindowPos( window, &pre_window_pos[0], &pre_window_pos[1] );
			glfwGetWindowSize( window, &pre_window_size[0], &pre_window_size[1] );
        
			// get reolution of monitor
			const GLFWvidmode * mode = glfwGetVideoMode(glfwGetPrimaryMonitor());
        
			// swithc to full screen
			glfwSetWindowMonitor( window, glfwGetPrimaryMonitor(), 0, 0, mode->width, mode->height, 0 );
		}
	}
	
	if (glfwGetKey(window, GLFW_KEY_F2) == GLFW_PRESS){
		glfwSetWindowMonitor( window, nullptr,  pre_window_pos[0], pre_window_pos[1], pre_window_size[0], pre_window_size[1], 0 );
	}
	
	if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS){
		processType = ProcessType::Initialize ;
	}
	
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_H) == GLFW_PRESS){
	   
	}
	
	//色補正のために、白色を捉えて、RGB値を取得
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){
		
	}
	
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS){
		// save img
		static int num = 1;
		if (num % 10 == 0){
			SaveImage(cam1_level1.rgb_image, "img_rgb_1_", 256, num) ;
			SaveImage(cam1_level2.rgb_image, "img_rgb_2_", 128, num) ;
		}
		num++;
	}
	
	if (glfwGetKey(window, GLFW_KEY_N) == GLFW_PRESS){

	}
	
	if (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS){
		
	}
	
	if (glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_B) == GLFW_PRESS){
		processType = ProcessType::Buffer ;
	}
	
	if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
	}
	
	if (glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS){
		processType = ProcessType::Tracking ;
	}
        //glfwSetWindowShouldClose(window, true);
	//std::cout<<"test input call back success"<<std::endl;
}

//////////////////////////////////////////////////////////////////////////////////////////
//便利機能関数。
//////////////////////////////////////////////////////////////////////////////////////////
//デバイスメモリの画像を保存する関数。
//注意：unsigned charと異なる画像を保存したい場合は、１つ目の引数の型を変更する必要がある。
void pwp3d::SaveImage(unsigned char* save_image, string image_name, int image_size, int number)
{
	cv::Mat cv_img(image_size, image_size, CV_8UC1);
	auto ptr_img = cv_img.ptr<unsigned char>(0);
	copy_to_host_memory(ptr_img, save_image, image_size*image_size);
	//cv::imwrite(image_name + std::to_string(number) + ".jpg", cv_img);
}
//UDP通信の関数。
void pwp3d::udpsend_thread() {
	while(!isTerminate){
		// sending result to matlab use Udp
		result_send_1[0] = ObjectPose[0][0];
		result_send_1[1] = ObjectPose[0][1];
		result_send_1[2] = ObjectPose[0][2];
			
		result_send_1[3] = ObjectPose[1][0];
		result_send_1[4] = ObjectPose[1][1];
		result_send_1[5] = ObjectPose[1][2];
			
		result_send_1[6] = ObjectPose[2][0];
		result_send_1[7] = ObjectPose[2][1];
		result_send_1[8] = ObjectPose[2][2];
		
		result_send_1[9] = ObjectPose[3][0];
		result_send_1[10] = ObjectPose[3][1];
		result_send_1[11] = ObjectPose[3][2];
		
		// Use a modifiable char array for the IP address
		char ip_addr[] = "10.1.192.168";
		Udp_Engine::Get_handle().Send_to(result_send_1, 12, ip_addr, 9989);
		Udp_Engine::Get_handle().Send_to(result_send_2, 12, ip_addr, 9989);
		usleep(2000);
	}
}
//一定時間をすぎると自動で追跡を行う関数。基本はキーボードで入力を行い処理を切り替えるが、一人で実験するのに不便なため自動で行えるものを作った。
void pwp3d::AutoTracking(double current_time)
{
	static int track_num = 1 ;
	if(current_time >= track_num * 20) processType = ProcessType::Buffer ;			//物体を投影する。
	if(current_time >= track_num * 20 + 10) processType = ProcessType::Tracking ;	//物体を追跡する。
	if(current_time >= track_num * 20 + 20) {						//物体追跡を終了する（各種初期化も同時に行う）。
		processType = ProcessType::Initialize ;
		track_num ++;	//トラッキングを行った回数。時間で自動に初期化する関数を使うときに利用する。
	}
	//cout<<"track_num:"<<track_num<<endl;
}

//////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////
//画像生成系の関数。
void pwp3d::ProcessingImageGet()
{
	xicam.XimeaGetImage();
	j_level0.flag_new_frame = true;
	j_level1.flag_new_frame = true;
	j_level2.flag_new_frame = true;
	#ifdef OCCL_LR_MODEL_USE
	occl_ml_done_this_frame_ = false;
	#endif
	PreGrayImageGet(cam1_level0, cam1_level1, cam1_level2) ;
	RGBImageGet(xicam.raw_image_get_1, cam1_level0, cam1_level1, cam1_level2, cam1);
	CurrentGrayImageGet(cam1_level0, cam1_level1, cam1_level2) ;
}
//RAW画像からRGB画像を生成している。
void pwp3d::RGBImageGet(unsigned char* raw_image, CameraLevelData& level0, CameraLevelData& level1, CameraLevelData& level2, CameraData& cam_data)
{

	const int crop_x = (INPUT_CAMERA_WIDTH - CAMERA_IMAGE_WIDTH) / 2;
    const int crop_y = (INPUT_CAMERA_HEIGHT - CAMERA_IMAGE_HEIGHT) / 2;
	
	copy_to_device_memory(cam_data.raw_image, raw_image, INPUT_CAMERA_WIDTH * INPUT_CAMERA_HEIGHT);
	h_RawToRGB(level0.rgb_image, cam_data.raw_image, INPUT_CAMERA_WIDTH, INPUT_CAMERA_HEIGHT, crop_x, crop_y, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, 2.0);
	h_DownSampling(level2.rgb_image, level0.rgb_image, 512, 512, 128, 128, 2); 
	h_DownSampling(level1.rgb_image, level0.rgb_image, 512, 512, 256, 256, 1); 
	
}
//RGB画像からグレースケール画像を取得。
void pwp3d::CurrentGrayImageGet(CameraLevelData& level0, CameraLevelData& level1, CameraLevelData& level2)
{
	h_RGBToGray(level0.gray_image_current, level0.rgb_image,512,512, 0);
	h_RGBToGray(level1.gray_image_current, level1.rgb_image,256,256, 1);
	h_RGBToGray(level2.gray_image_current, level2.rgb_image,128,128, 2);
}
//前のグレースケール画像を現在に代入。
void pwp3d::PreGrayImageGet(CameraLevelData& level0, CameraLevelData& level1, CameraLevelData& level2)
{
	cudaMemcpy(level0.gray_image_before, level0.gray_image_current, LEVEL0_HEIGHT*LEVEL0_WIDTH, cudaMemcpyDeviceToDevice);
	cudaMemcpy(level1.gray_image_before, level1.gray_image_current, LEVEL1_HEIGHT*LEVEL1_WIDTH, cudaMemcpyDeviceToDevice);
	cudaMemcpy(level2.gray_image_before, level2.gray_image_current, LEVEL2_HEIGHT*LEVEL2_WIDTH, cudaMemcpyDeviceToDevice);
}
//////////////////////////////////////////////////////////////////////////////////////////
//最適化計算に利用する関数
//////////////////////////////////////////////////////////////////////////////////////////
//反復回数に応じてループで処理するレベルを返す。
int pwp3d::ProcessLevelNumber(int iter_num)
{
    int level = 0;

    if(iter_num < iter_num_level2) return 2;
    else if(iter_num < iter_num_level2 + iter_num_level1) return 1;
    else return 0;
}
//////////////////////////////////////////////////////////////////////////////////////////
//処理タイプ①：追跡の初期化。
//Rボタンを押すことで実行される。
void pwp3d::InitializeProcess()
{
	//姿勢の初期化。
	ObjectPose = glm::mat4(1.0f);
	ObjectPose = glm::translate(ObjectPose, glm::vec3(OBJ_INITIAL_X, OBJ_INITIAL_Y, OBJ_INITIAL_Z));; // driller
	ObjectPose = glm::rotate(ObjectPose, float(M_PI) ,  glm::vec3( 0, 0, 1 ));; // driller
    //ObjectPose = glm::rotate(ObjectPose, glm::radians(90.0f), glm::vec3(1, 0, 0)); //bird (90 1,0,0) bunny(180 010),
	cam1_level0.flag_initialize = 0;
	cam1_level1.flag_initialize = 0;
	cam1_level2.flag_initialize = 0;
}
//////////////////////////////////////////////////////////////////////////////////////////
//処理タイプ②：物体の投影。画像に物体モデルが投影される。
//Bボタンを押すことで実行される。
void pwp3d::BufferProcess(Model& model, int level_num)
{	
	if(level_num == 2)
	{
		BufferFunction(model, fb_cam1_level2, cam1, cam1_level2);
	}
	else if(level_num == 1)
	{
		BufferFunction(model, fb_cam1_level1, cam1, cam1_level1);
	}
	else
	{
		BufferFunction(model, fb_cam1_level0, cam1, cam1_level0);
	}
}
void pwp3d::BufferFunction(Model& model, FrameBuffer fbo_level, CameraData& cam_num, CameraLevelData& cam_level_num)
{
	fbo_level.FrameBufferRun(cam_level_num.depth_image, ObjectPose, cam_num.gl_extrinsic_matrix, cam_level_num.gl_instrinsic_matrix, model) ;
	h_MaskImageGet(cam_level_num.mask_image, cam_level_num.depth_image, cam_level_num.width, cam_level_num.height, 10, cam_level_num.level_number); //threshold=10
	h_ContourImageGet(cam_level_num.contour_image, cam_level_num.mask_image, cam_level_num.width, cam_level_num.height, cam_level_num.level_number); //extract contour (2 value (0,255))
}



// rgb_cpu : CV_8UC3 (cam1_level1.rgb_image를 CPU로 가져온 것)
// mask_cpu: CV_8UC1 (mask_image를 CPU로 가져온 것)
// hist_ref: "last_good frame"의 전경 히스토그램 (Normalize 된 값들)
// bin_per_ch: 채널당 bin 수 (예: 32 or 64)
// thresh_pf: pf_ref가 이 값보다 작으면 "이상한 색"으로 본다
// vis_out : CV_8UC3 출력 (디버그용)
//
// 색 분류:
//   - mask==0          → (128,128,128) 회색
//   - mask>0 & pf_ref≥T → (255,255,255) 하양 (원래 물체 색과 비슷)
//   - mask>0 & pf_ref<T → (0,0,255) 빨강 (원래 물체 색과 달라 → occlusion 후보)


void pwp3d::CannyDetectOcclusion(const cv::Mat& mask_render_cpu, const cv::Mat& real_edge_cpu) {
    // 1. contour
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_render_cpu, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty()) return;

    // 가장 큰 contour 선택
    size_t max_idx = 0;
    double max_area = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
        double a = cv::contourArea(contours[i]);
        if (a > max_area) { max_area = a; max_idx = i; }
    }
    const std::vector<cv::Point>& object_contour = contours[max_idx];

    // 2. 실루엣 주변 band 만들기 (morphological gradient 이용)
    cv::Mat band;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7,7)); //band size 5*5
    cv::morphologyEx(mask_render_cpu, band, cv::MORPH_GRADIENT, kernel);
    // band: 윤곽 주변에서만 255, 나머지 0

    // 3. band 안에서만 edge 사용
    cv::Mat edge_band = cv::Mat::zeros(real_edge_cpu.size(), real_edge_cpu.type());
    real_edge_cpu.copyTo(edge_band, band);

    // 4. DT 계산: edge_band 기준
    cv::Mat edge_inv, dist_map;
    cv::threshold(edge_band, edge_inv, 0, 255, cv::THRESH_BINARY_INV);
    cv::distanceTransform(edge_inv, dist_map, cv::DIST_L2, 3);

    // 5. 시각화
    cv::Mat debug_vis;
    cv::cvtColor(real_edge_cpu, debug_vis, cv::COLOR_GRAY2BGR);

    float c1 = 7.0f;

    for (const auto& pt : object_contour) {
        if ((unsigned)pt.x >= (unsigned)dist_map.cols ||
            (unsigned)pt.y >= (unsigned)dist_map.rows) continue;

        float d = dist_map.at<float>(pt);

        if (d <= c1) {
            cv::circle(debug_vis, pt, 1, cv::Scalar(0,255,0), -1);
        } else {
            cv::circle(debug_vis, pt, 1, cv::Scalar(0,0,255), -1);
        }
    }

    //cv::imshow("Canny Occlusion Check", debug_vis);
    //cv::waitKey(1);
}
 
inline void pwp3d::ColorConsistencyRefCPU(
    const cv::Mat& rgb_cpu, //cpu color image
    const cv::Mat& mask_cpu, //cpu mask image
    const std::vector<float>& hist_ref,//forground color hitogram first taken for comparison

    int bin_per_ch,      //채널당 bin 수
    float thresh_pf, //forward probability threshold (이 값보다 작으면 이상 색으로 간주)
    cv::Mat& vis_out)//output visualization image
{//입력 검증
    CV_Assert(rgb_cpu.type()  == CV_8UC3);
    CV_Assert(mask_cpu.type() == CV_8UC1);
    CV_Assert(rgb_cpu.size()  == mask_cpu.size());
//get image size
    const int H = rgb_cpu.rows;
    const int W = rgb_cpu.cols;
    vis_out = cv::Mat(H, W, CV_8UC3, cv::Scalar(128,128,128)); // 기본 회색 make all pixel gray
    const int tmp = 256 / bin_per_ch;   //256 / 32 = 8 , scaleling factor
//loop for all pixels
    for (int y = 0; y < H; ++y) {
        const unsigned char* mask_row = mask_cpu.ptr<unsigned char>(y);
        const cv::Vec3b* rgb_row      = rgb_cpu.ptr<cv::Vec3b>(y);
        cv::Vec3b* vis_row            = vis_out.ptr<cv::Vec3b>(y);

        for (int x = 0; x < W; ++x) {
            if (mask_row[x] == 0) {
                // 마스크 밖은 그냥 회색
                continue;
            }

            // ⚠ 중요: cam1_level1.rgb_image는 R,G,B 순서로 메모리에 들어가 있음
            // histogram::add_point도 rgb_image[idx_rgb], idx+1, idx+2 를 R,G,B 로 사용
            // cv::Mat 에서는 그냥 [0],[1],[2] 그대로 R,G,B 로 쓰면 됨.
            cv::Vec3b pix = rgb_row[x];
            int r = pix[0];
            int g = pix[1];
            int b = pix[2];

            int r_ = r / tmp;
            int g_ = g / tmp;
            int b_ = b / tmp;

            if ((unsigned)r_ >= (unsigned)bin_per_ch ||
                (unsigned)g_ >= (unsigned)bin_per_ch ||
                (unsigned)b_ >= (unsigned)bin_per_ch) {
                // 범위 밖 → 이상 값 취급: 빨간색
                vis_row[x] = cv::Vec3b(0,0,255);
                continue;
            }

            int idx = (r_ + g_ * bin_per_ch) * bin_per_ch + b_;
            if ((unsigned)idx >= (unsigned)hist_ref.size()) {
                vis_row[x] = cv::Vec3b(0,0,255);
                continue;
            }

            float pf_ref = hist_ref[idx];  // "좋았던 프레임"에서의 P(color|F)

            if (pf_ref >= thresh_pf) {
                vis_row[x] = cv::Vec3b(255,255,255); // 흰색 = 물체 색과 비슷
            } else {
                vis_row[x] = cv::Vec3b(0,0,255);     // 빨강 = 물체 색과 다름 → occlusion 후보
            }
        }
    }
}

inline void pwp3d::ColorConsistencyRefGPU(
    const cv::Mat& rgb_cpu, //cpu color image
    const cv::Mat& mask_cpu, //cpu mask image
    const std::vector<float>& hist_ref,//forground color hitogram first taken for comparison
    int bin_per_ch,      //채널당 bin 수
    float thresh_pf, //forward probability threshold (이 값보다 작으면 이상 색으로 간주)
    cv::Mat& vis_out)//output visualization image
{
    CV_Assert(rgb_cpu.type()  == CV_8UC3);
    CV_Assert(mask_cpu.type() == CV_8UC1);
    CV_Assert(rgb_cpu.size()  == mask_cpu.size());

    const int H = rgb_cpu.rows;
    const int W = rgb_cpu.cols;
    vis_out = cv::Mat(H, W, CV_8UC3);

    if (hist_ref.empty()) {
        vis_out.setTo(cv::Scalar(128, 128, 128));
        return;
    }

    const size_t rgb_bytes = static_cast<size_t>(H) * W * 3;
    const size_t mask_bytes = static_cast<size_t>(H) * W;
    const size_t vis_bytes = rgb_bytes;
    const size_t hist_bytes = hist_ref.size() * sizeof(float);

    if (d_color_consistency_rgb == nullptr || rgb_bytes > color_consistency_rgb_bytes) {
        if (d_color_consistency_rgb) free_device_memory(d_color_consistency_rgb);
        init_device_memory(d_color_consistency_rgb, rgb_bytes);
        color_consistency_rgb_bytes = rgb_bytes;
    }
    if (d_color_consistency_mask == nullptr || mask_bytes > color_consistency_mask_bytes) {
        if (d_color_consistency_mask) free_device_memory(d_color_consistency_mask);
        init_device_memory(d_color_consistency_mask, mask_bytes);
        color_consistency_mask_bytes = mask_bytes;
    }
    if (d_color_consistency_vis == nullptr || vis_bytes > color_consistency_vis_bytes) {
        if (d_color_consistency_vis) free_device_memory(d_color_consistency_vis);
        init_device_memory(d_color_consistency_vis, vis_bytes);
        color_consistency_vis_bytes = vis_bytes;
    }
    if (d_color_consistency_hist == nullptr || hist_bytes > color_consistency_hist_bytes ||
        bin_per_ch != color_consistency_bins_per_ch) {
        if (d_color_consistency_hist) free_device_memory(d_color_consistency_hist);
        init_device_memory(d_color_consistency_hist, hist_bytes);
        color_consistency_hist_bytes = hist_bytes;
        color_consistency_bins_per_ch = bin_per_ch;
    }

    copy_to_device_memory(d_color_consistency_rgb,
                          reinterpret_cast<unsigned char*>(const_cast<uchar*>(rgb_cpu.data)),
                          rgb_bytes);
    copy_to_device_memory(d_color_consistency_mask,
                          reinterpret_cast<unsigned char*>(const_cast<uchar*>(mask_cpu.data)),
                          mask_bytes);
    copy_to_device_memory(d_color_consistency_hist,
                          const_cast<float*>(hist_ref.data()),
                          hist_bytes);

    h_ColorConsistencyRef(d_color_consistency_vis,
                          d_color_consistency_rgb,
                          d_color_consistency_mask,
                          d_color_consistency_hist,
                          bin_per_ch,
                          thresh_pf,
                          W,
                          H,
                          static_cast<int>(hist_ref.size()));

    copy_to_host_memory(reinterpret_cast<unsigned char*>(vis_out.data),
                        d_color_consistency_vis,
                        vis_bytes);
}

inline void pwp3d::DistanceTransformBandGPU(
    const cv::Mat& mask_render_cpu,
    const cv::Mat& edge_cpu,
    cv::Mat& dist_map_out)
{
    CV_Assert(mask_render_cpu.type() == CV_8UC1);
    CV_Assert(edge_cpu.type() == CV_8UC1);
    CV_Assert(mask_render_cpu.size() == edge_cpu.size());

    const int H = mask_render_cpu.rows;
    const int W = mask_render_cpu.cols;
    const size_t u8_bytes = static_cast<size_t>(H) * W;
    const size_t f32_bytes = u8_bytes * sizeof(float);
    const size_t i32_bytes = u8_bytes * sizeof(int);

    const bool need_u8 = (d_dt_mask == nullptr || d_dt_edge == nullptr ||
                          d_dt_band == nullptr || d_dt_edge_band == nullptr ||
                          u8_bytes > dt_u8_bytes);
    if (need_u8) {
        if (d_dt_mask) free_device_memory(d_dt_mask);
        if (d_dt_edge) free_device_memory(d_dt_edge);
        if (d_dt_band) free_device_memory(d_dt_band);
        if (d_dt_edge_band) free_device_memory(d_dt_edge_band);
        init_device_memory(d_dt_mask, u8_bytes);
        init_device_memory(d_dt_edge, u8_bytes);
        init_device_memory(d_dt_band, u8_bytes);
        init_device_memory(d_dt_edge_band, u8_bytes);
        dt_u8_bytes = u8_bytes;
    }

    const bool need_f32 = (d_dt_map == nullptr || d_dt_step1 == nullptr ||
                           d_dt_z == nullptr || f32_bytes > dt_f32_bytes);
    if (need_f32) {
        if (d_dt_map) free_device_memory(d_dt_map);
        if (d_dt_step1) free_device_memory(d_dt_step1);
        if (d_dt_z) free_device_memory(d_dt_z);
        init_device_memory(d_dt_map, f32_bytes);
        init_device_memory(d_dt_step1, f32_bytes);
        init_device_memory(d_dt_z, f32_bytes);
        dt_f32_bytes = f32_bytes;
    }

    const bool need_i32 = (d_dt_pos_x == nullptr || d_dt_pos_y == nullptr ||
                           d_dt_pos_y_step1 == nullptr || d_dt_v == nullptr ||
                           i32_bytes > dt_i32_bytes);
    if (need_i32) {
        if (d_dt_pos_x) free_device_memory(d_dt_pos_x);
        if (d_dt_pos_y) free_device_memory(d_dt_pos_y);
        if (d_dt_pos_y_step1) free_device_memory(d_dt_pos_y_step1);
        if (d_dt_v) free_device_memory(d_dt_v);
        init_device_memory(d_dt_pos_x, i32_bytes);
        init_device_memory(d_dt_pos_y, i32_bytes);
        init_device_memory(d_dt_pos_y_step1, i32_bytes);
        init_device_memory(d_dt_v, i32_bytes);
        dt_i32_bytes = i32_bytes;
    }

    copy_to_device_memory(d_dt_mask,
                          reinterpret_cast<unsigned char*>(const_cast<uchar*>(mask_render_cpu.data)),
                          u8_bytes);
    copy_to_device_memory(d_dt_edge,
                          reinterpret_cast<unsigned char*>(const_cast<uchar*>(edge_cpu.data)),
                          u8_bytes);

    h_MorphGradient7x7(d_dt_band, d_dt_mask, W, H);
    h_EdgeBand(d_dt_edge_band, d_dt_edge, d_dt_band, W, H);

    int roi[6] = {0, 0, W, H, W, H};
    launch_kernal_processDT(d_dt_map,
                            d_dt_pos_x,
                            d_dt_pos_y,
                            d_dt_edge_band,
                            d_dt_edge_band,
                            roi,
                            d_dt_step1,
                            d_dt_pos_y_step1,
                            d_dt_z,
                            d_dt_v);

    h_AbsFloat(d_dt_map, W, H);

    dist_map_out.create(H, W, CV_32FC1);
    copy_to_host_memory(reinterpret_cast<float*>(dist_map_out.data),
                        d_dt_map,
                        f32_bytes);
}

inline void pwp3d::DebugOcclusionDump(
    const cv::Mat& frame_cpu,
    const cv::Mat& mask_render_cpu,
    const cv::Mat& edge_cpu,
    const std::vector<float>& fg_hist_ref,
    int bins_per_ch,
    float color_thresh_pf,
    const cv::Mat& occ_mask,
    const cv::Mat& debug_vis,
    float best_p,
    bool ok,
    int frame_id,
    const char* out_dir,
    bool show,
    bool save)
{
    if (!show && !save) return;
    if (frame_cpu.empty() || mask_render_cpu.empty() || edge_cpu.empty()) return;

    cv::Mat vis_color;
    if (!fg_hist_ref.empty()) {
        ColorConsistencyRefGPU(frame_cpu, mask_render_cpu, fg_hist_ref,
                               bins_per_ch, color_thresh_pf, vis_color);
    } else {
        vis_color = cv::Mat(mask_render_cpu.rows, mask_render_cpu.cols, CV_8UC3,
                            cv::Scalar(128,128,128));
    }

    cv::Mat dist_map;
    DistanceTransformBandGPU(mask_render_cpu, edge_cpu, dist_map);

    cv::Mat dist_abs;
    cv::absdiff(dist_map, cv::Scalar(0), dist_abs);
    double minv = 0.0, maxv = 0.0;
    cv::minMaxLoc(dist_abs, &minv, &maxv);
    const double scale = (maxv > 0.0) ? (255.0 / maxv) : 0.0;
    cv::Mat dist_u8;
    dist_abs.convertTo(dist_u8, CV_8UC1, scale);
    cv::Mat dist_color;
    cv::applyColorMap(dist_u8, dist_color, cv::COLORMAP_JET);

    cv::Mat mask_bgr, edge_bgr, occ_bgr, ignored_overlay;
    cv::cvtColor(mask_render_cpu, mask_bgr, cv::COLOR_GRAY2BGR);
    cv::cvtColor(edge_cpu, edge_bgr, cv::COLOR_GRAY2BGR);
    if (!occ_mask.empty()) {
        cv::cvtColor(occ_mask, occ_bgr, cv::COLOR_GRAY2BGR);
        ignored_overlay = frame_cpu.clone();
        ignored_overlay.setTo(cv::Scalar(0,0,255), occ_mask);
    } else {
        occ_bgr = cv::Mat(mask_render_cpu.rows, mask_render_cpu.cols, CV_8UC3,
                          cv::Scalar(0,0,0));
        ignored_overlay = frame_cpu.clone();
    }

    cv::Mat debug_annot;
    if (!debug_vis.empty()) {
        debug_annot = debug_vis.clone();
    } else {
        debug_annot = cv::Mat(mask_render_cpu.rows, mask_render_cpu.cols, CV_8UC3,
                              cv::Scalar(0,0,0));
    }
    const std::string label = cv::format("ok=%d  p=%.3f", ok ? 1 : 0, best_p);
    cv::putText(debug_annot, label, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX,
                0.5, cv::Scalar(255,255,0), 1);

    if (show) {
        //cv::imshow("occ_frame", frame_cpu);
        //cv::imshow("occ_mask", mask_bgr);
        //cv::imshow("occ_edge", edge_bgr);
        //cv::imshow("occ_dist", dist_color);
        //cv::imshow("occ_color", vis_color);
       //cv::imshow("occ_mask_out", occ_bgr);
        //cv::imshow("occ_ignored_overlay", ignored_overlay);
        //cv::imshow("occ_debug_vis", debug_annot);
        //cv::waitKey(1);
    }

    if (save) {
        //fs::create_directories(out_dir);
        //static int s_id = 0;
        //int id = (frame_id >= 0) ? frame_id : s_id++;
       // cv::imwrite(cv::format("%s/frame_%06d.png", out_dir, id), frame_cpu);
        //cv::imwrite(cv::format("%s/mask_%06d.png", out_dir, id), mask_bgr);
        //cv::imwrite(cv::format("%s/edge_%06d.png", out_dir, id), edge_bgr);
        //cv::imwrite(cv::format("%s/dist_%06d.png", out_dir, id), dist_color);
        //cv::imwrite(cv::format("%s/color_%06d.png", out_dir, id), vis_color);
        //cv::imwrite(cv::format("%s/occ_%06d.png", out_dir, id), occ_bgr);
        //cv::imwrite(cv::format("%s/ignored_%06d.png", out_dir, id), ignored_overlay);
        //cv::imwrite(cv::format("%s/debug_%06d.png", out_dir, id), debug_annot);
    }
}

bool pwp3d::OcclusionEdgeSegmentation(
    const cv::Mat& mask_render_cpu,
    const cv::Mat& edge_cpu,
    cv::Mat& occ_region_mask,
    cv::Mat& debug_vis,
	EdgeFeatureSample* out_feat
){
    // 0. 기본 체크
    CV_Assert(mask_render_cpu.type() == CV_8UC1);
    CV_Assert(edge_cpu.type()        == CV_8UC1);
    CV_Assert(mask_render_cpu.size() == edge_cpu.size());

    const int H = mask_render_cpu.rows;
    const int W = mask_render_cpu.cols;

    // 출력 초기화
    occ_region_mask = cv::Mat::zeros(H, W, CV_8UC1);
    debug_vis       = cv::Mat::zeros(H, W, CV_8UC3);

    // 1. 마스크 안쪽 엣지만 사용
    cv::Mat edge_inside;
    edge_cpu.copyTo(edge_inside, mask_render_cpu); // mask>0 인 곳의 edge만 남음

    if (cv::countNonZero(edge_inside) == 0) {
        // 마스크 안에 엣지가 전혀 없으면 segmentation 불가능
        return false;
    }

    // 2. 마스크 외곽 contour와 boundary distance map 계산
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_render_cpu, contours,
                     cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty()) {
        return false;
    }

    // 가장 큰 contour를 객체 실루엣으로 사용
    size_t max_idx = 0;
    double max_area = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
        double a = cv::contourArea(contours[i]);
        if (a > max_area) { max_area = a; max_idx = i; }
    }
    const auto& obj_contour = contours[max_idx];

    cv::Mat mask_contour = cv::Mat::zeros(H, W, CV_8UC1);
    cv::drawContours(mask_contour, contours, (int)max_idx, 255, 1); // 외곽선만

    // 경계까지의 거리 (boundary distance)
    cv::Mat dist_to_boundary;
    cv::distanceTransform(255 - mask_contour, dist_to_boundary,
                          cv::DIST_L2, 3);

    const float boundary_th = 1.5f; // "경계에 닿았다" 로 볼 거리
    const float min_span    = 15.0f; // 경계-경계 사이 최소 거리(픽셀)

    // 3. edge_inside를 connectedComponents로 나눔
    cv::Mat labels;
    int n_labels = cv::connectedComponents(edge_inside, labels, 8, CV_32S);
    if (n_labels <= 1) {
        return false;   // 엣지 컴포넌트가 하나도 없다
    }

    // label별로 엣지 점 / 경계 부근 점 저장
    std::vector<std::vector<cv::Point>> edge_pts(n_labels);
    std::vector<std::vector<cv::Point>> boundary_pts(n_labels);

    for (int y = 0; y < H; ++y) {
        const int* lbl_row    = labels.ptr<int>(y);
        const uchar* edge_row = edge_inside.ptr<uchar>(y);

        for (int x = 0; x < W; ++x) {
            if (edge_row[x] == 0) continue;
            int lbl = lbl_row[x];
            if (lbl <= 0) continue;

            cv::Point p(x, y);
            edge_pts[lbl].push_back(p);

            float db = dist_to_boundary.at<float>(y, x);
            if (db <= boundary_th) {
                boundary_pts[lbl].push_back(p);
            }
        }
    }

    // 4. "마스크 끝↔끝"을 잇는 엣지 후보 찾기
    int best_lbl = -1;
    size_t best_size = 0;

    for (int lbl = 1; lbl < n_labels; ++lbl) {
        auto& bpts = boundary_pts[lbl];
        if (bpts.size() < 2) continue; // 경계에 안 닿으면 탈락

        // 경계 부근 점들 사이의 최대 거리 계산
        double max_d = 0.0;
        for (size_t i = 0; i < bpts.size(); ++i) {
            for (size_t j = i + 1; j < bpts.size(); ++j) {
                double d = cv::norm(bpts[i] - bpts[j]);
                if (d > max_d) max_d = d;
            }
        }
        if (max_d < min_span) continue; // 양 끝으로 충분히 뻗지 않은 엣지

        // 길이가 가장 긴 엣지를 채택
        if (edge_pts[lbl].size() > best_size) {
            best_size = edge_pts[lbl].size();
            best_lbl  = lbl;
        }
    }

    if (best_lbl < 0) {
        // 적당한 "cut edge" 못 찾음
        return false;
    }

    // 5. 선택된 엣지를 binary 이미지로 생성
    cv::Mat edge_candidate = cv::Mat::zeros(H, W, CV_8UC1);
    for (const auto& p : edge_pts[best_lbl]) {
        edge_candidate.at<uchar>(p) = 255;
    }

    // 6. 이 엣지를 "벽"으로 사용해서 마스크를 둘로 나누기
    cv::Mat mask_split = mask_render_cpu.clone();
    mask_split.setTo(0, edge_candidate); // 엣지 위치를 0으로 → 연결 분리

    cv::Mat region_labels;
    int n_regions = cv::connectedComponents(mask_split, region_labels, 4, CV_32S);
    if (n_regions <= 2) {
        // 배경(0) + 한 개 영역 뿐이면 분할이 안 된 것
        return false;
    }

    // 7. 가장 큰 두 개 영역(label)을 찾기
    std::vector<int> region_sizes(n_regions, 0);
    for (int y = 0; y < H; ++y) {
        const int* row = region_labels.ptr<int>(y);
        for (int x = 0; x < W; ++x) {
            int lbl = row[x];
            if (lbl > 0) region_sizes[lbl]++;
        }
    }

    int main_lbl1 = -1, main_lbl2 = -1;
    for (int lbl = 1; lbl < n_regions; ++lbl) {
        if (main_lbl1 < 0 || region_sizes[lbl] > region_sizes[main_lbl1]) {
            main_lbl2 = main_lbl1;
            main_lbl1 = lbl;
        } else if (main_lbl2 < 0 || region_sizes[lbl] > region_sizes[main_lbl2]) {
            main_lbl2 = lbl;
        }
    }
    if (main_lbl1 < 0 || main_lbl2 < 0) {
        return false;
    }

    // 두 영역의 바이너리 마스크 생성
    cv::Mat regionA = cv::Mat::zeros(H, W, CV_8UC1);
    cv::Mat regionB = cv::Mat::zeros(H, W, CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const int* row = region_labels.ptr<int>(y);
        uchar* a_row   = regionA.ptr<uchar>(y);
        uchar* b_row   = regionB.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            int lbl = row[x];
            if (lbl == main_lbl1)      a_row[x] = 255;
            else if (lbl == main_lbl2) b_row[x] = 255;
        }
    }

    // 8. distanceTransform 기반 "빨간 픽셀 비율" 계산
    //    (mask 실루엣 주변 band + Canny edge 로 DT 생성)
    cv::Mat band;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7,7));
    cv::morphologyEx(mask_render_cpu, band, cv::MORPH_GRADIENT, kernel);

    cv::Mat edge_band = cv::Mat::zeros(H, W, CV_8UC1);
    edge_cpu.copyTo(edge_band, band);

    cv::Mat edge_inv, dist_map;
    cv::threshold(edge_band, edge_inv, 0, 255, cv::THRESH_BINARY_INV);
    cv::distanceTransform(edge_inv, dist_map, cv::DIST_L2, 3);

    const float c1 = 7.0f; // 너가 쓰고 있던 threshold 그대로 사용

    auto compute_ratio = [&](const cv::Mat& region) -> float {
        int all_cnt = 0;
        int far_cnt = 0;
        for (int y = 0; y < H; ++y) {
            const uchar* mrow = region.ptr<uchar>(y);
            for (int x = 0; x < W; ++x) {
                if (mrow[x] == 0) continue;
                all_cnt++;
                float d = dist_map.at<float>(y, x);
                if (d > c1) far_cnt++;
            }
        }
        if (all_cnt == 0) return 0.0f;
        return static_cast<float>(far_cnt) / static_cast<float>(all_cnt);
    };

    float ratioA = compute_ratio(regionA);
    float ratioB = compute_ratio(regionB);

    // 9. 빨간 픽셀 비율이 더 큰 쪽을 오클루전 영역으로 선택
    bool A_is_occ = (ratioA > ratioB);
    cv::Mat occ_region, nonocc_region;
    if (A_is_occ) {
        occ_region     = regionA;
        nonocc_region  = regionB;
    } else {
        occ_region     = regionB;
        nonocc_region  = regionA;
    }

    occ_region.copyTo(occ_region_mask); // 최종 출력

    // 10. 디버그용 컬러 이미지 구성
    debug_vis = cv::Mat::zeros(H, W, CV_8UC3);

    // 배경: 검정
    debug_vis.setTo(cv::Scalar(0,0,0));

    // 비-오클루전 영역: 초록
    debug_vis.setTo(cv::Scalar(0,255,0), nonocc_region);

    // 오클루전 영역: 빨강
    debug_vis.setTo(cv::Scalar(0,0,255), occ_region);

    // 마스크 외곽선: 흰색
    debug_vis.setTo(cv::Scalar(255,255,255), mask_contour);

    // cut edge: 파랑
    debug_vis.setTo(cv::Scalar(255,0,0), edge_candidate);


	  // ========== [NEW] Feature 계산 =============
    if (out_feat) {
        EdgeFeatureSample feat{};

        // 1) penetration: cut edge 포인트들의 boundary까지 평균 거리
        double sum_pen = 0.0;
        int    cnt_pen = 0;
        for (const auto& p : edge_pts[best_lbl]) {
            if ((unsigned)p.x >= (unsigned)dist_to_boundary.cols ||
                (unsigned)p.y >= (unsigned)dist_to_boundary.rows) continue;
            float d = dist_to_boundary.at<float>(p.y, p.x);
            sum_pen += d;
            cnt_pen++;
        }
        feat.f_penetration = (cnt_pen > 0)
                           ? static_cast<float>(sum_pen / cnt_pen)
                           : 0.0f;

        // 2) edge 길이 (이미지 대각선 기준 정규화)
        float diag = std::sqrt(static_cast<float>(H*H + W*W));
        if (diag > 0.0f) {
            feat.f_edge_len_norm =
                static_cast<float>(edge_pts[best_lbl].size()) / diag;
        } else {
            feat.f_edge_len_norm = 0.0f;
        }

        // 3) 두 영역(A,B) 면적 관련
        float areaA = static_cast<float>(cv::countNonZero(regionA));
        float areaB = static_cast<float>(cv::countNonZero(regionB));
        feat.f_region_area_A = areaA;
        feat.f_region_area_B = areaB;

        float maxArea = std::max(areaA, areaB);
        float minArea = std::min(areaA, areaB);
        feat.f_area_ratio = (maxArea > 0.0f) ? (minArea / maxArea) : 0.0f;

        // 4) 각 영역의 bounding box aspect ratio (w/h)
        auto compute_aspect = [&](const cv::Mat& region) -> float {
            std::vector<cv::Point> pts;
            cv::findNonZero(region, pts);
            if (pts.empty()) return 0.0f;
            cv::Rect bbox = cv::boundingRect(pts);
            if (bbox.height <= 0) return 0.0f;
            return static_cast<float>(bbox.width) /
                   static_cast<float>(bbox.height);
        };
        feat.f_aspect_A = compute_aspect(regionA);
        feat.f_aspect_B = compute_aspect(regionB);

        // 5) DistanceTransform 기반 far edge 비율
        feat.f_far_ratio_A = ratioA;
        feat.f_far_ratio_B = ratioB;
        feat.f_far_diff    = ratioA - ratioB;

        // 6) 색 기반 feature (pf_ref 관련)는 아직 안 쓰므로 0으로
        feat.f_color_bad_A = 0.0f;
        feat.f_color_bad_B = 0.0f;
        feat.f_color_diff  = 0.0f;

        *out_feat = feat;
    }
    // =========================================

    return true;
}



bool pwp3d::OcclCandidateEdge(
    const cv::Mat& rgb_cpu,
    const cv::Mat& mask_render_cpu,
    const cv::Mat& edge_cpu,
    const std::vector<float>& fg_hist_ref,
    int bins_per_ch,
    float color_thresh_pf,
    const LRModel& lr_model,
    float lr_threshold,
    cv::Mat& occ_region_mask_out,
    cv::Mat& debug_vis_out,
    float* out_best_p
){
    CV_Assert(rgb_cpu.type()==CV_8UC3);
    CV_Assert(mask_render_cpu.type()==CV_8UC1);
    CV_Assert(edge_cpu.type()==CV_8UC1);
    CV_Assert(rgb_cpu.size()==mask_render_cpu.size());
    CV_Assert(edge_cpu.size()==mask_render_cpu.size());

    const int H = mask_render_cpu.rows;
    const int W = mask_render_cpu.cols;

    occ_region_mask_out = cv::Mat::zeros(H,W,CV_8UC1);
    debug_vis_out       = cv::Mat::zeros(H,W,CV_8UC3);

    // 0) edge_inside
    cv::Mat edge_inside;
    edge_cpu.copyTo(edge_inside, mask_render_cpu);
    const int edge_nz = cv::countNonZero(edge_inside);
#ifdef OCCL_DEBUG_LOG
    //std::cout << "[OCCL_ML] mask_nz=" << cv::countNonZero(mask_render_cpu)
      //        << " edge_nz=" << edge_nz << std::endl;
#endif
    if (edge_nz == 0) {
#ifdef OCCL_DEBUG_LOG
        //std::cout << "[OCCL_ML] early return: edge_inside empty" << std::endl;
#endif
        return false;
    }

    // 1) contour + dist_to_boundary
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_render_cpu, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty()) {
#ifdef OCCL_DEBUG_LOG
        //std::cout << "[OCCL_ML] early return: contours empty" << std::endl;
#endif
        return false;
    }

    size_t max_idx=0; double max_area=0.0;
    for(size_t i=0;i<contours.size();++i){
        double a=cv::contourArea(contours[i]);
        if(a>max_area){max_area=a; max_idx=i;}
    }

    cv::Mat mask_contour = cv::Mat::zeros(H,W,CV_8UC1);
    cv::drawContours(mask_contour, contours, (int)max_idx, 255, 1);

    cv::Mat dist_to_boundary;
    cv::distanceTransform(255 - mask_contour, dist_to_boundary, cv::DIST_L2, 3);

    // 2) connected components
    cv::Mat labels;
    int n_labels = cv::connectedComponents(edge_inside, labels, 8, CV_32S);
    if (n_labels <= 1) {
#ifdef OCCL_DEBUG_LOG
        //std::cout << "[OCCL_ML] early return: connectedComponents n_labels="
          //        << n_labels << std::endl;
#endif
        return false;
    }

    std::vector<std::vector<cv::Point>> boundary_pts(n_labels);
    std::vector<int> edge_counts(n_labels, 0);
    std::vector<double> sum_pen(n_labels, 0.0);
    std::vector<int> cnt_pen(n_labels, 0);

    const float boundary_th = 1.5f;
    const float min_span    = 15.0f;
    const int   min_edge_px = 12;

    for(int y=0;y<H;++y){
        const int* lrow = labels.ptr<int>(y);
        const uchar* erow = edge_inside.ptr<uchar>(y);
        for(int x=0;x<W;++x){
            if(!erow[x]) continue;
            int lbl = lrow[x];
            if(lbl<=0) continue;
            cv::Point p(x,y);
            edge_counts[lbl]++;
            float db = dist_to_boundary.at<float>(y,x);
            sum_pen[lbl] += db;
            cnt_pen[lbl]++;
            if(db <= boundary_th)
                boundary_pts[lbl].push_back(p);
        }
    }

    // 3) color consistency map (red=bad)
    cv::Mat vis_color;
    if (!fg_hist_ref.empty()) {
        ColorConsistencyRefGPU(rgb_cpu, mask_render_cpu, fg_hist_ref,
                               bins_per_ch, color_thresh_pf, vis_color);
    } else {
        vis_color = cv::Mat(H,W,CV_8UC3, cv::Scalar(128,128,128));
    }

    // 4) DT map (far_ratio용) — 네 기존 로직
    cv::Mat dist_map;
    DistanceTransformBandGPU(mask_render_cpu, edge_cpu, dist_map);
    const float c1 = 7.0f;
    cv::Mat far_mask;
    cv::compare(dist_map, c1, far_mask, cv::CMP_GT);

    cv::Mat red_mask;
    cv::inRange(vis_color, cv::Scalar(0, 0, 201), cv::Scalar(49, 49, 255), red_mask);
    cv::Mat tmp_mask(H, W, CV_8UC1);

    auto compute_far_ratio = [&](const cv::Mat& region, float area)->float{
        if (area <= 0.0f) return 0.0f;
        cv::bitwise_and(region, far_mask, tmp_mask);
        float far = (float)cv::countNonZero(tmp_mask);
        return far / area;
    };

    auto bad_color_ratio = [&](const cv::Mat& region, float area)->float{
        if (area <= 0.0f) return 0.0f;
        cv::bitwise_and(region, red_mask, tmp_mask);
        float bad = (float)cv::countNonZero(tmp_mask);
        return bad / area;
    };

    // 5) 후보 만들기 + LR 평가
    std::vector<OcclCandidateEdgeInfo> cands;
    cands.reserve(n_labels);

    for(int lbl=1; lbl<n_labels; ++lbl){
        if (edge_counts[lbl] < min_edge_px) continue;
        auto& bpts = boundary_pts[lbl];
        if (bpts.size() < 2) continue;

        double max_d = 0.0;
        for(size_t i=0;i<bpts.size();++i){
            for(size_t j=i+1;j<bpts.size();++j){
                double d=cv::norm(bpts[i]-bpts[j]);
                if(d>max_d) max_d=d;
            }
        }
        if (max_d < min_span) continue;

        OcclCandidateEdgeInfo cand;
        cand.lbl = lbl;
        cand.span = max_d;
        cand.edge_px = edge_counts[lbl];

        // edge mask
        cv::compare(labels, lbl, cand.edge_mask, cv::CMP_EQ);

        // split
        cv::Mat mask_split;
        mask_render_cpu.copyTo(mask_split);
        mask_split.setTo(0, cand.edge_mask);

        cv::Mat region_labels, stats, centroids;
        int n_regions = cv::connectedComponentsWithStats(mask_split, region_labels, stats, centroids, 4, CV_32S);
        if (n_regions <= 2) continue;

        int r1=-1,r2=-1;
        for(int rl=1; rl<n_regions; ++rl){
            int area = stats.at<int>(rl, cv::CC_STAT_AREA);
            if(r1<0 || area > stats.at<int>(r1, cv::CC_STAT_AREA)){ r2=r1; r1=rl; }
            else if(r2<0 || area > stats.at<int>(r2, cv::CC_STAT_AREA)){ r2=rl; }
        }
        if(r1<0 || r2<0) continue;

        cv::compare(region_labels, r1, cand.regionA, cv::CMP_EQ);
        cv::compare(region_labels, r2, cand.regionB, cv::CMP_EQ);

        // feature
        EdgeFeatureSample f{};
        f.f_penetration = (cnt_pen[lbl]>0)? (float)(sum_pen[lbl]/cnt_pen[lbl]):0.0f;

        float diag = std::sqrt((float)(H*H + W*W));
        f.f_edge_len_norm = (diag>0.0f) ? (float)edge_counts[lbl]/diag : 0.0f;

        float areaA=(float)stats.at<int>(r1, cv::CC_STAT_AREA);
        float areaB=(float)stats.at<int>(r2, cv::CC_STAT_AREA);
        f.f_region_area_A=areaA;
        f.f_region_area_B=areaB;

        float maxArea=std::max(areaA,areaB);
        float minArea=std::min(areaA,areaB);
        f.f_area_ratio = (maxArea>0.0f) ? (minArea/maxArea) : 0.0f;

        auto aspect_from_stats = [&](int rl)->float{
            int w = stats.at<int>(rl, cv::CC_STAT_WIDTH);
            int h = stats.at<int>(rl, cv::CC_STAT_HEIGHT);
            if (h <= 0) return 0.0f;
            return (float)w / (float)h;
        };
        f.f_aspect_A = aspect_from_stats(r1);
        f.f_aspect_B = aspect_from_stats(r2);

        float farA = compute_far_ratio(cand.regionA, areaA);
        float farB = compute_far_ratio(cand.regionB, areaB);
        f.f_far_ratio_A = farA;
        f.f_far_ratio_B = farB;
        f.f_far_diff    = farA - farB;

        float badA = bad_color_ratio(cand.regionA, areaA);
        float badB = bad_color_ratio(cand.regionB, areaB);
        f.f_color_bad_A = badA;
        f.f_color_bad_B = badB;
        f.f_color_diff  = badA - badB;

        cand.feat = f;
        cand.proba = lr_model.predict_proba(cand.feat);

        const float wc = 0.8f;  // color weight (주로 이걸 크게)
        const float we = 0.2f;  // edge  weight

        float scoreA = wc * badA + we * farA;
        float scoreB = wc * badB + we * farB;

cand.occ_mask = cv::Mat::zeros(H, W, CV_8UC1);
if (scoreA > scoreB) cand.regionA.copyTo(cand.occ_mask);
else                 cand.regionB.copyTo(cand.occ_mask);

        cands.push_back(std::move(cand));
    }

    if (cands.empty()) {
#ifdef OCCL_DEBUG_LOG
        std::cout << "[OCCL_ML] early return: no candidates" << std::endl;
#endif
        return false;
    }

    // 6) best 후보 선택
    int best_i=0;
    for(int i=1;i<(int)cands.size();++i){
        if(cands[i].proba > cands[best_i].proba) best_i=i;
    }
    float best_p = cands[best_i].proba;
    if(out_best_p) *out_best_p = best_p;

    // 7) threshold 적용
    if (best_p < lr_threshold) {
#ifdef OCCL_DEBUG_LOG
      //  std::cout << "[OCCL_ML] early return: best_p " << best_p
        //          << " < lr_threshold " << lr_threshold
          //        << " (cands=" << cands.size() << ")"
            //      << std::endl;
#endif
        return false;
    }
#ifdef OCCL_DEBUG_LOG
   // std::cout << "[OCCL_ML] ok: best_p=" << best_p
     //         << " cands=" << cands.size() << std::endl;
#endif

    // 8) 출력
    cands[best_i].occ_mask.copyTo(occ_region_mask_out);

    debug_vis_out = cv::Mat::zeros(H,W,CV_8UC3);
    debug_vis_out.setTo(cv::Scalar(0,0,0));

    // non-occ green
    cv::Mat nonocc;
    cv::bitwise_not(occ_region_mask_out, nonocc);
    cv::bitwise_and(mask_render_cpu, nonocc, nonocc);
    debug_vis_out.setTo(cv::Scalar(0,255,0), nonocc);

    // occ red
    debug_vis_out.setTo(cv::Scalar(0,0,255), occ_region_mask_out);

    // contour white, best edge blue
    debug_vis_out.setTo(cv::Scalar(255,255,255), mask_contour);
    debug_vis_out.setTo(cv::Scalar(255,0,0), cands[best_i].edge_mask);

    return true;
}



//////////////////////////////////////////////////////////////////////////////////////////
//処理タイプ③：物体の追跡。最適化計算が行われ姿勢推定を実行できる。
//Pボタンを押すことで実行される。
void pwp3d::TrackingProcess(Model& model, int level_num)
{//auto start_time = glfwGetTime();
	if(level_num == 2)
	{
		BufferFunction(model, fb_cam1_level2, cam1, cam1_level2);
		JacobianCalculation(cam1, cam1_level2, j_level2);
	}
	else if(level_num == 1)
	{
		BufferFunction(model, fb_cam1_level1, cam1, cam1_level1);
		// ================= [여기부터 수정] Canny 버전 =================
	#if defined(DEBUG_OCCL_EDGE_VIEW) || defined(DEBUG_OCCL_SEGMENTATION)|| defined(OCCL_DATASET_MODE)

		// 1) 현재 프레임의 mask 를 CPU로 복사
	    cv::Mat mask_render_cpu(256, 256, CV_8UC1);
    	copy_to_host_memory(mask_render_cpu.data,
                        cam1_level1.mask_image,
                        256 * 256);
    
        // 2. GPU RGB 영상 -> CPU 복사 (에지 추출용)
        cv::Mat frame_cpu(256, 256, CV_8UC3);
        copy_to_host_memory(frame_cpu.data, cam1_level1.rgb_image, 256 * 256 * 3);

        // 3. Canny Edge Detection 수행
        cv::Mat gray_cpu, edge_cpu;
        
        // (1) 흑백 변환
        cv::cvtColor(frame_cpu, gray_cpu, cv::COLOR_RGB2GRAY);

        // (2) 노이즈 제거 (선택 사항: 속도가 중요하다면 생략 가능하지만, 추천함)
         //cv::GaussianBlur(gray_cpu, gray_cpu, cv::Size(3, 3), 0);

       // 3. Canny parmameters control
		double high = 50;              // 여기 값만 바꿔가면서 실험
		double low  = 0.4 * high;      // 0.3~0.5 배 사이로 조정

		cv::Canny(gray_cpu, edge_cpu, low, high, 3, true);
	
	 // debug: show Canny
    	cv::Mat edge_bgr;
    	cv::cvtColor(edge_cpu, edge_bgr, cv::COLOR_GRAY2BGR);
    	//cv::imshow("dbg_canny_all_edges", edge_bgr);
		#endif

//		================= Current mask compare verison =================
		#if defined(DEBUG_OCCL_SEGMENTATION)|| defined(OCCL_DATASET_MODE)
    // ------ 오클루전 영역 분할 (현재 프레임 마스크 사용) ------
    {
        cv::Mat occ_mask, dbg_occ;
		EdgeFeatureSample feat;
        if (OcclusionEdgeSegmentation(mask_render_cpu,
                                      edge_cpu,
                                      occ_mask,
                                      dbg_occ,
                                      &feat)) {
            #ifdef DEBUG_OCCL_SEGMENTATION
            // segmentation 결과 시각화
            //cv::imshow("OccRegionSegmentation", dbg_occ);
			#endif

			#ifdef OCCL_DATASET_MODE
            // ====== [NEW] PNG + CSV 로깅 ======
            static bool dir_created = false;
            if (!dir_created) {
                fs::create_directories("occ_dataset");
                dir_created = true;
            }

            // 1) 같은 sample_id로 segmentation & real RGB 둘 다 저장
            std::string seg_name =
            cv::format("occ_dataset/seg_%06d.png", occl_sample_id);
            std::string rgb_name =
            cv::format("occ_dataset/rgb_%06d.png", occl_sample_id);

            // 2) 이미지 저장
            cv::imwrite(seg_name, dbg_occ);

            // frame_cpu: 실제 실험 이미지 (카메라 RGB)
            cv::imwrite(rgb_name, frame_cpu);


            // (A) ensure we have a foreground reference histogram (host copy)
            const int hist_ch_pow = F_HISTOGRAM_PARAM_CH_POW; // 설정에 맞게
            const int bins_per_ch = (1 << hist_ch_pow);
            const size_t hist_total = (size_t)bins_per_ch * bins_per_ch * bins_per_ch;

            if (!has_fg_hist_ref_level1) {
                fg_hist_ref_level1.resize(hist_total);
                // cam1_level1.histogram_f_Normalize is device pointer populated in JacobianCalculation
                cudaMemcpy(fg_hist_ref_level1.data(),
                           cam1_level1.histogram_f_Normalize,
                           hist_total * sizeof(float),
                           cudaMemcpyDeviceToHost);
                // check sum or max to ensure not all zeros
                float maxv = 0.0f;
                for (float v : fg_hist_ref_level1) if (v > maxv) maxv = v;
                if (maxv > 1e-9f) {
                    has_fg_hist_ref_level1 = true;
                    std::cout << "[OCCL_DATASET] fg_hist_ref initialized (max=" << maxv << ")\n";
                } else {
                    // if histogram is empty (camera not initialized), keep has_fg_hist_ref_level1=false
                    std::cout << "[OCCL_DATASET] WARNING: fg_hist_ref seems empty (max=" << maxv << ")\n";
                }
            }

            // (B) if we have a ref histogram, compute per-pixel color consistency map
            float color_thresh_pf = 0.0015f; // 조정 가능
            cv::Mat vis_color; // BGR image: white = object-like, red = color-different
            if (has_fg_hist_ref_level1) {
                ColorConsistencyRefGPU(frame_cpu,                // 실제 RGB (CV_8UC3)
                                       mask_render_cpu,          // mask (CV_8UC1)
                                       fg_hist_ref_level1,       // ref histogram (host vector)
                                       bins_per_ch,
                                       color_thresh_pf,
                                       vis_color);

                                       //cv::imshow("Debug_Color_Consistency", vis_color);
            } else {
                // fallback: make vis_color gray so counting gives 0
                vis_color = cv::Mat(frame_cpu.rows, frame_cpu.cols, CV_8UC3, cv::Scalar(128,128,128));
            }

            // (C) derive occ / non-occ mask
            cv::Mat occ_region_mask_cpu = occ_mask; // already CV_8UC1 returned by segmentation
            cv::Mat nonocc_mask_cpu;
            cv::bitwise_not(occ_region_mask_cpu, nonocc_mask_cpu); // inverse
            cv::bitwise_and(mask_render_cpu, nonocc_mask_cpu, nonocc_mask_cpu); // non-occ inside original mask

            // (D) count "bad color" pixels (vis_color red = (0,0,255) in BGR)
            int total_occ = 0, bad_occ = 0;
            int total_non = 0, bad_non = 0;

            for (int y = 0; y < vis_color.rows; ++y) {
                const uchar* occ_row   = occ_region_mask_cpu.ptr<uchar>(y);
                const uchar* non_row   = nonocc_mask_cpu.ptr<uchar>(y);
                const cv::Vec3b* vrow  = vis_color.ptr<cv::Vec3b>(y);

                for (int x = 0; x < vis_color.cols; ++x) {
                    const cv::Vec3b &c = vrow[x];
                    bool is_red = (c[2] > 200 && c[0] < 50 && c[1] < 50); // 빨강 판정 (조정 가능)

                    if (occ_row[x]) {
                        ++total_occ;
                        if (is_red) ++bad_occ;
                    } else if (non_row[x]) {
                        ++total_non;
                        if (is_red) ++bad_non;
                    }
                }
            }

            float ratio_bad_occ = (total_occ > 0) ? static_cast<float>(bad_occ) / total_occ : 0.0f;
            float ratio_bad_non = (total_non > 0) ? static_cast<float>(bad_non) / total_non : 0.0f;

            feat.f_color_bad_A = ratio_bad_occ;   // choose mapping A/B as you prefer (here A=occ)
            feat.f_color_bad_B = ratio_bad_non;
            feat.f_color_diff  = feat.f_color_bad_A - feat.f_color_bad_B;

            // 3) feature + label=-1 (미라벨 상태) 로 CSV 기록
            LogEdgeSample(feat, occl_sample_id, -1);

            // 디버그 출력 (한줄로 확인)
            std::cout << "[OCCL_DATASET] sample " << occl_sample_id
                      << " pen=" << feat.f_penetration
                      << " edge_len=" << feat.f_edge_len_norm
                      << " areaA=" << feat.f_region_area_A
                      << " areaB=" << feat.f_region_area_B
                      << " colorA=" << feat.f_color_bad_A
                      << " colorB=" << feat.f_color_bad_B
                      << std::endl;

            occl_sample_id++;
			#endif // OCCL_DATASET_MODE

        }
    }

#elif defined(DEBUG_OCCL_EDGE_VIEW)
    // ------ 옛날 distance-based occlusion check (현재 마스크 사용) ------
    {
        cv::Mat mask_bgr;
        cv::cvtColor(mask_render_cpu, mask_bgr, cv::COLOR_GRAY2BGR);
        //cv::imshow("dbg_mask_current", mask_bgr);

        CannyDetectOcclusion(mask_render_cpu, edge_cpu);
    }
#endif
    
    // ============================== previous mask version ==============================
/*
#if defined(DEBUG_OCCL_SEGMENTATION)
    // 👉 SEGMENTATION이 define 되어 있으면,
    //    EDGE_VIEW가 define 되어 있어도 *이쪽만* 실행됨.
    if (has_prev_mask_level1 && !prev_mask_level1.empty()) {
        cv::Mat occ_mask, dbg_occ;
        if (OcclusionEdgeSegmentation(prev_mask_level1, edge_cpu,
                                      occ_mask, dbg_occ))
        {
            cv::imshow("OccRegionSegmentation", dbg_occ);
        }
    }

	#elif defined(DEBUG_OCCL_EDGE_VIEW)
	// ====== 여기서 이전 마스크 사용 ======
	    if (has_prev_mask_level1 && !prev_mask_level1.empty()) {
     	   cv::Mat prev_bgr;
		   cv::cvtColor(prev_mask_level1, prev_bgr, cv::COLOR_GRAY2BGR);
		   cv::imshow("dbg_prev_mask", prev_bgr);

		   
        // ★ 이게 바로 "N 프레임 전 마스크 vs 현재 Canny" 거리 계산
        CannyDetectOcclusion(prev_mask_level1, edge_cpu);

		  
    }

#endif*/
// ============================== previous mask version ==============================    
#if defined(DEBUG_OCCL_EDGE_VIEW) || defined(DEBUG_OCCL_SEGMENTATION)|| defined(OCCL_DATASET_MODE)
    	//cv::waitKey(1);
	#endif




        // ================= [여기까지 수정] Canny 버전 =================

#ifdef DEBUG_COLOR_BASED_OCCL_VIEW
        // ================= 색 기반 last_good histogram 디버그 =================
        int w = cam1_level1.width;
        int h = cam1_level1.height;

        // 1) GPU -> CPU : RGB, mask 가져오기
        cv::Mat rgb_cpu(h, w, CV_8UC3);
        cv::Mat mask_cpu(h, w, CV_8UC1);

        copy_to_host_memory(
            rgb_cpu.data,
            cam1_level1.rgb_image,
            w * h * 3);

        copy_to_host_memory(
            mask_cpu.data,
            cam1_level1.mask_image,
            w * h);

        // 2) GPU -> CPU : 현재 전경 히스토그램 (Normalize 된 것) 가져오기
        const int hist_ch_pow = F_HISTOGRAM_PARAM_CH_POW;   // 파라미터에서 가져오는 값
        const int bins_per_ch = (1 << hist_ch_pow);         // 예: 2^5=32, 2^6=64
        const size_t hist_total =
            (size_t)bins_per_ch * bins_per_ch * bins_per_ch;

        std::vector<float> h_hist_f_now(hist_total);
        cudaMemcpy(
            h_hist_f_now.data(),
            cam1_level1.histogram_f_Normalize,      // GPU pointer
            hist_total * sizeof(float),
            cudaMemcpyDeviceToHost);



      /* // graph of histogram saved in CPU memory (clear not occluded version) => can be slow so just used as experiment
	namespace plt = matplotlibcpp;

	// 1. Figure를 생성하고, 이전 그래프 내용을 지움
	plt::figure(101);
	plt::clf();

	// 2. 레퍼런스 히스토그램 그리기 + label 추가
	if (has_fg_hist_ref_level1)
	{
    	std::map<std::string, std::string> style;
    	style["label"] = "FG ref histogram";
    	plt::plot(fg_hist_ref_level1, style);
	}

	// 3. 제목 / 축 레이블
	plt::title("CPU-copied Foreground Histogram");
	plt::xlabel("Bin Index");
	plt::ylabel("Probability");

	// 4. y축 범위와 눈금 세밀하게 설정
	//   - 예: 0 ~ 0.02 사이만 자세히 보고 싶을 때
	double y_min = 0.0;
	double y_max = 0.5;     // 필요하면 0.01, 0.05 등으로 조정

	plt::ylim(y_min, y_max);

	//  y축 눈금을 0, 0.002, 0.004 ... 처럼 촘촘히 넣고 싶으면:
	std::vector<double> yticks;
	for (double v = y_min; v <= y_max + 1e-9; v += 0.01) {
    	yticks.push_back(v);
	}
	plt::yticks(yticks);

	// 5. (선택) 기준선(threshold)도 같이 그림 – 예: thresh_pf = 0.001
	double thresh_pf = 0.05;  // 실제 쓰는 값으로 맞춰주면 됨
	std::vector<double> x(2), y(2);
	x[0] = 0;                          // x 시작
	x[1] = fg_hist_ref_level1.size();  // x 끝
	y[0] = thresh_pf;
	y[1] = thresh_pf;

	std::map<std::string, std::string> style_th;
	style_th["color"] = "red";
	style_th["label"] = "threshold";
	plt::plot(x, y, style_th);

	// 6. 범례 표시
	plt::legend();

	// 7. 화면 갱신
	plt::pause(0.001);
*/

		double minNow, maxNow;
{
	
    cv::Mat hist_now_mat(
        1,
        (int)h_hist_f_now.size(),
        CV_32FC1,
        (void*)h_hist_f_now.data()
    );
    cv::minMaxLoc(hist_now_mat, &minNow, &maxNow);
}
//std::cout << "[DEBUG] hist_now_fg min=" << minNow
          //<< ", max=" << maxNow << std::endl;

// (B) 아직 ref 없고, 현재 히스토그램이 0이 아니면 그때 ref 로 채택
if (!has_fg_hist_ref_level1 && maxNow > 1e-6) {
    fg_hist_ref_level1 = h_hist_f_now;
    has_fg_hist_ref_level1 = true;
    std::cout << "[DEBUG] Set fg_hist_ref_level1 (init), maxNow="
              << maxNow << std::endl;
}

        // 3) reference histogram (last_good)이 아직 없으면,
        //    "지금 프레임은 깨끗하다"라고 가정하고 저장
        /*if (!has_fg_hist_ref_level1) {
            fg_hist_ref_level1 = h_hist_f_now;      // 통째로 복사
            has_fg_hist_ref_level1 = true;
            std::cout << "[DEBUG] Set fg_hist_ref_level1 (init)" << std::endl;
        }*/

        // 4) reference histogram이 있는 경우, 색 일치도 디버그
        if (has_fg_hist_ref_level1 && !fg_hist_ref_level1.empty()) { // 🔹🔹 바로 여기 🔹🔹
        double minH, maxH;
        {
            cv::Mat hist_ref_mat(
                1,
                (int)fg_hist_ref_level1.size(),
                CV_32FC1,
                (void*)fg_hist_ref_level1.data()
            );
            cv::minMaxLoc(hist_ref_mat, &minH, &maxH);
        }
        //std::cout << "[DEBUG] hist_ref_fg min=" << minH
                  //<< ", max=" << maxH << std::endl;
            cv::Mat vis_color;
            float thresh_pf = 0.0015f;   // "얼마나 전경답게 보일지" 기준 (조정 가능)

            ColorConsistencyRefGPU(
                rgb_cpu,
                mask_cpu,
                fg_hist_ref_level1,   // last_good histogram
                bins_per_ch,
                thresh_pf,
                vis_color);

            //cv::imshow("DEBUG Color last_good vs now", vis_color);
            //cv::waitKey(1);
        }
        // ==============================================================
#endif // DEBUG_COLOR_BASED_OCCL_VIEW

#ifdef OCCL_LR_MODEL_USE
 if (!occl_ml_done_this_frame_) {// --- inputs needed for OcclCandidateEdge ---
int w = cam1_level1.width;
int h = cam1_level1.height;
cv::Mat mask_render_cpu(h, w, CV_8UC1);
copy_to_host_memory(mask_render_cpu.data, cam1_level1.mask_image, w * h);

cv::Mat frame_cpu(h, w, CV_8UC3);
copy_to_host_memory(frame_cpu.data, cam1_level1.rgb_image, w * h * 3);

// build edge_cpu
cv::Mat gray_cpu, edge_cpu;

bool gray_from_device = false;
gray_cpu = cv::Mat(h, w, CV_8UC1);
if (cam1_level1.gray_image_current) {
    copy_to_host_memory(gray_cpu.data, cam1_level1.gray_image_current, w * h);
    gray_from_device = true;
} else {
    cv::cvtColor(frame_cpu, gray_cpu, cv::COLOR_RGB2GRAY);
}

#ifdef OCCL_DEBUG_LOG
double gray_min = 0.0, gray_max = 0.0;
cv::minMaxLoc(gray_cpu, &gray_min, &gray_max);
//std::cout << "[OCCL_ML] gray_from_device=" << (gray_from_device ? 1 : 0)
          //<< " gray_min=" << gray_min << " gray_max=" << gray_max << std::endl;
#endif

cv::GaussianBlur(gray_cpu, gray_cpu, cv::Size(3,3), 0);

double high = 50;
double low  = 0.4 * high;
cv::Canny(gray_cpu, edge_cpu, low, high, 3, true);

int edge_total_nz = cv::countNonZero(edge_cpu);
#ifdef OCCL_DEBUG_LOG
//std::cout << "[OCCL_ML] edge_total_nz=" << edge_total_nz << std::endl;
#endif
if (edge_total_nz == 0) {
    high = 20;
    low = 5;
    cv::Canny(gray_cpu, edge_cpu, low, high, 3, true);
    edge_total_nz = cv::countNonZero(edge_cpu);
#ifdef OCCL_DEBUG_LOG
   // std::cout << "[OCCL_ML] edge retry low/high=" << low << "/" << high
     //         << " edge_total_nz=" << edge_total_nz << std::endl;
#endif
}

// bins_per_ch must be visible here
const int bins_per_ch = (1 << F_HISTOGRAM_PARAM_CH_POW);

if (!has_fg_hist_ref_level1) {
    const size_t hist_total =
        (size_t)bins_per_ch * bins_per_ch * bins_per_ch;
    std::vector<float> h_hist_f_now(hist_total);
    copy_to_host_memory(h_hist_f_now.data(),
                        cam1_level1.histogram_f_Normalize,
                        hist_total * sizeof(float));

    double minNow = 0.0, maxNow = 0.0;
    cv::Mat hist_now_mat(
        1,
        (int)h_hist_f_now.size(),
        CV_32FC1,
        (void*)h_hist_f_now.data());
    cv::minMaxLoc(hist_now_mat, &minNow, &maxNow);

    if (maxNow > 1e-6) {
        fg_hist_ref_level1 = h_hist_f_now;
        has_fg_hist_ref_level1 = true;
#ifdef OCCL_DEBUG_LOG
        //std::cout << "[OCCL_ML] set fg_hist_ref_level1, maxNow=" << maxNow << std::endl;
#endif
    } else {
#ifdef OCCL_DEBUG_LOG
       // std::cout << "[OCCL_ML] ref not set, maxNow=" << maxNow << std::endl;
#endif
    }
}

// --- call ---
cv::Mat occ_ml, dbg_ml;
float best_p = 0.0f;

bool ok = occl_lr_.valid() &&
          OcclCandidateEdge(frame_cpu, mask_render_cpu, edge_cpu,
                            fg_hist_ref_level1, bins_per_ch, 0.0015f,
                            occl_lr_, 0.7f,
                            occ_ml, dbg_ml, &best_p);

// occlusion mask -> GPU (contour energy ignore)
if (cam1_level1.occ_mask_image) {
    set_device_memory(cam1_level1.occ_mask_image, 0, (size_t)w * h);
    if (ok && !occ_ml.empty()) {
        const int occ_nz = cv::countNonZero(occ_ml);
        if (occ_nz > 0) {
            copy_to_device_memory(cam1_level1.occ_mask_image,
                                  reinterpret_cast<unsigned char*>(occ_ml.data),
                                  (size_t)w * h);
#ifdef OCCL_OCC_MASK_LOG
            std::cout << "[OCCL_MASK] applied pixels=" << occ_nz
                      << " / " << (w * h) << std::endl;
#endif
        } else {
#ifdef OCCL_OCC_MASK_LOG
            std::cout << "[OCCL_MASK] occ_ml empty (nz=0)" << std::endl;
#endif
        }
    }
}

// Debug: remote면 show=false, save=true로 결과 확인
DebugOcclusionDump(frame_cpu, mask_render_cpu, edge_cpu,
                   fg_hist_ref_level1, bins_per_ch, 0.0015f,
                   occ_ml, dbg_ml, best_p, ok);

	#ifdef RECORD_FRAMES
	{
		int mask_nz = cv::countNonZero(mask_render_cpu);
		int occ_nz = 0;
		cv::Mat occ_mask_save;
		if (ok && !occ_ml.empty()) {
			occ_nz = cv::countNonZero(occ_ml);
			occ_mask_save = occ_ml;
		} else {
			occ_mask_save = cv::Mat::zeros(mask_render_cpu.size(), mask_render_cpu.type());
		}
		float occ_ratio = (mask_nz > 0) ? static_cast<float>(occ_nz) / mask_nz : 0.0f;
		int is_occluded = (occ_nz > 0) ? 1 : 0;
		Recordframe(frame_cpu, occ_mask_save, mask_render_cpu,
		            glfwGetTime(), occ_ratio, is_occluded, level_num);
	}
	#endif

		occl_ml_done_this_frame_ = true; // ✅ 이 프레임은 끝!
    

//std::cout << "[OCCL_ML] ok=" << ok << " best_p=" << best_p << std::endl;

cv::Mat dbg_big;
cv::resize(dbg_ml, dbg_big, cv::Size(), 3.0, 3.0, cv::INTER_NEAREST); // 3배 확대(픽셀 유지)
cv::imshow("Occ_ML_Candidates_BIG", dbg_big);
cv::waitKey(1);
		  }               
#endif

		JacobianCalculation(cam1, cam1_level1, j_level1);
	}
	else
	{
		BufferFunction(model, fb_cam1_level0, cam1, cam1_level0);
		JacobianCalculation(cam1, cam1_level0, j_level0);
	}
	//auto start_time_2 = glfwGetTime();//start time
	copy_to_host_memory(&h_jacobian_hessian[0], d_jacobian_hessian, 27 * sizeof(float));
	//auto end_time = glfwGetTime();
	//std::cout<<"time cost is : " << 1000 * (end_time - start_time_2) << " [ms] " << std::endl; //
	// assign jacobian
	jacobin_vector_ptr[0] = h_jacobian_hessian[0];
	jacobin_vector_ptr[1] = h_jacobian_hessian[1];
	jacobin_vector_ptr[2] = h_jacobian_hessian[2]; 
	jacobin_vector_ptr[3] = h_jacobian_hessian[3];
	jacobin_vector_ptr[4] = h_jacobian_hessian[4];
	jacobin_vector_ptr[5] = h_jacobian_hessian[5];

	// assign hessian row1
	hessian_ptr[0] = h_jacobian_hessian[6];
	hessian_ptr[1] = h_jacobian_hessian[7];
	hessian_ptr[2] = h_jacobian_hessian[8];
	hessian_ptr[3] = h_jacobian_hessian[9];
	hessian_ptr[4] = h_jacobian_hessian[10];
	hessian_ptr[5] = h_jacobian_hessian[11];

	// assign hessian row2
	hessian_ptr[6] = h_jacobian_hessian[7];
	hessian_ptr[7] = h_jacobian_hessian[12];
	hessian_ptr[8] = h_jacobian_hessian[13];
	hessian_ptr[9] = h_jacobian_hessian[14];
	hessian_ptr[10] = h_jacobian_hessian[15];
	hessian_ptr[11] = h_jacobian_hessian[16];

	// assign hessian row3
	hessian_ptr[12] = h_jacobian_hessian[8];
	hessian_ptr[13] = h_jacobian_hessian[13];
	hessian_ptr[14] = h_jacobian_hessian[17];
	hessian_ptr[15] = h_jacobian_hessian[18];
	hessian_ptr[16] = h_jacobian_hessian[19];
	hessian_ptr[17] = h_jacobian_hessian[20];

	// assign hessian row4
	hessian_ptr[18] = h_jacobian_hessian[9];
	hessian_ptr[19] = h_jacobian_hessian[14];
	hessian_ptr[20] = h_jacobian_hessian[18];
	hessian_ptr[21] = h_jacobian_hessian[21];
	hessian_ptr[22] = h_jacobian_hessian[22];
	hessian_ptr[23] = h_jacobian_hessian[23];

	// assign hessian row5
	hessian_ptr[24] = h_jacobian_hessian[10];
	hessian_ptr[25] = h_jacobian_hessian[15];
	hessian_ptr[26] = h_jacobian_hessian[19];
	hessian_ptr[27] = h_jacobian_hessian[22];
	hessian_ptr[28] = h_jacobian_hessian[24];
	hessian_ptr[29] = h_jacobian_hessian[25];

	// assign hessian row6
	hessian_ptr[30] = h_jacobian_hessian[11];
	hessian_ptr[31] = h_jacobian_hessian[16];
	hessian_ptr[32] = h_jacobian_hessian[20];
	hessian_ptr[33] = h_jacobian_hessian[23];
	hessian_ptr[34] = h_jacobian_hessian[25];
	hessian_ptr[35] = h_jacobian_hessian[26];

	// Leverberg-Maqd method
	hessian_ptr[0] += LAMBDA_LM * hessian_ptr[0] + W_LM;
	hessian_ptr[7] += LAMBDA_LM * hessian_ptr[7] + W_LM;
	hessian_ptr[14] += LAMBDA_LM * hessian_ptr[14] + W_LM;
	hessian_ptr[21] += LAMBDA_LM * hessian_ptr[21] + W_LM;
	hessian_ptr[28] += LAMBDA_LM * hessian_ptr[28] + W_LM;
	hessian_ptr[35] += LAMBDA_LM * hessian_ptr[35] + W_LM;

	/// solve the system use cholesky inverse calculation
	cv::solve(hessian, jacobin_vector, twist, cv::DECOMP_CHOLESKY);

	/////////////////////////////////////////
	//////////// MAP se3 -> SE3 /////////////
	/////////////////////////////////////////

	auto twist_mat4 = twist_exp(twist);
	pose_update[0][0] = twist_mat4(0,0);
	pose_update[0][1] = twist_mat4(1,0);
	pose_update[0][2] = twist_mat4(2,0);
	pose_update[0][3] = 0.0f;

	pose_update[1][0] = twist_mat4(0,1);
	pose_update[1][1] = twist_mat4(1,1);
	pose_update[1][2] = twist_mat4(2,1);
	pose_update[1][3] = 0.0f;

	pose_update[2][0] = twist_mat4(0,2);
	pose_update[2][1] = twist_mat4(1,2);
	pose_update[2][2] = twist_mat4(2,2);
	pose_update[2][3] = 0.0f;

	pose_update[3][0] = twist_mat4(0,3);
	pose_update[3][1] = twist_mat4(1,3);
	pose_update[3][2] = twist_mat4(2,3);
	pose_update[3][3] = 1.0f;


	// pose pose_update for the next frame
	ObjectPose = pose_update * ObjectPose;
	
	auto currentTime = glfwGetTime();

// 한 루프 처리 시간 (초)
//double dt = currentTime - start_time;      // seconds
//double dt_ms = dt * 1000.0;                // milliseconds
//double hz = (dt > 0.0) ? (1.0 / dt) : 0.0; // Hz = 1 / seconds

//std::cout << "loop time : " << dt_ms << " [ms],  "
//          << "freq : " << hz << " [Hz]" << std::endl;
}
void pwp3d::JacobianCalculation(CameraData& cam_1, CameraLevelData& cam1_level, JacobianLevel& j_level)
{
	//ヤコビアンをレベルごとに計算している関数だが、クラスのメンバ変数をメソッドの引数に入れてるから文法上まずいかも。
	//機能的には問題なし。
	if (j_level.flag_new_frame){
		j_level.flag_new_frame = false;
		//ヒストグラムの計算.
		h_HistogramCalculate(F_HISTOGRAM_PARAM, B_HISTOGRAM_PARAM, 
										cam1_level.rgb_image, cam1_level.mask_image, 
										cam1_level.histogram_f_notNormalize, cam1_level.histogram_b_notNormalize, 
										cam1_level.histogram_f_Normalize, cam1_level.histogram_b_Normalize, 
										cam1_level.histogramAreas_f_b, 
										j_level.height, j_level.width, 
										cam1_level.flag_initialize,
										j_level.level_number); 
		

		if (cam1_level.flag_initialize == false) cam1_level.flag_initialize = true;
	}

	/// calculate distance-transform image (signed distance function)
	h_LevelsetImageGet(cam1_level.contour_image, cam1_level.mask_image, LEVELSET_FORE_NUM, LEVELSET_BACK_NUM, j_level.height, j_level.width,  j_level.level_number);
				
	h_JacobianCalculation(j_level.j0, j_level.j1, j_level.j2, j_level.j3, j_level.j4, j_level.j5,
							j_level.h00, j_level.h01, j_level.h02, j_level.h03, j_level.h04, j_level.h05,
							j_level.h11, j_level.h12, j_level.h13, j_level.h14, j_level.h15, 
							j_level.h22, j_level.h23, j_level.h24, j_level.h25,
							j_level.h33, j_level.h34, j_level.h35,
							j_level.h44, j_level.h45,
							j_level.h55,
							S_PWP_ENERGY, WEIGHT_PWP_ENERGY,
							S_TEXTURE_ENERGY, WEIGHT_TEXTURE_ENERGY, 
							//カメラ１のデータ。
							cam1_level.contour_image, cam1_level.mask_image,
							cam1_level.occ_mask_image, 
							cam1_level.depth_image,
							cam1_level.gray_image_current, cam1_level.gray_image_before, 
							cam1_level.rgb_image, 
							//行列。
							cam1_level.d_intrinsic_camera_matrix, cam1_level.d_intrinsic_camera_matrix_inv, 
							//ヒストグラム。
							cam1_level.histogram_f_Normalize, cam1_level.histogram_b_Normalize, 
							zf, zn, j_level.height, j_level.width, j_level.level_number);

	
	/// redunction for hessian matrix
	h_JacobianElementTogether(j_level.j0, j_level.j1, j_level.j2, j_level.j3, j_level.j4, j_level.j5,
							j_level.h00, j_level.h01, j_level.h02, j_level.h03, j_level.h04, j_level.h05,
							j_level.h11, j_level.h12, j_level.h13, j_level.h14, j_level.h15, 
							j_level.h22, j_level.h23, j_level.h24, j_level.h25,
							j_level.h33, j_level.h34, j_level.h35,
							j_level.h44, j_level.h45,
							j_level.h55,
							j_level.j0, j_level.j1, j_level.j2, j_level.j3, j_level.j4, j_level.j5,
							j_level.h00, j_level.h01, j_level.h02, j_level.h03, j_level.h04, j_level.h05,
							j_level.h11, j_level.h12, j_level.h13, j_level.h14, j_level.h15, 
							j_level.h22, j_level.h23, j_level.h24, j_level.h25,
							j_level.h33, j_level.h34, j_level.h35,
							j_level.h44, j_level.h45,
							j_level.h55,
							j_level.height * j_level.width,  // reduction size
							j_level.level_number); // level
	
	h_JacobianHessianMerge(d_jacobian_hessian, 
										j_level.j0, j_level.j1, j_level.j2, j_level.j3, j_level.j4, j_level.j5,
										j_level.h00, j_level.h01, j_level.h02, j_level.h03, j_level.h04, j_level.h05,
										j_level.h11, j_level.h12, j_level.h13, j_level.h14, j_level.h15, 
										j_level.h22, j_level.h23, j_level.h24, j_level.h25,
										j_level.h33, j_level.h34, j_level.h35,
										j_level.h44, j_level.h45,
										j_level.h55);
}
//////////////////////////////////////////////////////////////////////////////////////////
//推定結果をもとに物体を投影する関数。
void pwp3d::DisplayImage()
{
	h_OverlayResultImage(cam1.visualizing_image, cam1_level0.mask_image, cam1_level0.rgb_image, 0.8, 0.2, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT);
	fbo_buffer.DisplayResult(cam1.visualizing_image, cam1.visualizing_image, cam1.visualizing_image);
}
//////////////////////////////////////////////////////////////////////////////////////////
//処理終了後の解放系統。
void pwp3d::Destory_all(){
	fb_cam1_level0.Unregister();
	fb_cam1_level1.Unregister();
	fb_cam1_level2.Unregister();
	fbo_buffer.Unregister();

	cam1.CleanUpMemory();
	
	cam1_level0.CleanUpMemory();
	cam1_level1.CleanUpMemory();
	cam1_level2.CleanUpMemory();
	
	j_level0.CleanUpMemory();
	j_level1.CleanUpMemory();
	j_level2.CleanUpMemory();

	free_device_memory(d_jacobian_hessian);
	delete[] h_jacobian_hessian;


	if (d_color_consistency_rgb) {
		free_device_memory(d_color_consistency_rgb);
		d_color_consistency_rgb = nullptr;
	}
	if (d_color_consistency_mask) {
		free_device_memory(d_color_consistency_mask);
		d_color_consistency_mask = nullptr;
	}
	if (d_color_consistency_vis) {
		free_device_memory(d_color_consistency_vis);
		d_color_consistency_vis = nullptr;
	}
	if (d_color_consistency_hist) {
		free_device_memory(d_color_consistency_hist);
		d_color_consistency_hist = nullptr;
	}
	if (d_dt_mask) {
		free_device_memory(d_dt_mask);
		d_dt_mask = nullptr;
	}
	if (d_dt_edge) {
		free_device_memory(d_dt_edge);
		d_dt_edge = nullptr;
	}
	if (d_dt_band) {
		free_device_memory(d_dt_band);
		d_dt_band = nullptr;
	}
	if (d_dt_edge_band) {
		free_device_memory(d_dt_edge_band);
		d_dt_edge_band = nullptr;
	}
	if (d_dt_map) {
		free_device_memory(d_dt_map);
		d_dt_map = nullptr;
	}
	if (d_dt_pos_x) {
		free_device_memory(d_dt_pos_x);
		d_dt_pos_x = nullptr;
	}
	if (d_dt_pos_y) {
		free_device_memory(d_dt_pos_y);
		d_dt_pos_y = nullptr;
	}
	if (d_dt_step1) {
		free_device_memory(d_dt_step1);
		d_dt_step1 = nullptr;
	}
	if (d_dt_pos_y_step1) {
		free_device_memory(d_dt_pos_y_step1);
		d_dt_pos_y_step1 = nullptr;
	}
	if (d_dt_z) {
		free_device_memory(d_dt_z);
		d_dt_z = nullptr;
	}
	if (d_dt_v) {
		free_device_memory(d_dt_v);
		d_dt_v = nullptr;
	}

	#ifdef RECORD_FRAMES
	StopRecordThread();
	#endif

	#ifdef OCCL_DATASET_MODE
    	if (occl_csv_.is_open()) {
        	occl_csv_.close();
    	}
	#endif

	
}

#ifdef RECORD_FRAMES
void pwp3d::StartRecordThread()
{
	if (record_thread_running_) {
		return;
	}

	record_frame_id_ = 0;
	{
		std::lock_guard<std::mutex> lock(record_mutex_);
		record_queue_.clear();
	}

	char time_buf[32] = {0};
	std::time_t now = std::time(nullptr);
	std::tm tm_now = *std::localtime(&now);
	std::strftime(time_buf, sizeof(time_buf), "%Y-%m-%d_%H-%M-%S", &tm_now);

	fs::path base_dir = fs::path("recordings") / ("session_" + std::string(time_buf));
	fs::create_directories(base_dir / "rgb");
	fs::create_directories(base_dir / "mask");
	fs::create_directories(base_dir / "mask_full");
	fs::create_directories(base_dir / "mask_vis");
	record_root_dir_ = base_dir;

	if (record_csv_.is_open()) {
		record_csv_.close();
	}
	fs::path meta_path = base_dir / "meta.csv";
	record_csv_.open(meta_path.string(), std::ios::out);
	if (!record_csv_) {
		std::cout << "[Record] failed to open meta.csv: " << meta_path.string() << std::endl;
		return;
	}
	record_csv_ << "frame_id,t_glfw,ratio,isOccluded,level\n";
	record_csv_ << std::fixed << std::setprecision(6);

	record_thread_running_ = true;
	record_thread_ = std::thread(&pwp3d::RecordThreadMain, this);

	std::cout << "[Record] started: " << record_root_dir_.string() << std::endl;
}

void pwp3d::StopRecordThread()
{
	if (!record_thread_running_) {
		if (record_thread_.joinable()) {
			record_thread_.join();
		}
		if (record_csv_.is_open()) {
			record_csv_.close();
		}
		return;
	}

	record_thread_running_ = false;
	record_cv_.notify_all();

	if (record_thread_.joinable()) {
		record_thread_.join();
	}
	if (record_csv_.is_open()) {
		record_csv_.close();
	}
}

void pwp3d::Recordframe(const cv::Mat& rgb,
                        const cv::Mat& mask,
                        const cv::Mat& full_mask,
                        double t_glfw,
                        float ratio,
                        int is_occluded,
                        int level)
{
	EnqueueRecordFrame(rgb, mask, full_mask, t_glfw, ratio, is_occluded, level);
}

void pwp3d::EnqueueRecordFrame(const cv::Mat& rgb,
                               const cv::Mat& mask,
                               const cv::Mat& full_mask,
                               double t_glfw,
                               float ratio,
                               int is_occluded,
                               int level)
{
	if (!record_thread_running_) {
		return;
	}

	RecordItem item;
	item.frame_id = record_frame_id_++;
	item.t_glfw = t_glfw;
	item.ratio = ratio;
	item.is_occluded = is_occluded;
	item.level = level;
	item.rgb = rgb.clone();
	item.mask = mask.clone();
	item.full_mask = full_mask.clone();

	{
		std::lock_guard<std::mutex> lock(record_mutex_);
		record_queue_.push_back(std::move(item));
	}
	record_cv_.notify_one();
}

void pwp3d::RecordThreadMain()
{
	while (true) {
		RecordItem item;
		{
			std::unique_lock<std::mutex> lock(record_mutex_);
			record_cv_.wait(lock, [this] {
				return !record_queue_.empty() || !record_thread_running_;
			});

			if (record_queue_.empty()) {
				if (!record_thread_running_) {
					break;
				}
				continue;
			}

			item = std::move(record_queue_.front());
			record_queue_.pop_front();
		}

		std::string rgb_name = cv::format("frame_%06d.png", item.frame_id);
		std::string mask_name = cv::format("frame_%06d.png", item.frame_id);

		fs::path rgb_path = record_root_dir_ / "rgb" / rgb_name;
		fs::path mask_path = record_root_dir_ / "mask" / mask_name;
		fs::path full_mask_path = record_root_dir_ / "mask_full" / mask_name;
		fs::path mask_vis_path = record_root_dir_ / "mask_vis" / mask_name;

		auto NormalizeMaskForSave = [](const cv::Mat& mask) -> cv::Mat {
			if (mask.empty()) {
				return cv::Mat();
			}
			cv::Mat gray;
			if (mask.channels() == 1) {
				gray = mask;
			} else {
				cv::cvtColor(mask, gray, cv::COLOR_RGB2GRAY);
			}
			cv::Mat u8;
			if (gray.depth() == CV_8U) {
				u8 = gray;
			} else {
				gray.convertTo(u8, CV_8U);
			}
			double minv = 0.0, maxv = 0.0;
			cv::minMaxLoc(u8, &minv, &maxv);
			if (maxv <= 1.0) {
				cv::Mat scaled;
				u8.convertTo(scaled, CV_8U, 255.0);
				return scaled;
			}
			return u8;
		};

		cv::Mat bgr = item.rgb;
		if (item.rgb.channels() == 4) {
			cv::cvtColor(item.rgb, bgr, cv::COLOR_BGRA2BGR);
		}

		cv::imwrite(rgb_path.string(), bgr);
		cv::Mat mask_save = NormalizeMaskForSave(item.mask);
		cv::Mat full_mask_save = NormalizeMaskForSave(item.full_mask);
		if (!mask_save.empty()) {
			cv::imwrite(mask_path.string(), mask_save);
		}
		if (!full_mask_save.empty()) {
			cv::imwrite(full_mask_path.string(), full_mask_save);
		}

		cv::Mat mask_vis;
		if (!full_mask_save.empty() && !mask_save.empty()) {
			cv::Mat occ_in_obj;
			cv::Mat nonocc_mask;
			cv::bitwise_and(full_mask_save, mask_save, occ_in_obj);
			cv::bitwise_not(occ_in_obj, nonocc_mask);
			cv::bitwise_and(full_mask_save, nonocc_mask, nonocc_mask);
			mask_vis = cv::Mat::zeros(full_mask_save.size(), CV_8UC3);
			mask_vis.setTo(cv::Scalar(0, 255, 0), nonocc_mask);
			mask_vis.setTo(cv::Scalar(0, 0, 255), occ_in_obj);
		} else if (!mask_save.empty()) {
			mask_vis = cv::Mat::zeros(mask_save.size(), CV_8UC3);
			mask_vis.setTo(cv::Scalar(0, 0, 255), mask_save);
		}
		if (!mask_vis.empty()) {
			cv::imwrite(mask_vis_path.string(), mask_vis);
		}

		if (record_csv_.is_open()) {
			record_csv_ << item.frame_id << ","
			            << item.t_glfw << ","
			            << item.ratio << ","
			            << item.is_occluded << ","
			            << item.level << "\n";
			record_csv_.flush();
		}
	}
}
#endif


#ifdef OCCL_DATASET_MODE
void pwp3d::InitOcclDatasetLogging()
{
    // PNG 저장 폴더 생성 (이미 있으면 그냥 통과)
    fs::create_directories("occ_dataset");

    // CSV 새로 열기 (기존 내용 덮어씀)
    if (occl_csv_.is_open()) {
        occl_csv_.close();
    }

    occl_csv_.open("occ_dataset/occl_edge_dataset.csv", std::ios::out);
    if (!occl_csv_) {
        std::cerr << "[OCCL_DATASET] Failed to open CSV file!" << std::endl;
        return;
    }

    // 헤더 작성
    occl_csv_ << "sample_id,"
              << "f_penetration,"
              << "f_edge_len_norm,"
              << "f_region_area_A,"
              << "f_region_area_B,"
              << "f_area_ratio,"
              << "f_aspect_A,"
              << "f_aspect_B,"
              << "f_far_ratio_A,"
              << "f_far_ratio_B,"
              << "f_far_diff,"
              << "f_color_bad_A,"
              << "f_color_bad_B,"
              << "f_color_diff,"
              << "label\n";

    occl_sample_id = 0;
}

void pwp3d::LogEdgeSample(const EdgeFeatureSample& f,
                          int sample_id,
                          int label)
{
    if (!occl_csv_) return;

    occl_csv_ << sample_id << ","
              << f.f_penetration   << ","
              << f.f_edge_len_norm << ","
              << f.f_region_area_A << ","
              << f.f_region_area_B << ","
              << f.f_area_ratio    << ","
              << f.f_aspect_A      << ","
              << f.f_aspect_B      << ","
              << f.f_far_ratio_A   << ","
              << f.f_far_ratio_B   << ","
              << f.f_far_diff      << ","
              << f.f_color_bad_A   << ","
              << f.f_color_bad_B   << ","
              << f.f_color_diff    << ","
              << label             << "\n";
}
#endif





#endif
