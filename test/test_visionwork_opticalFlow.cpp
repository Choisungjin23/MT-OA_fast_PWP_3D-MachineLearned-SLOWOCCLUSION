#include <ros/ros.h>

// timer
#include <timer/timer.h>

// xiema camera
#include <m3api/xiApi.h>

// opencv 3.0
#include <opencv2/opencv.hpp>

#include <memory.h>

#include <cuda.h>
#include <cuda_runtime.h>

// cuda kernal warpper
#include <CUDA/cuda_kernal_warpper.h>

// visionworks-nvx api
#include <NVX/nvxcu.h>

// cuda-visionworks type conventer
#include <cuda_visionworks_type.h>



int main(int argc, char** argv){
	ros::init(argc, argv, "xiema_camera_node");
	ros::NodeHandle node;
	
	/// image parameter
	int width = 1032;
	int height = 772;
	
	int roi_width = 512;
	int roi_height = 512;
	
	/// gpu memory set-up
	init_cuda_device(0);
	
	unsigned char* gpu_memory_raw8_img = nullptr;
	unsigned char* gpu_memory_rgb24_img = nullptr;
	
	init_device_memory(gpu_memory_raw8_img, width * height);
	
	/// Camera param
	int Xiema_camera_fps = 200;
	
	/// visionworks cuda api setup
	// optical-flow param
	// harris param
	auto harris_k = 0.1;
	auto harris_thresh = 150;
	
	// keypoint param
	auto pyramid_level = 6;
	auto keypoint_num = 500;
	auto detector_cell_size = 18;
	
	// Lukas-algorithm param
	auto lk_num_iters = 5;
	auto lk_win_size = 6;
	
	size_t* num_items_dev_ptr_ = nullptr;
	cudaMalloc((void **)&num_items_dev_ptr_, sizeof(size_t));
	
	// Format for current frames
    nvxcu_df_image_e format_(NVXCU_DF_IMAGE_U8);
    
    uint32_t width_ = roi_width;
    uint32_t height_ = roi_height;

    // Pyramids for two successive frames
    nvxcu_pitch_linear_pyramid_t cu_prevPyr_;
    nvxcu_pitch_linear_pyramid_t cu_currPyr_;
    
    cu_prevPyr_ = createPyramidHalfScale(width_, height_, pyramid_level);
    cu_currPyr_ = createPyramidHalfScale(width_, height_, pyramid_level);

    // Points to track for two successive frames
    nvxcu_plain_array_t cu_prevPts_;
    nvxcu_plain_array_t cu_currPts_;
    
    cu_currPts_ = createArrayPoint2F(keypoint_num);
    cu_prevPts_ = createArrayPoint2F(keypoint_num);

    // Tracked points
    nvxcu_plain_array_t cu_kp_curr_list_;
    
    cu_kp_curr_list_ = createArrayPoint2F(keypoint_num);

    // Execution parameters
    nvxcu_stream_exec_target_t cu_exec_stream_target;
    
    int currentDevice = -1;
    cudaGetDevice(&currentDevice);

    cudaDeviceProp props = { };
    cudaGetDeviceProperties(&props, currentDevice);

    cu_exec_stream_target.base.exec_target_type = NVXCU_STREAM_EXEC_TARGET;
    cu_exec_stream_target.dev_prop = props;
    cudaStreamCreate(&cu_exec_stream_target.stream);

    // Border mode
    nvxcu_border_t cu_border_;
    
    cu_border_.mode = NVXCU_BORDER_MODE_UNDEFINED;
    cu_border_.constant_value.U8 = 0;
    
    // Nvx tmp buf 
    nvxcu_tmp_buf_t cu_gauss_pyr_buf_;
    nvxcu_tmp_buf_t cu_keypoints_buf_;
    
    // setup the visionworks cuda api buffer sizes
    //
    // Pyramids
    //

    nvxcu_tmp_buf_size_t cu_gauss_pyr_buf_size = nvxcuGaussianPyramid_GetBufSize(width_, height_, pyramid_level,
																				NVXCU_SCALE_PYRAMID_HALF, &cu_border_, &cu_exec_stream_target.dev_prop);

    cu_gauss_pyr_buf_.host_ptr = nullptr;
    cu_gauss_pyr_buf_.dev_ptr = nullptr;
        
    if (cu_gauss_pyr_buf_size.host_buf_size != 0) {
		cudaMallocHost(&cu_gauss_pyr_buf_.host_ptr, cu_gauss_pyr_buf_size.host_buf_size);
    }
    if (cu_gauss_pyr_buf_size.dev_buf_size != 0) {
		cudaMalloc(&cu_gauss_pyr_buf_.dev_ptr, cu_gauss_pyr_buf_size.dev_buf_size);
    }
    
    //
    // Keypoints
    //

    nvxcu_tmp_buf_size_t cu_keypoints_buf_size = nvxcuHarrisTrack_GetBufSize(width_, height_, format_,
																			NVXCU_TYPE_POINT2F,
																			keypoint_num,
																			detector_cell_size,
																			&cu_exec_stream_target.dev_prop);

    cu_keypoints_buf_.host_ptr = nullptr;
    cu_keypoints_buf_.dev_ptr = nullptr;
    if (cu_keypoints_buf_size.host_buf_size != 0) {
		cudaMallocHost(&cu_keypoints_buf_.host_ptr, cu_keypoints_buf_size.host_buf_size);
	}
        
    if (cu_keypoints_buf_size.dev_buf_size != 0) {
		cudaMalloc(&cu_keypoints_buf_.dev_ptr, cu_keypoints_buf_size.dev_buf_size);
    }
    
	
	/// camera setup
	XI_IMG camera_image;
	memset(&camera_image,0,sizeof(camera_image));
	camera_image.size = sizeof(XI_IMG);

	// Sample for XIMEA API V4.05
	HANDLE xiH = NULL;
	XI_RETURN stat = XI_OK;

	// Retrieving a handle to the camera device 
	printf("Opening first camera...\n");
	xiOpenDevice(0, &xiH);

	// Setting "exposure" parameter (10ms=10000us)
	xiSetParamInt(xiH,XI_PRM_ACQ_TIMING_MODE, XI_ACQ_TIMING_MODE_FRAME_RATE_LIMIT);
	xiSetParamInt(xiH, XI_PRM_FRAMERATE, Xiema_camera_fps);
	xiSetParamInt(xiH, XI_PRM_EXPOSURE, 1000000 / Xiema_camera_fps); // 400Hz
	xiSetParamInt(xiH, XI_PRM_IMAGE_DATA_FORMAT, XI_RAW8);

	// Setting maxium possible downsampling rate
	xiSetParamInt(xiH, XI_PRM_DOWNSAMPLING, 2);
	
	/// host image ptr
	cv::Mat image(roi_height, roi_width, CV_8UC3, cv::Scalar(0));
	auto img_rgb_ptr = image.ptr<unsigned char>(0);
	
	cv::Mat image_8u(roi_height, roi_width, CV_8UC1, cv::Scalar(0));
	auto img_8u_ptr = image_8u.ptr<unsigned char>(0);
	
	/// cuda-visionwork api device ptr
	auto img_nvx_gpu_memory = createImageC3U8(512, 512, 3);
	unsigned char* visionwork_type_gpu24rgb_memory = (unsigned char*)img_nvx_gpu_memory.planes[0].dev_ptr;
	
	// Note:
	// The default parameters of each camera might be different in different API versions
	// In order to ensure that your application will have camera in expected state,
	// please set all parameters expected by your application to required value.

	
	printf("Starting acquisition...\n");
	xiStartAcquisition(xiH);
	
	char wait;
	unsigned char* rgb_pixel = nullptr;
	bool FIRST_FRAME = true;
	
	int *num_of_keypoints = new int; // test harris corner
	float * curr_keypoints_array = new float[keypoint_num * 2]();
	float * prev_keypoints_array = new float[keypoint_num * 2]();
							
	// for test mask
	auto img_nvx_mask_gpu_memory = createImageU8(512, 512);
	unsigned char* visionwork_type_gpu_mask_memory = (unsigned char*)img_nvx_mask_gpu_memory.planes[0].dev_ptr; 
	
	// make a mask image
	//unsigned char* gpu_memory_mask_img = nullptr;
	//init_device_memory(gpu_memory_mask_img, width * height);
	launch_kernal_image_mask(visionwork_type_gpu_mask_memory, 
							180, 150,
							350, 350,
							512, 512);
							
	copy_to_host_memory(img_8u_ptr, visionwork_type_gpu_mask_memory, 512 * 512 * 1);
							
	// Main processing loop
	while (ros::ok() && wait != 27){
		// getting new frame
		xiGetImage(xiH, 1000, &camera_image);
		auto time_start = Get_time();
		rgb_pixel = (unsigned char*)camera_image.bp;
		
		copy_to_device_memory(gpu_memory_raw8_img, rgb_pixel, 1032 * 772);
		//launch_kernal_image_debayer(gpu_memory_rgb24_img, gpu_memory_raw8_img, 1032, 772, 260, 130, 512, 512);
		
		// direct write into visionworks cuda memory
		launch_kernal_image_debayer(visionwork_type_gpu24rgb_memory, gpu_memory_raw8_img, 1032, 772, 260, 130, 512, 512);
		
		//unsigned char* device_ptr_camera_img = (unsigned char*)img_nvx_gpu_memory.planes[0].dev_ptr;
		
		if (FIRST_FRAME){
			// get top-level pyramid base pointer
			nvxcu_pitch_linear_image_t cu_frameGray = cu_currPyr_.levels[0];
			
			// convert rgb frame to grey image
			nvxcuColorConvert(&img_nvx_gpu_memory.base, &cu_frameGray.base, NVXCU_COLOR_SPACE_DEFAULT, NVXCU_CHANNEL_RANGE_FULL, &cu_exec_stream_target.base);
			
		
			nvxcuGaussianPyramid(&cu_currPyr_.base, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);


            nvxcuHarrisTrack(&cu_frameGray.base, &cu_currPts_.base, 0, nullptr,
                                              harris_k,
                                              harris_thresh,
                                              detector_cell_size,
                                              num_items_dev_ptr_, 
                                              &cu_keypoints_buf_, &cu_exec_stream_target.base);
            
            cudaStreamSynchronize(cu_exec_stream_target.stream);
                                     
            FIRST_FRAME = false;
        
			//unsigned char* cu_frameGray_ptr = (unsigned char*)cu_frameGray.planes[0].dev_ptr;
			//copy_to_host_memory(img_8u_ptr, cu_frameGray_ptr, 512 * 512 * 1);
        
			//unsigned char* cu_half_frameGray_ptr = (unsigned char*)cu_currPyr_.levels[2].planes[0].dev_ptr;
			//copy_to_host_memory(img_8u_ptr, cu_half_frameGray_ptr, 512 * 512 * 1 / 4);
			
			//cudaMemcpy(num_of_keypoints, cu_currPts_.num_items_dev_ptr, 4, cudaMemcpyDeviceToHost); //this number is limited
			//cudaMemcpy(&keypoints_array[0], cu_currPts_.dev_ptr, 4 * 2 * (*num_of_keypoints), cudaMemcpyDeviceToHost);
			
			//std::cout << " p0 corner's number : "<< *p0 << std::endl;
			//std::cout << " p1 corner's number : "<< *p1 << std::endl;
			
			/// opencv draw keypoints
			/**/
			//for (int i = 0; i != (*p); i++){
				//cv::circle(image_8u, cv::Point(keypoints_array[i * 2], keypoints_array[i * 2 + 1]), 1, cv::Scalar(0,0,255), -1);
				//cv::circle(image_8u, cv::Point(keypoints_array[i * 2], keypoints_array[i * 2 + 1]), 8, cv::Scalar(0,0,255 ));
			//}
		}
		
		// Processing LK algorithm
		// Swap buffers
		// TODO : check the speed of cudaMemcopy function
        std::swap(cu_currPts_, cu_prevPts_);
        std::swap(cu_currPyr_, cu_prevPyr_);

        // Main processing

        nvxcu_image_t * cu_frameGray = &cu_currPyr_.levels[0].base;

        nvxcuColorConvert(&img_nvx_gpu_memory.base, cu_frameGray, NVXCU_COLOR_SPACE_DEFAULT, NVXCU_CHANNEL_RANGE_FULL, &cu_exec_stream_target.base);

        nvxcuGaussianPyramid(&cu_currPyr_.base, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);

        // copy cu_prevPts_ into cu_kp_curr_list_ for an initial estimation
        {
            cudaMemcpyAsync(cu_kp_curr_list_.num_items_dev_ptr, cu_prevPts_.num_items_dev_ptr,
                                                  sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                                                  cu_exec_stream_target.stream);
            cudaMemcpyAsync(cu_kp_curr_list_.dev_ptr, cu_prevPts_.dev_ptr,
                                                  cu_prevPts_.base.capacity * sizeof(nvxcu_point2f_t),
                                                  cudaMemcpyDeviceToDevice, cu_exec_stream_target.stream);
        }

        nvxcuOpticalFlowPyrLK(&cu_prevPyr_.base, &cu_currPyr_.base,
                              &cu_prevPts_.base, &cu_kp_curr_list_.base,
                              NVXCU_TERM_CRITERIA_BOTH,
                              0.01f,
                              lk_num_iters,  //lk_num_iters
                              lk_win_size,  //lk_win_size
                              0, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);

        // Corner track node
        nvxcuHarrisTrack(cu_frameGray, &cu_currPts_.base, 
						&img_nvx_mask_gpu_memory.base, // mask 
						&cu_kp_curr_list_.base, 
						harris_k,
						harris_thresh,
						detector_cell_size,
						num_items_dev_ptr_, 
						&cu_keypoints_buf_, &cu_exec_stream_target.base);
        

        cudaStreamSynchronize(cu_exec_stream_target.stream);
		
		// get prev keyPoints
		cudaMemcpy(num_of_keypoints, cu_prevPts_.num_items_dev_ptr, 4, cudaMemcpyDeviceToHost); //this number is limited
		cudaMemcpy(&prev_keypoints_array[0], cu_prevPts_.dev_ptr, 4 * 2 * (*num_of_keypoints), cudaMemcpyDeviceToHost);
		
		// get curr keyPoints
		cudaMemcpy(&curr_keypoints_array[0], cu_kp_curr_list_.dev_ptr, 4 * 2 * (*num_of_keypoints), cudaMemcpyDeviceToHost);
		
		copy_to_host_memory(img_rgb_ptr, visionwork_type_gpu24rgb_memory, 512 * 512 * 3);
		
		// draw optical flow
		for (int i = 0; i != (*num_of_keypoints); i++){
			//cv::circle(image, cv::Point(prev_keypoints_array[i * 2], prev_keypoints_array[i * 2 + 1]), 1, cv::Scalar(0,255,0), -1);
			//cv::circle(image, cv::Point(prev_keypoints_array[i * 2], prev_keypoints_array[i * 2 + 1]), 8, cv::Scalar(0,255,0));
			
			//cv::circle(image, cv::Point(curr_keypoints_array[i * 2], curr_keypoints_array[i * 2 + 1]), 1, cv::Scalar(0,0,255), -1);
			//cv::circle(image, cv::Point(curr_keypoints_array[i * 2], curr_keypoints_array[i * 2 + 1]), 8, cv::Scalar(0,0,255));
			
			
			// TODO : make residual robust
			auto resudual = (prev_keypoints_array[i * 2] - curr_keypoints_array[i * 2]) * (prev_keypoints_array[i * 2] - curr_keypoints_array[i * 2]) + (prev_keypoints_array[i * 2 + 1] - curr_keypoints_array[i * 2 + 1]) * (prev_keypoints_array[i * 2 + 1] - curr_keypoints_array[i * 2 + 1]);
			//std::cout<<"residual ["<<i<<"] :"<< resudual <<std::endl;
			
			if (resudual < 100){
				cv::arrowedLine(image, 
								cv::Point(prev_keypoints_array[i * 2], prev_keypoints_array[i * 2 + 1]), 
								cv::Point(curr_keypoints_array[i * 2], curr_keypoints_array[i * 2 + 1]),
								cv::Scalar(255,0,255), // color
								3,  //thickness
								8,  //line_type
								0,  //shift
								1); //tipLength
			}
		}
		
		
		
		auto time_finish = Get_time() - time_start;
		std::cout<<"operation time epased : "<<time_finish <<" [ms]"<<std::endl;	
		
		
		cv::imshow("Xiema camera image", image_8u);
		cv::imshow("Xiema camera image1", image);
		wait = cv::waitKey(1);
	}
	
	printf("Stopping acquisition...\n");
	xiStopAcquisition(xiH);
	xiCloseDevice(xiH);
	
	/*
	std::ofstream myfile;
	myfile.open ("400Hz_img_test.txt");
	myfile << image<< std::endl;
	myfile.close();*/
	//cv::imwrite("RAW8_IMG.jpg", image);
	
	free_device_memory(gpu_memory_raw8_img);
	releaseImageU8(&img_nvx_mask_gpu_memory);
	
	cudaFree(num_items_dev_ptr_);
	delete[] curr_keypoints_array;
	delete[] prev_keypoints_array;
	
	//
    // Release NVXCU objects
    //

    for (nvxcu_tmp_buf_t * buf : { &cu_gauss_pyr_buf_, &cu_keypoints_buf_ }){
		if (buf->dev_ptr != nullptr) {
			cudaFree(buf->dev_ptr);
            buf->dev_ptr = nullptr;
        }

        if (buf->host_ptr != nullptr) {
        cudaFreeHost(buf->host_ptr);
        buf->host_ptr = nullptr;
        }
    }

    for (nvxcu_plain_array_t * array : { &cu_prevPts_, &cu_prevPts_, &cu_kp_curr_list_ })
    {
		releaseArray(array);
    }

    for (nvxcu_pitch_linear_pyramid_t * pyramid : { &cu_prevPyr_, &cu_currPyr_ })
    {
		releasePyramid(pyramid);
    }

    //
    // Release the CUDA stream
    //

    cudaStreamDestroy(cu_exec_stream_target.stream);
    cu_exec_stream_target.stream = NULL;
	
	return 0;
}
