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
	unsigned char* gpu_memory_8u_img = nullptr;
	unsigned char* gpu_memory_hafl_rgb24_img = nullptr;
	
	init_device_memory(gpu_memory_raw8_img, width * height);
	init_device_memory(gpu_memory_8u_img, 512 * 512);
	init_device_memory(gpu_memory_rgb24_img, 512 * 512 * 3);
	init_device_memory(gpu_memory_hafl_rgb24_img, 512 * 512 * 3);
	
	/// Camera param
	int Xiema_camera_fps = 100;
	
	/// visionworks cuda api setup
	auto image_grey = createImageU8(512, 512);
	unsigned char* device_image_grey_memory_ptr = (unsigned char*)image_grey.planes[0].dev_ptr;
	
	// keypoint param
	auto pyramid_level = 3;
	
	// Format for current frames
    uint32_t width_ = roi_width;
    uint32_t height_ = roi_height;

    // Pyramids for two successive frames
    nvxcu_pitch_linear_pyramid_t cu_currPyr_;
    nvxcu_pitch_linear_pyramid_t cu_currPyr_g;
    nvxcu_pitch_linear_pyramid_t cu_currPyr_b;
    
    cu_currPyr_ = create_rgb_PyramidScale(width_, height_, pyramid_level);
    cu_currPyr_g = create_rgb_PyramidScale(width_, height_, pyramid_level);
    cu_currPyr_b = create_rgb_PyramidScale(width_, height_, pyramid_level);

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
    
    nvxcu_tmp_buf_t cu_gauss_pyr_buf_g;
    nvxcu_tmp_buf_size_t cu_gauss_pyr_buf_gsize = nvxcuGaussianPyramid_GetBufSize(width_, height_, pyramid_level,
																				NVXCU_SCALE_PYRAMID_HALF, &cu_border_, &cu_exec_stream_target.dev_prop);

    cu_gauss_pyr_buf_g.host_ptr = nullptr;
    cu_gauss_pyr_buf_g.dev_ptr = nullptr;
        
    if (cu_gauss_pyr_buf_gsize.host_buf_size != 0) {
		cudaMallocHost(&cu_gauss_pyr_buf_g.host_ptr, cu_gauss_pyr_buf_gsize.host_buf_size);
    }
    if (cu_gauss_pyr_buf_gsize.dev_buf_size != 0) {
		cudaMalloc(&cu_gauss_pyr_buf_g.dev_ptr, cu_gauss_pyr_buf_gsize.dev_buf_size);
    }
    
    nvxcu_tmp_buf_t cu_gauss_pyr_buf_b;
    nvxcu_tmp_buf_size_t cu_gauss_pyr_buf_bsize = nvxcuGaussianPyramid_GetBufSize(width_, height_, pyramid_level,
																				NVXCU_SCALE_PYRAMID_HALF, &cu_border_, &cu_exec_stream_target.dev_prop);

    cu_gauss_pyr_buf_b.host_ptr = nullptr;
    cu_gauss_pyr_buf_b.dev_ptr = nullptr;
        
    if (cu_gauss_pyr_buf_bsize.host_buf_size != 0) {
		cudaMallocHost(&cu_gauss_pyr_buf_b.host_ptr, cu_gauss_pyr_buf_bsize.host_buf_size);
    }
    if (cu_gauss_pyr_buf_bsize.dev_buf_size != 0) {
		cudaMalloc(&cu_gauss_pyr_buf_b.dev_ptr, cu_gauss_pyr_buf_bsize.dev_buf_size);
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
	
	cv::Mat image2(roi_height, roi_width, CV_8UC3, cv::Scalar(0));
	auto img_rgb_ptr2 = image2.ptr<unsigned char>(0);
	
	cv::Mat image_8u(roi_height, roi_width, CV_8UC1, cv::Scalar(0));
	auto img_8u_ptr = image_8u.ptr<unsigned char>(0);
	
	cv::Mat image_rgb_half(256, 256, CV_8UC1, cv::Scalar(0));
	auto image_rgb_half_ptr = image_rgb_half.ptr<unsigned char>(0);
	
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
							
	// for test mask
	auto img_nvx_mask_gpu_memory = createImageU8(512, 512);
	unsigned char* visionwork_type_gpu_mask_memory = (unsigned char*)img_nvx_mask_gpu_memory.planes[0].dev_ptr; 
							
	// Main processing loop
	while (ros::ok() && wait != 27){
		// getting new frame
		xiGetImage(xiH, 1000, &camera_image);
		
		auto time_start = Get_time();
		rgb_pixel = (unsigned char*)camera_image.bp;
		
		copy_to_device_memory(gpu_memory_raw8_img, rgb_pixel, 1032 * 772);
		
		
		unsigned char* cu_frame_r = (unsigned char*)cu_currPyr_.levels[0].planes[0].dev_ptr;
		unsigned char* cu_frame_g = (unsigned char*)cu_currPyr_g.levels[0].planes[0].dev_ptr;
		unsigned char* cu_frame_b = (unsigned char*)cu_currPyr_b.levels[0].planes[0].dev_ptr;
		
		launch_kernal_image_debayer(gpu_memory_rgb24_img, gpu_memory_raw8_img, 1032, 772, 260, 130, 512, 512);
		launch_kernal_copy_into_visionwork_rgb_plane(gpu_memory_rgb24_img, cu_frame_r, cu_frame_g, cu_frame_r);

        nvxcuGaussianPyramid(&cu_currPyr_.base, &cu_gauss_pyr_buf_, &cu_border_, &cu_exec_stream_target.base);    
        nvxcuGaussianPyramid(&cu_currPyr_g.base, &cu_gauss_pyr_buf_g, &cu_border_, &cu_exec_stream_target.base);
        nvxcuGaussianPyramid(&cu_currPyr_b.base, &cu_gauss_pyr_buf_b, &cu_border_, &cu_exec_stream_target.base);
        
        unsigned char* cu_frame_r_level1 = (unsigned char*)cu_currPyr_.levels[1].planes[0].dev_ptr;
        unsigned char* cu_frame_g_level1 = (unsigned char*)cu_currPyr_g.levels[1].planes[0].dev_ptr;
        unsigned char* cu_frame_b_level1 = (unsigned char*)cu_currPyr_b.levels[1].planes[0].dev_ptr;
        
        launch_kernal_combine_rgb_channel(visionwork_type_gpu24rgb_memory, cu_frame_r_level1, cu_frame_g_level1, cu_frame_b_level1);
        
        nvxcuColorConvert(&img_nvx_gpu_memory.base, &image_grey.base, NVXCU_COLOR_SPACE_DEFAULT, NVXCU_CHANNEL_RANGE_FULL, &cu_exec_stream_target.base);
		
		//copy_to_host_memory(img_rgb_ptr, visionwork_type_gpu24rgb_memory, 256 * (512) * 3);
		//copy_to_host_memory(img_8u_ptr, device_image_grey_memory_ptr, 256 * (512) * 1);
		
		//copy_to_host_memory(img_rgb_ptr2, gpu_memory_rgb24_img, 512 * 512 * 3);
		cuda_device_synchronize();
		
		auto time_finish = Get_time() - time_start;
		std::cout<<"operation time epased : "<<time_finish <<" [ms]"<<std::endl;	
		
		cv::imshow("Xiema camera image1", image);
		cv::imshow("grey image", image_8u);
		cv::imshow("Xiema camera image_ori", image2);
		wait = cv::waitKey(1);
	}
	
	printf("Stopping acquisition...\n");
	xiStopAcquisition(xiH);
	xiCloseDevice(xiH);
	
	free_device_memory(gpu_memory_raw8_img);
	releaseImageU8(&img_nvx_mask_gpu_memory);
	
	//
    // Release NVXCU objects
    //

    for (nvxcu_tmp_buf_t * buf : { &cu_gauss_pyr_buf_ }){
		if (buf->dev_ptr != nullptr) {
			cudaFree(buf->dev_ptr);
            buf->dev_ptr = nullptr;
        }

        if (buf->host_ptr != nullptr) {
        cudaFreeHost(buf->host_ptr);
        buf->host_ptr = nullptr;
        }
    }


    for (nvxcu_pitch_linear_pyramid_t * pyramid : { &cu_currPyr_ })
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
