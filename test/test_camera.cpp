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

int main(int argc, char** argv){
	ros::init(argc, argv, "xiema_camera_node");
	ros::NodeHandle node;
	
	// image parameter
	int width = 1032;
	int height = 772;
	
	int roi_width = 512;
	int roi_height = 512;
	
	// gpu memory set-up
	init_cuda_device(0);
	
	unsigned char* gpu_memory_raw8_img = nullptr;
	unsigned char* gpu_memory_rgb24_img = nullptr;
	
	init_device_memory(gpu_memory_raw8_img, width * height);
	init_device_memory(gpu_memory_rgb24_img, roi_width * roi_height * 3);
	
	// camera setup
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
	int Xiema_camera_fps = 50;
	xiSetParamInt(xiH,XI_PRM_ACQ_TIMING_MODE, XI_ACQ_TIMING_MODE_FRAME_RATE_LIMIT);
	xiSetParamInt(xiH, XI_PRM_FRAMERATE, Xiema_camera_fps);
	xiSetParamInt(xiH, XI_PRM_EXPOSURE, 1000000 / Xiema_camera_fps); // 400Hz
	xiSetParamInt(xiH, XI_PRM_IMAGE_DATA_FORMAT, XI_RAW8);

	// Setting maxium possible downsampling rate
	xiSetParamInt(xiH, XI_PRM_DOWNSAMPLING, 2);
	
	////////////////////////////////////////
	cv::Mat image(roi_height, roi_width, CV_8UC3, cv::Scalar(0));
	auto img_ptr = image.ptr<unsigned char>(0);
	
	// Note:
	// The default parameters of each camera might be different in different API versions
	// In order to ensure that your application will have camera in expected state,
	// please set all parameters expected by your application to required value.

	
	printf("Starting acquisition...\n");
	xiStartAcquisition(xiH);
	
	char wait;
	while (ros::ok() && wait != 27){
		auto time_start = Get_time();
		// getting image from camera (5ms delay per image)
		xiGetImage(xiH, 1000, &camera_image);
		unsigned char* rgb_pixel = (unsigned char*)camera_image.bp;
		
	
		copy_to_device_memory(gpu_memory_raw8_img, rgb_pixel, 1032 * 772);
		launch_kernal_image_debayer(gpu_memory_rgb24_img, gpu_memory_raw8_img, 1032, 772, 260, 130, 512, 512);
		copy_to_host_memory(img_ptr, gpu_memory_rgb24_img, 512 * 512 * 3);
		
		auto time_finish = Get_time() - time_start;
		std::cout<<"operation time epased : "<<time_finish <<" [ms]"<<std::endl;
		
		
		//printf("Image %d (%dx%d) received from camera. First pixel value: %d\n", images, (int)image.width, (int)image.height, pixel);
	
	
		cv::imshow("Xiema camera image", image);
		wait = cv::waitKey(0);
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
	free_device_memory(gpu_memory_rgb24_img);
	
	return 0;
}
