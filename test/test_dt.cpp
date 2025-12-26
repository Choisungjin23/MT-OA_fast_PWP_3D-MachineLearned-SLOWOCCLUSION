// c++
#include <fstream>
#include <iostream>

// ros
#include <ros/ros.h>

// opencv
#include <opencv2/opencv.hpp>

// glfw3 warpper
#include <opengl/glfw_window.h>


// cuda kernal warpper
#include <CUDA/cuda_kernal_warpper.h>

// cuda opengl interop
#include <cuda.h>
#include <cuda_runtime.h>

static inline double Get_time()
{
    struct timeval tp;
    struct timezone tzp;
    int i = gettimeofday(&tp, &tzp);
    return (((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6) * 1000);
}
  
int image_height = 512;
int image_width = 512;

int main(int argc, char** argv){
	
	ros::init(argc, argv, "pwp3d_node");
	ros::NodeHandle nh;
	
	// init cuda device
	init_cuda_device(0);
	
	// CPU memory pointer of test img
	cv::Mat camera_image = cv::imread("/home/cspc/catkin_ws/src/pwp3d_perception/test/test_img.jpg", 0);
	std::cout<<"mat.channels() : "<< camera_image.channels() <<std::endl;
	auto camera_image_ptr = camera_image.ptr<unsigned char>(0);
	
	// GPU memory pointer
	unsigned char* gpu_device_memory_test_img = nullptr;
	unsigned char* gpu_device_memory_contour_img = nullptr;
	
	unsigned char* gpu_device_memory_bgr_img = nullptr;
	
	float* gpu_device_memory_dt_result = nullptr;
	int* gpu_device_memory_dt_result_pos_x = nullptr;
	int* gpu_device_memory_dt_result_pos_y = nullptr;
		
	// init the device memory
	init_device_memory(gpu_device_memory_test_img, image_height * image_width * 1);
	init_device_memory(gpu_device_memory_contour_img, image_height * image_width * 1);
	init_device_memory(gpu_device_memory_bgr_img, image_height * image_width * 3);
	init_device_memory(gpu_device_memory_dt_result, image_height * image_width * sizeof(float));
	init_device_memory(gpu_device_memory_dt_result_pos_x, image_height * image_width * sizeof(int));
	init_device_memory(gpu_device_memory_dt_result_pos_y, image_height * image_width * sizeof(int));
	
	// update camera image to gpu 
	copy_to_device_memory(gpu_device_memory_test_img, camera_image_ptr, image_height * image_width * 1);
	
	auto time_start = Get_time();
	
	launch_kernal_image_binary_single_channel(gpu_device_memory_test_img, gpu_device_memory_test_img, 512, 512, 10);
	
	launch_kernal_image_contour(gpu_device_memory_contour_img, gpu_device_memory_test_img, 512, 512);
	
	launch_raycast_sdf_kernal(gpu_device_memory_dt_result, gpu_device_memory_dt_result_pos_x, gpu_device_memory_dt_result_pos_y,
										gpu_device_memory_test_img, gpu_device_memory_contour_img, 512, 512);
										
	launch_kernal_dt_visualization(gpu_device_memory_bgr_img, gpu_device_memory_dt_result, gpu_device_memory_contour_img, gpu_device_memory_test_img, 512, 512);
	// call GPU kernal
	// call gpu kernal to binary the image_mask(test pass)
	//launch_kernal_image_binary(cuda_data.device_memory_mask_binary_image, cuda_data.device_memory_gl_cuda_interop_color_memory, cuda_data.device_memory_total_pixel_f_and_b, CAMERA_IMAGE_WIDTH, CAMERA_IMAGE_HEIGHT, 10);
	// 1.6 [ms]
	/**/
	
	// call gpu kernal to calculate distance-transfrom of image_mask(test pass)
	
	cuda_device_synchronize();
    auto time_finish = Get_time() - time_start;
	std::cout<<"dt process time cost : "<<time_finish<<" [ms]"<<std::endl;
	
    /////////////////////////////////////////
    /////// Result Visualization ////////////
    /////////////////////////////////////////
    cv::Mat contour_image;
	contour_image.create(image_height, image_width, CV_8UC1);
	auto contour_image_ptr = contour_image.ptr<unsigned char>(0);
	copy_to_host_memory(contour_image_ptr, gpu_device_memory_contour_img, 512 * 512 * 1);
	
	cv::Mat bgr_image;
	bgr_image.create(image_height, image_width, CV_8UC3);
	auto bgr_image_ptr = bgr_image.ptr<unsigned char>(0);
	copy_to_host_memory(bgr_image_ptr, gpu_device_memory_bgr_img, 512 * 512 * 3);
	
    cv::Mat dt_result_image;
	dt_result_image.create(image_height, image_width, CV_32FC1);
	auto dt_result_image_ptr = dt_result_image.ptr<float>(0);
	copy_to_host_memory(dt_result_image_ptr, gpu_device_memory_dt_result, 512 * 512 * 4);
	
	cv::Mat dt_result_pos_x;
	dt_result_pos_x.create(image_height, image_width, CV_32SC1);
	auto dt_result_pos_x_ptr = dt_result_pos_x.ptr<int>(0);
	copy_to_host_memory(dt_result_pos_x_ptr, gpu_device_memory_dt_result_pos_x, 512 * 512 * 4);
	
	cv::Mat dt_result_pos_y;
	dt_result_pos_y.create(image_height, image_width, CV_32SC1);
	auto dt_result_pos_y_ptr = dt_result_pos_y.ptr<int>(0);
	copy_to_host_memory(dt_result_pos_y_ptr, gpu_device_memory_dt_result_pos_y, 512 * 512 * 4);
	
	
	cv::imshow("read img", camera_image);
	cv::imshow("contour img", contour_image);
	cv::imshow("dt img", dt_result_image);
	cv::imshow("dt bgr_image_ptr", bgr_image);
	cv::waitKey(0);
	/*
	cv::imwrite("dt_result.jpg", dt_result_image);
	*/
	std::ofstream myfile;
	myfile.open ("dt_result.txt");
	//myfile << "dt result (" << image_roi[0] << "," << image_roi[1] <<") , (" << image_roi[2] << "," <<image_roi[3] << ") : " << std::endl;
	myfile << dt_result_image<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl;
	//myfile << "result pos x : " << std::endl;
	//myfile << dt_result_pos_x<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl<< std::endl;
	//myfile << "result pos y : " << std::endl;
	//myfile << dt_result_pos_y<< std::endl;
	myfile.close();
	return 0;
}


