#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sys/time.h>

// cuda kernal wapper
#include <CUDA/cuda_kernal_warpper.h>

static inline double Get_time()
{
    struct timeval tp;
    struct timezone tzp;
    int i = gettimeofday(&tp, &tzp);
    return (((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6) * 1000);
}

/* a program for test gpu-based redunction program */
int main(){
	
	int image_width = 512;
	int image_height = 512;

	// test cuda kernal module
	// init cuda device
	init_cuda_device(0);
	
	// memory used for cuda kernal
	float* device_memory_matrix_in = nullptr;
	float* device_memory_matrix_out = nullptr;
	
	float* test_num = new float[image_width * image_height];
	for(int i = 0; i != image_width * image_height; i++){
		test_num[i] = 2.5;
	}  
		
	// init the device memory
	init_device_memory(device_memory_matrix_in, image_height * image_width * sizeof(float));
	init_device_memory(device_memory_matrix_out, image_height * image_width * sizeof(float));
	
	// set mask image to 1
	//set_device_memory(device_memory_matrix_in, 1, image_height * image_width * sizeof(float));
	copy_to_device_memory(device_memory_matrix_in, test_num, image_height * image_width * sizeof(float));
	
	//cublasHandle_t handle;
	//cublasCreate_v2(&handle);
	{
	
	auto time_start = Get_time();
	// call cuda kernals
	cuda_device_synchronize();
	//launch_kernal_matrix_reduction(device_memory_matrix_in, device_memory_matrix_in, image_width * image_height);
	launch_kernal_reduction6(device_memory_matrix_out, device_memory_matrix_in, image_width * image_height);
	//cublas_mulTransposed(device_memory_matrix_in, device_memory_matrix_in, device_memory_matrix_out, handle);
	cuda_device_synchronize();
	auto time_finish = Get_time() - time_start;
	std::cout<<"image binary time cost : "<<time_finish<<" [ms]"<<std::endl;
	//delete[] roi;
	}
	
	// host matrix
	/*
	float* host_matrix = new float(0.0);
	copy_to_host_memory(host_matrix, device_memory_matrix_out, sizeof(float));*/
	
	cv::Mat host_matrix;
	host_matrix.create(512, 512, CV_32FC1);
	auto host_matrix_ptr = host_matrix.ptr<float>(0);
	copy_to_host_memory(host_matrix_ptr, device_memory_matrix_out, image_width * image_width * sizeof(float));
	
	// finishilize cuda deivce
	free_device_memory(device_memory_matrix_in);
	free_device_memory(device_memory_matrix_out);
	
	// reset cuda device
	reset_cuda_device();
	
	// visulize result
	//std::cout<<"sum of matrix is : "<<host_matrix<<std::endl;
	//std::cout<<dt_image_result<<std::endl;
	std::ofstream myfile;
	myfile.open ("result_reduct.txt");
	myfile << "reduction result : "<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl<<std::endl;
	myfile <<host_matrix<<std::endl; 

	myfile.close();
	//cv::imshow("ori_image", image_);
	//cv::waitKey(0);
	
	return 0;
}
