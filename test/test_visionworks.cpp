#include <CUDA/cuda_kernal_warpper.h> // cuda kernal warpper

#include <VX/vx.h> //visionworks vx
#include <NVX/nvx.h> //visionworks ncu
#include <NVX/nvxcu.h> // visionworks CU data type

#include <opencv2/opencv.hpp> //opencv

#include <ros/ros.h>

#include <sys/time.h>
nvxcu_pitch_linear_image_t createImageU8(uint32_t width, uint32_t height, int channel_num = 1){
    void *dev_ptr = NULL;
    size_t pitch = 0;
    cudaMallocPitch(&dev_ptr, &pitch, width * sizeof(uint8_t) * channel_num, height);
    nvxcu_pitch_linear_image_t image;
    image.base.image_type = NVXCU_PITCH_LINEAR_IMAGE;
    image.base.format = NVXCU_DF_IMAGE_U8;
    image.base.width = width;
    image.base.height = height;
    image.planes[0].dev_ptr = dev_ptr;
    image.planes[0].pitch_in_bytes = pitch;
    return image;
}

nvxcu_plain_array_t createArrayKeyPoint(uint32_t capacity)
{
    void *dev_ptr = NULL;
    cudaMalloc(&dev_ptr, capacity * sizeof(nvxcu_keypoint_t));
    uint32_t *num_items_dev_ptr = NULL;
    cudaMalloc((void **)&num_items_dev_ptr, sizeof(uint32_t));
    nvxcu_plain_array_t arr;
    arr.base.array_type = NVXCU_PLAIN_ARRAY;
    arr.base.item_type = NVXCU_TYPE_KEYPOINT;
    arr.base.capacity = capacity;
    arr.dev_ptr = dev_ptr;
    arr.num_items_dev_ptr = num_items_dev_ptr;
    return arr;
}

//----------------------------------------------------------------------

int main(int argc, char** argv){
	ros::init(argc, argv, "test_visionworks_node");
	ros::NodeHandle node;
	
	//ros::init(argc, argv, "test_visionworks_node");
	
	// load test img
	cv::Mat test_img = cv::imread("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/test/test_data_02/img_gray_30.jpg", 0);
	auto ptr_test_img = test_img.ptr<unsigned char>(0);
	
	// host img
	cv::Mat host_img(512, 512, CV_8UC1);
    auto ptr_host_img = host_img.ptr<unsigned char>(0);
    
	// test visionworks api
	auto img_nvx_gpu_memory = createImageU8(512, 512, 1);
	unsigned char* gpu_memory = (unsigned char*)img_nvx_gpu_memory.planes[0].dev_ptr;
	
	copy_to_device_memory(gpu_memory, ptr_test_img, 512 * 512 * 1);
	
	// test Visionworks CUDA API
	/// stream and border objects
	nvxcu_stream_exec_target_t exec_target;
    exec_target.base.exec_target_type = NVXCU_STREAM_EXEC_TARGET;
    cudaStreamCreate(&exec_target.stream);
    cudaGetDeviceProperties(&exec_target.dev_prop, 0);
    
    nvxcu_border_t border;
    border.mode = NVXCU_BORDER_MODE_REPLICATE;
    
    /// allocate temporary buffers
    nvxcu_tmp_buf_size_t harris_buf_size = nvxcuHarrisCorners_GetBufSize(img_nvx_gpu_memory.base.width, img_nvx_gpu_memory.base.height,
                                                                         NVXCU_DF_IMAGE_U8,
                                                                         3.0f /*min_distance*/,
                                                                         3 /*gradient_size*/,
                                                                         3 /*block_size*/,
                                                                         NVXCU_TYPE_KEYPOINT, 1000u,
                                                                         &border,
                                                                         &exec_target.dev_prop);
	/// prepare buf objects
	nvxcu_tmp_buf_size_t final_buf_size;
    final_buf_size.dev_buf_size = harris_buf_size.dev_buf_size;
    final_buf_size.host_buf_size = harris_buf_size.host_buf_size;
                
                
	nvxcu_tmp_buf_t tmp_buf = {NULL, NULL};
    if (final_buf_size.dev_buf_size > 0){
        cudaMalloc(&tmp_buf.dev_ptr, final_buf_size.dev_buf_size);
    }
    if (final_buf_size.host_buf_size > 0)
    {
        cudaMallocHost(&tmp_buf.host_ptr, final_buf_size.host_buf_size);
    }
    
    
    /// create array object
	auto ref_features = createArrayKeyPoint(1000u);
	
	uint32_t *num_corners_dev_ptr = NULL;
    cudaMalloc((void **)&num_corners_dev_ptr, sizeof(uint32_t));
	int *p = new int;
	// performance test
	timespec ts, tf;
	
	while(ros::ok()){
		clock_gettime(CLOCK_REALTIME, &ts);
		
		/// call visionworks cuda primitives
		nvxcuHarrisCorners(&img_nvx_gpu_memory.base,
						0.00004f /*strength_thresh*/,
						3.0f /*min_distance*/,
						0.005f /*sensitivity*/,
						3 /*gradient_size*/,
						3 /*block_size*/,
						&ref_features.base,
						num_corners_dev_ptr,
						&tmp_buf,
						&border,
						&exec_target.base);
		
		cuda_device_synchronize();
		
		clock_gettime(CLOCK_REALTIME, &tf);
		std::cout << "time elapsed :"<< (tf.tv_nsec -  ts.tv_nsec ) * 1e-6 << "[ms]" <<std::endl;
		
		cudaMemcpy(p, num_corners_dev_ptr, 4, cudaMemcpyDeviceToHost);
		std::cout << "corner's number : "<< *p << std::endl;
	}
	copy_to_host_memory(ptr_host_img, gpu_memory, 512 * 512 * 1);
	
	
	cv::imshow("host img", host_img);
	cv::waitKey(0);
	
	// clean up
	free_device_memory(gpu_memory);
	cudaFree(num_corners_dev_ptr);
	cudaFree(tmp_buf.dev_ptr);
	cudaFreeHost(tmp_buf.host_ptr);
	
	return 0;
}
