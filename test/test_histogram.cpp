#include <timer/timer.h>

#include <pwp3d/histogram.h>

#include <opencv2/opencv.hpp>

#include <fstream>

int main(){
	cv::Mat image = cv::imread("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/test/test_h1.png");
	cv::Mat mask_image = cv::imread("/home/ubuntu-mate/catkin_research/src/pwp3d_perception/test/test_h1.png", 0);
	
	unsigned char* rgb_image_ptr = image.ptr<unsigned char>(0);
	unsigned char* mask_image_ptr = mask_image.ptr<unsigned char>(0);
	
	float* f = nullptr;
	float* b = nullptr;
	//f.create(image.rows, image.cols, CV_32FC1);
	//b.create(image.rows, image.cols, CV_32FC1);
	
	histogram his(3, 32);
	{
		for(int i = 0; i < 300; i++){
		auto time_start = Get_time();
		his.Build_histogram(rgb_image_ptr, mask_image_ptr, image.rows, image.cols);
		his.Update_histogram();
		his.clear_buffer();
		f = his.normalised_f;
		b = his.normalised_b;
		
		auto time_finish = Get_time() - time_start;
		std::cout<<"operation time epased : "<<time_finish<<" [ms]"<<std::endl;
		}
		
		float ii = 0.0f;
		// write to file
		std::ofstream myfile;
		myfile.open ("histogram_result.txt");
		myfile << "Normalized f : "<<std::endl;
		for(int i = 0; i < 32*32*32;i++)
			if (b[i]!=0){
				ii += b[i];
				myfile << b[i] <<std::endl;
			}
		myfile.close();
		
		
		
	}
	return 0;
}
