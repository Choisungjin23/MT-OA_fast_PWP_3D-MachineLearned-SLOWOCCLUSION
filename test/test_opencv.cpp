// ros
#include <ros/ros.h>

// opencv
#include <opencv2/opencv.hpp>

// glm math
#include <glm/glm.hpp>

using namespace std;

int main(int argc, char** argv){
	
	ros::init(argc, argv, "test_model_node");
	ros::NodeHandle nh;
	
	cv::Mat m(3,3,CV_32FC1,0.0f);
	auto m_ptr = m.ptr<float>(0);
	m.at<float>(1,0) = 2;
	m.at<float>(2,1) = 1232;
	cout << m << endl;
	
	
	cout << m_ptr[3] << endl;
	cout << m_ptr[7] << endl;
	return 0;
}
