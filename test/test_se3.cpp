#include <TooN/se3.h>
#include <math/twist_exp.h>
#include <cmath>
#include <timer/timer.h>

using namespace TooN;
using namespace std;

int main(){ 
    const int num = 100;
    bool n = 1;
    auto toon_start_t = Get_time();
    for(int i = 0; i != num; i++){
	    Vector<6> v1 = makeVector(0.4, 0, 0.1, 0, 1.57, 0);
	    SE3<> se = SE3<>::exp(v1);
	    if (n){
	        cout << "exp from TooN : "<<endl;
	        cout << se <<endl;
	        n = 0;
	    }
	}
	auto toon_finish_t = Get_time();
	cout << "TooN's cost time : "<<1000 * (toon_finish_t - toon_start_t) / num <<endl;
	
	n = 1;
	auto opencv_start_t = Get_time();
	for(int i = 0; i != num; i++){
	    cv::Matx61f v1 = cv::Matx61f(0, 1.57, 0, 0.4, 0, 0.1);
	    auto T = twist_exp(v1);
	    if (n){
	        cout << "exp from OpenCV : "<<endl;
	        cout << T <<endl;
	        n = 0;
	    }
	}
	auto opencv_finish_t = Get_time();
	cout << "opencv's cost time : "<<1000 * (opencv_finish_t - opencv_start_t) / num <<endl;
}

