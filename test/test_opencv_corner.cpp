#include <opencv2/opencv.hpp> //opencv

using namespace cv;
using namespace std;
 
int
main (int argc, char **argv)
{
  // (1)load a specified file as a 3-channel color image
  const char *imagename = argc > 1 ? argv[1] : "";
  Mat eigen_img = imread(imagename);
  if(!eigen_img.data)
    return -1;
  Mat harris_img = eigen_img.clone();
  Mat fast_img = eigen_img.clone();
 
  // (2)convert to a grayscale image and normalize it
  Mat gray_img;
  cvtColor(eigen_img, gray_img, CV_BGR2GRAY);
  normalize(gray_img, gray_img, 0, 255, NORM_MINMAX);
 
  // (3)detect and draw strong corners on the image based on Eigen Value
  
  vector<Point2f> corners;
  vector<Point2f>::iterator it_corner = corners.begin();
  /*
  goodFeaturesToTrack(gray_img, corners, 80, 0.01, 5);
  vector<Point2f>::iterator it_corner = corners.begin();
  for(; it_corner!=corners.end(); ++it_corner) {
    circle(eigen_img, Point(it_corner->x, it_corner->y), 1, Scalar(0,200,255), -1);
    circle(eigen_img, Point(it_corner->x, it_corner->y), 8, Scalar(0,200,255));
  }*/
 
  // (4)detect and draw strong corners on the image using Harris detector
  goodFeaturesToTrack(gray_img, corners, 120, 0.001, 5, Mat(), 5, true);
  it_corner = corners.begin();
  for(; it_corner!=corners.end(); ++it_corner) {
    circle(harris_img, Point(it_corner->x, it_corner->y), 1, Scalar(0,0,255), -1);
    circle(harris_img, Point(it_corner->x, it_corner->y), 8, Scalar(0,0,255 ));
  }
 
  // (5)detect corners using high-speed corner detection; FAST
  /*
  int threshold = 100;
  bool nonmax = true;
  vector<KeyPoint> keypoints;
  FAST(gray_img, keypoints, threshold, nonmax);
  vector<KeyPoint>::iterator it_kp = keypoints.begin();
  for(; it_kp!=keypoints.end(); ++it_kp) {
    circle(fast_img, Point(it_kp->pt.x, it_kp->pt.y), 1, Scalar(50,0,255), -1);
    circle(fast_img, Point(it_kp->pt.x, it_kp->pt.y), 8, Scalar(50,0,255));
  }*/
 
  // (6)show destination images, and quit when any key pressed
  imshow("Harris", harris_img);
  cv::imwrite("Harris_" + std::string(imagename), harris_img);
  waitKey(0);
 
  return 0;
}
