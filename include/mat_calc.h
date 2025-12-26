#include<stdio.h>
#include<cuda.h>
#include<opencv2/opencv.hpp>
#include <glm/glm.hpp>

using namespace cv;

void cam_pos_calc(float* cam_pos, float* homg_matrix, glm::mat4 obj_pos){
    cam_pos[0]=homg_matrix[0]*obj_pos[3][0] + homg_matrix[1]*obj_pos[3][1] + homg_matrix[2]*obj_pos[3][2] + homg_matrix[3];
    cam_pos[1]=homg_matrix[4]*obj_pos[3][0] + homg_matrix[5]*obj_pos[3][1] + homg_matrix[6]*obj_pos[3][2] + homg_matrix[7];
    cam_pos[2]=homg_matrix[8]*obj_pos[3][0] + homg_matrix[9]*obj_pos[3][1] + homg_matrix[10]*obj_pos[3][2] + homg_matrix[11];
}