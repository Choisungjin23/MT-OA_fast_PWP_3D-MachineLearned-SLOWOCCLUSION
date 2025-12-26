#ifndef SIMULATION_DATA_H_
#define SIMULATION_DATA_H_

#include <stdio.h>
#include <glm/glm.hpp> // Glm matrix math
#include<fstream>

std::string resources_path = "/home/liuk2/research/2cam_estimation/2cam_Fast-PWP3D/resources" ;
std::string 

void simulation_pose(glm::mat4& obj_pose, int time_num)
{

    std::ifstream file(file_path);
    if (!file) {
        std::cerr << "ファイルを開けません" << std::endl;
    }
    obj_pose[0][0] = 
}

#endif