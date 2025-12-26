#ifndef IOFILE_H
#define IOFILE_H

#include <stdio.h>
#include <iostream>
#include "./Parameter.hpp"

const std::string obj_data_folder_path = PROJECT_PATH + "/build/obj_pose_data";    

class IOFile
{
    private:
        std::ofstream time ;
        
        std::ofstream x_obj ;
        std::ofstream y_obj ;
        std::ofstream z_obj ;
        
        std::ofstream r11_obj ;
        std::ofstream r12_obj ;
        std::ofstream r13_obj ;
        std::ofstream r21_obj ;
        std::ofstream r22_obj ;
        std::ofstream r23_obj ;
        std::ofstream r31_obj ;
        std::ofstream r32_obj ;
        std::ofstream r33_obj ;
        void InputPositionData(float x, float y, float z);
        void InputRotateData(float r_11, float r_12, float r_13, float r_21, float r_22, float r_23, float r_31, float r_32, float r_33);

    public:
        IOFile();
        void InputTimeData(double time_data);
        void InputPoseData(glm::mat4& obj_pose);
};

IOFile::IOFile():
    time( obj_data_folder_path + "/time.txt"),
    x_obj( obj_data_folder_path + "/obj_x.txt"), y_obj( obj_data_folder_path + "/obj_y.txt"), z_obj( obj_data_folder_path + "/obj_z.txt"),
    r11_obj( obj_data_folder_path + "/obj_r11.txt"), r12_obj( obj_data_folder_path + "/obj_r12.txt"), r13_obj( obj_data_folder_path + "/obj_r13.txt"),
    r21_obj( obj_data_folder_path + "/obj_r21.txt"), r22_obj( obj_data_folder_path + "/obj_r22.txt"), r23_obj( obj_data_folder_path + "/obj_r23.txt"),
    r31_obj( obj_data_folder_path + "/obj_r31.txt"), r32_obj( obj_data_folder_path + "/obj_r32.txt"), r33_obj( obj_data_folder_path + "/obj_r33.txt")
{}

void IOFile::InputTimeData(double time_data)
{
    time << time_data <<std::endl;
}

void IOFile::InputPoseData(glm::mat4& obj_pose)
{
    float x_val=obj_pose[3][0];
    float y_val=obj_pose[3][1];
    float z_val=obj_pose[3][2];
    float r_11=obj_pose[0][0];
    float r_12=obj_pose[1][0];
    float r_13=obj_pose[2][0];
    float r_21=obj_pose[0][1];
    float r_22=obj_pose[1][1];
    float r_23=obj_pose[2][1];
    float r_31=obj_pose[0][2];
    float r_32=obj_pose[1][2];
    float r_33=obj_pose[2][2];

    InputPositionData(x_val, y_val, z_val);
    InputRotateData(r_11, r_12, r_13, r_21, r_22, r_23, r_31, r_32, r_33);								
}

void IOFile::InputPositionData(float x_val, float y_val, float z_val)
{
    x_obj<<x_val<<std::endl;
    y_obj<<y_val<<std::endl;
    z_obj<<z_val<<std::endl;
}

void IOFile::InputRotateData(float r_11, float r_12, float r_13, float r_21, float r_22, float r_23, float r_31, float r_32, float r_33)
{
    r11_obj<<r_11<<std::endl;
    r12_obj<<r_12<<std::endl;
    r13_obj<<r_13<<std::endl;
    r21_obj<<r_21<<std::endl;
    r22_obj<<r_22<<std::endl;
    r23_obj<<r_23<<std::endl;
    r31_obj<<r_31<<std::endl;
    r32_obj<<r_32<<std::endl;
    r33_obj<<r_33<<std::endl;
}

#endif