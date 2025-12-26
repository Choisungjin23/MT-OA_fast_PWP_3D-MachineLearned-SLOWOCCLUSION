#ifndef JACOBIAN_LEVEL_H
#define JACOBIAN_LEVEL_H

#include <stdio.h>
#include "./Parameter.hpp"
#include "../include/CUDA/cuda_kernal_warpper.h"

class JacobianLevel
{
    public:
        JacobianLevel(int level_num);
        
        void SetUpClassMember();
        void CleanUpMemory();

        int level_number ;
        int width ;
        int height ;
        bool flag_new_frame ;
        //ヤコビアン・ヘシアンの変数。
        float* j0 ;
        float* j1 ;
        float* j2 ;
        float* j3 ;
        float* j4 ;
        float* j5 ;
        float* h00 ;
        float* h01 ;
        float* h02 ;
        float* h03 ;
        float* h04 ;
        float* h05 ;
        float* h11 ;
        float* h12 ;
        float* h13 ;
        float* h14 ;
        float* h15 ;
        float* h22 ;
        float* h23 ;
        float* h24 ;
        float* h25 ;
        float* h33 ;
        float* h34 ;
        float* h35 ;
        float* h44 ;
        float* h45 ;
        float* h55 ; 
};

#endif