#ifndef XIMEA_DATA_H
#define XIMEA_DATA_H

#include <stdio.h>
#include <m3api/xiApi.h> // xiema camera
#include "./Parameter.hpp"

class XimeaData
{
    private:
        HANDLE xiH_1 ;
        int dspl_max ;
        XI_IMG camera_image_1 ;
        
    public:
        XimeaData();
        unsigned char* raw_image_get_1 ;
        void XimeaCamSet();
        void XimeaGetImage();
        void XimeaClose() ;
};

XimeaData::XimeaData()
{
    xiH_1 = NULL ;
    dspl_max = 1;
    
}


void XimeaData::XimeaCamSet()
{
    memset(&camera_image_1, 0 ,sizeof(camera_image_1));
    camera_image_1.size = sizeof(XI_IMG);
    
xiOpenDevice(0, &xiH_1);
    // xiGetParamInt(xiH_1, XI_PRM_DOWNSAMPLING XI_PRM_INFO_MAX, &dspl_max); // 이 줄은 더 이상 필요 없습니다
    xiSetParamInt(xiH_1, XI_PRM_DOWNSAMPLING, 1); // <-- 수정 #1: 다운샘플링을 1x1로 강제 설정
    xiSetParamInt(xiH_1,XI_PRM_ACQ_TIMING_MODE, XI_ACQ_TIMING_MODE_FRAME_RATE_LIMIT);
	xiSetParamInt(xiH_1, XI_PRM_FRAMERATE, FRAME_RATE);
	xiSetParamInt(xiH_1, XI_PRM_EXPOSURE, 2500); // <-- 수정 #2: 노출 시간을 2500us로 설정
	xiSetParamInt(xiH_1, XI_PRM_IMAGE_DATA_FORMAT, XI_RAW8);

    
    printf("Starting acquisition...\n");
	xiStartAcquisition(xiH_1);
    
}

void XimeaData::XimeaGetImage()
{
    xiGetImage(xiH_1, 1000, &camera_image_1);
    	
    // update new frame to gpu
    raw_image_get_1 = (unsigned char*)camera_image_1.bp;
    
}

void XimeaData::XimeaClose()
{
    printf("Stopping acquisition...\n");
	xiStopAcquisition(xiH_1);
	xiCloseDevice(xiH_1);
    
}


#endif