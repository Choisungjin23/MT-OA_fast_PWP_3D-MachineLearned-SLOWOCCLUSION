#ifndef CUDA_VISIONWORKS_TYPE_CONVENTER_
#define CUDA_VISIONWORKS_TYPE_CONVENTER_

#include <NVX/nvxcu.h>

nvxcu_plain_array_t createArrayPoint2F(uint32_t capacity)
    {
        void * dev_ptr = NULL;
        cudaMalloc(&dev_ptr, capacity * sizeof(nvxcu_point2f_t));

        uint32_t * num_items_dev_ptr = NULL;
        cudaMalloc((void **)&num_items_dev_ptr, sizeof(uint32_t));
        cudaMemset(num_items_dev_ptr, 0, sizeof(uint32_t));

        nvxcu_plain_array_t arr;
        arr.base.array_type = NVXCU_PLAIN_ARRAY;
        arr.base.item_type = NVXCU_TYPE_POINT2F;
        arr.base.capacity = capacity;
        arr.dev_ptr = dev_ptr;
        arr.num_items_dev_ptr = num_items_dev_ptr;

        return arr;
    }

    void releaseArray(nvxcu_plain_array_t *array) {
        cudaFree(array->num_items_dev_ptr);
        array->num_items_dev_ptr = nullptr;

        cudaFree(array->dev_ptr);
        array->dev_ptr = nullptr;
    }

    nvxcu_pitch_linear_image_t createImageU8(uint32_t width, uint32_t height)
    {
        void *dev_ptr = NULL;
        size_t pitch = 0;
        cudaMallocPitch(&dev_ptr, &pitch, width * sizeof(uint8_t), height);

        nvxcu_pitch_linear_image_t image;
        image.base.image_type = NVXCU_PITCH_LINEAR_IMAGE;
        image.base.format = NVXCU_DF_IMAGE_U8;
        image.base.width = width;
        image.base.height = height;
        image.planes[0].dev_ptr = dev_ptr;
        image.planes[0].pitch_in_bytes = pitch;

        return image;
    }
    
    nvxcu_pitch_linear_image_t createImageC3U8(uint32_t width, uint32_t height, int channel_num){
    void *dev_ptr = NULL;
    size_t pitch = 0;
    cudaMallocPitch(&dev_ptr, &pitch, width * sizeof(uint8_t) * channel_num, height);
    nvxcu_pitch_linear_image_t image;
    image.base.image_type = NVXCU_PITCH_LINEAR_IMAGE;
    //image.base.format = NVXCU_DF_IMAGE_U8;
    image.base.format = NVXCU_DF_IMAGE_RGB;
    image.base.width = width;
    image.base.height = height;
    image.planes[0].dev_ptr = dev_ptr;
    image.planes[0].pitch_in_bytes = pitch;
    return image;
}

    void releaseImageU8(nvxcu_pitch_linear_image_t *image) {
        cudaFree(image->planes[0].dev_ptr);
        image->planes[0].dev_ptr = nullptr;
    }

    nvxcu_pitch_linear_pyramid_t createPyramidHalfScale(uint32_t width, uint32_t height, uint32_t num_levels)
    {

        nvxcu_pitch_linear_pyramid_t pyr;
        pyr.base.pyramid_type = NVXCU_PITCH_LINEAR_PYRAMID;
        pyr.base.num_levels = num_levels;
        pyr.base.scale = NVXCU_SCALE_PYRAMID_HALF;

        pyr.levels = new nvxcu_pitch_linear_image_t[num_levels];

        uint32_t cur_width = width;
        uint32_t cur_height = height;
        float cur_scale = 1.0f;

        for (uint32_t i = 0; i < num_levels; ++i)
        {
            pyr.levels[i] = createImageU8(cur_width, cur_height);

            // Next level dimensions
            cur_scale *= pyr.base.scale;
            cur_width = (uint32_t)ceilf((float)width * cur_scale);
            cur_height = (uint32_t)ceilf((float)height * cur_scale);
        }

        return pyr;
    }

    void releasePyramid(nvxcu_pitch_linear_pyramid_t *pyramid) {
        for (uint32_t i = 0u; i < pyramid->base.num_levels; ++i)
        {
            releaseImageU8(&pyramid->levels[i]);
        }

        delete[] pyramid->levels;
        pyramid->levels = nullptr;
    }
    
    
    
    nvxcu_pitch_linear_pyramid_t create_rgb_PyramidScale(uint32_t width, uint32_t height, uint32_t num_levels)
    {

        nvxcu_pitch_linear_pyramid_t pyr;
        pyr.base.pyramid_type = NVXCU_PITCH_LINEAR_PYRAMID;
        pyr.base.num_levels = num_levels;
        pyr.base.scale = NVXCU_SCALE_PYRAMID_HALF;

        pyr.levels = new nvxcu_pitch_linear_image_t[num_levels];

        uint32_t cur_width = width;
        uint32_t cur_height = height;
        float cur_scale = 1.0f;

        for (uint32_t i = 0; i < num_levels; ++i)
        {
            pyr.levels[i] = createImageU8(cur_width, cur_height);

            // Next level dimensions
            cur_scale *= pyr.base.scale;
            cur_width = (uint32_t)ceilf((float)width * cur_scale);
            cur_height = (uint32_t)ceilf((float)height * cur_scale);
        }

        return pyr;
    }
    
    void release_rgb_Pyramid(nvxcu_pitch_linear_pyramid_t *pyramid) {
        for (uint32_t i = 0u; i < pyramid->base.num_levels; ++i)
        {
            releaseImageU8(&pyramid->levels[i]);
        }

        delete[] pyramid->levels;
        pyramid->levels = nullptr;
    }
    
#endif
