/*  @copyright:   Namiki Labortory, Graduate School of Science and Engineering, Chiba University.
 *                Chiba City,
 *                Japan.
 *     @author:   Yang Liu
 *                <liuyang dot k2 at gmail dot com>
 *    @version:   1.0
 *       @date:   29.11.2020
 *
 * K2 tracker is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * K2 tracker is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with K2 tracker. If not, see <http://www.gnu.org/licenses/>.
 */

#include <stdio.h>

// cuda
#include <cuda_runtime.h>

#include<omp.h>

#define INF_INT 1e8 //for distance-transform calculation
#define CUDART_PI_F 3.141592654f

// macro for CHECK cuda kernal function...
#define CUDA_CHECK(call)                                                       \
{                                                                              \
    const cudaError_t error = call;                                            \
    if (error != cudaSuccess)                                                  \
    {                                                                          \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__);                 \
        fprintf(stderr, "code: %d, reason: %s\n", error,                       \
                cudaGetErrorString(error));                                    \
    }                                                                          \
}

/* ------------------------ */
/* texture define for common use */
texture<float, cudaTextureType2D, cudaReadModeElementType> texRef_float_image_in;

texture<int, cudaTextureType2D, cudaReadModeElementType> texRef_int_image_in;

texture<unsigned char, cudaTextureType2D, cudaReadModeElementType> texRef_uchar_image_in;

/* ------------------------ */
/* Cuda Deive Init&Finish Module */

/// init cuda kernal memory
__host__ void init_cuda_device(int device_num)
{
	CUDA_CHECK(cudaSetDevice(device_num));
}

__host__ void init_device_memory(unsigned char*& memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMalloc((void**)&memory_device, memory_size));
}

__host__ void init_device_memory(char*& memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMalloc((void**)&memory_device, memory_size));
}

__host__ void init_device_memory(float*& memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMalloc((void**)&memory_device, memory_size));
}

__host__ void init_device_memory(int*& memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMalloc((void**)&memory_device, memory_size));
}

__host__ void init_device_memory(unsigned int*& memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMalloc((void**)&memory_device, memory_size));
}
	
__host__ void set_device_memory(unsigned char*& memory_device, int value, size_t memory_size)
{
	CUDA_CHECK(cudaMemset(memory_device, value, memory_size));
}

__host__ void set_device_memory(float*& memory_device, int value, size_t memory_size)
{
	CUDA_CHECK(cudaMemset(memory_device, value, memory_size));
}

__host__ void set_device_memory(int*& memory_device, int value, size_t memory_size)
{
	CUDA_CHECK(cudaMemset(memory_device, value, memory_size));
}

__host__ void copy_to_device_memory(unsigned char* memory_device_, const unsigned char* memory_host_, size_t memory_size_)
{
	CUDA_CHECK(cudaMemcpy(memory_device_, memory_host_, memory_size_, cudaMemcpyHostToDevice));
	//CUDA_CHECK(cudaDeviceSynchronize());
}

__host__ void copy_to_device_memory(float* memory_device_, const float* memory_host_, size_t memory_size_)
{
	CUDA_CHECK(cudaMemcpy(memory_device_, memory_host_, memory_size_, cudaMemcpyHostToDevice));
	//CUDA_CHECK(cudaDeviceSynchronize());
}

__host__ void copy_to_device_memory(int* memory_device_, const int* memory_host_, size_t memory_size_)
{
	CUDA_CHECK(cudaMemcpy(memory_device_, memory_host_, memory_size_, cudaMemcpyHostToDevice));
	//CUDA_CHECK(cudaDeviceSynchronize());
}
__host__ void copy_to_device_memory(unsigned int* memory_device_, const unsigned int* memory_host_, size_t memory_size_)
{
	CUDA_CHECK(cudaMemcpy(memory_device_, memory_host_, memory_size_, cudaMemcpyHostToDevice));
	//CUDA_CHECK(cudaDeviceSynchronize());
}

__host__ void copy_device_to_device_memory(unsigned char*& memory_device_to, unsigned char*& memory_device_from, size_t memory_size_)
{
	CUDA_CHECK(cudaMemcpy(memory_device_to, memory_device_from, memory_size_, cudaMemcpyDeviceToDevice));
	//CUDA_CHECK(cudaDeviceSynchronize());
}

__host__ void copy_device_to_device_memory(unsigned char*& memory_device_to, float*& memory_device_from, size_t memory_size_)
{
	CUDA_CHECK(cudaMemcpy(memory_device_to, memory_device_from, memory_size_, cudaMemcpyDeviceToDevice));
	//CUDA_CHECK(cudaDeviceSynchronize());
}


__host__ void copy_to_host_memory(unsigned char* memory_host, const unsigned char* memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMemcpy(memory_host, memory_device, memory_size, cudaMemcpyDeviceToHost));
}

__host__ void copy_to_host_memory(char* memory_host, const char* memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMemcpy(memory_host, memory_device, memory_size, cudaMemcpyDeviceToHost));
}

__host__ void copy_to_host_memory(float* memory_host, const float* memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMemcpy(memory_host, memory_device, memory_size, cudaMemcpyDeviceToHost));
}

__host__ void copy_to_host_memory(int* memory_host, const int* memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMemcpy(memory_host, memory_device, memory_size, cudaMemcpyDeviceToHost));
}

__host__ void copy_to_host_memory(unsigned int* memory_host, const unsigned int* memory_device, size_t memory_size)
{
	CUDA_CHECK(cudaMemcpy(memory_host, memory_device, memory_size, cudaMemcpyDeviceToHost));
}

__host__ void free_device_memory(unsigned char*& device_memory)
{
	CUDA_CHECK(cudaFree(device_memory));
}

__host__ void free_device_memory(char*& device_memory)
{
	CUDA_CHECK(cudaFree(device_memory));
}

__host__ void free_device_memory(float*& device_memory)
{
	CUDA_CHECK(cudaFree(device_memory));
}

__host__ void free_device_memory(int*& device_memory)
{
	CUDA_CHECK(cudaFree(device_memory));
}

__host__ void free_device_memory(unsigned int*& device_memory)
{
	CUDA_CHECK(cudaFree(device_memory));
}

__host__ void reset_cuda_device()
{
	CUDA_CHECK(cudaDeviceReset());
}

__host__ void cuda_device_synchronize()
{
	CUDA_CHECK(cudaDeviceSynchronize());
}

/* ------------------------ */
/* Kelnal UTILS Module */
__device__ int abs_int(int i){
	int mask = i >> 31;
	i = mask ^ i;
	return (i - mask);
}



/* ------------------------ */
/* Common Image-processing Module */

// this api is for visionwok rgb memory layout difference
__global__ void copy_into_visionwork_rgb_plane_memory(unsigned char* img_rgb_24, unsigned char* img_8u_r, unsigned char* img_8u_g, unsigned char* img_8u_b){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * 512 + ix;
    
    img_8u_r[idx] = img_rgb_24[idx * 3];
    img_8u_g[idx] = img_rgb_24[idx * 3 + 1];
    img_8u_b[idx] = img_rgb_24[idx * 3 + 2];
}

__host__ void launch_kernal_copy_into_visionwork_rgb_plane(unsigned char* img_rgb_24, unsigned char* img_8u_r, unsigned char* img_8u_g, unsigned char* img_8u_b){
	dim3 grid(32, 32);
	dim3 block(16, 16);
	
	copy_into_visionwork_rgb_plane_memory<<<grid, block>>>(img_rgb_24, img_8u_r, img_8u_g, img_8u_b);
}
__global__ void color_consistency_ref_kernel(
    unsigned char* vis_out,
    const unsigned char* rgb_image,
    const unsigned char* mask_image,
    const float* hist_ref,
    int bin_per_ch,
    float thresh_pf,
    int width,
    int height,
    int hist_size
){
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= (unsigned int)width || iy >= (unsigned int)height) return;

    unsigned int idx = iy * width + ix;
    unsigned int out_idx = idx * 3;

    if (mask_image[idx] == 0) {
        vis_out[out_idx]     = 128;
        vis_out[out_idx + 1] = 128;
        vis_out[out_idx + 2] = 128;
        return;
    }

    const int tmp = 256 / bin_per_ch;
    int r = rgb_image[out_idx];
    int g = rgb_image[out_idx + 1];
    int b = rgb_image[out_idx + 2];

    int r_ = r / tmp;
    int g_ = g / tmp;
    int b_ = b / tmp;

    if ((unsigned)r_ >= (unsigned)bin_per_ch ||
        (unsigned)g_ >= (unsigned)bin_per_ch ||
        (unsigned)b_ >= (unsigned)bin_per_ch) {
        vis_out[out_idx]     = 0;
        vis_out[out_idx + 1] = 0;
        vis_out[out_idx + 2] = 255;
        return;
    }

    int hist_idx = (r_ + g_ * bin_per_ch) * bin_per_ch + b_;
    if ((unsigned)hist_idx >= (unsigned)hist_size) {
        vis_out[out_idx]     = 0;
        vis_out[out_idx + 1] = 0;
        vis_out[out_idx + 2] = 255;
        return;
    }

    float pf_ref = hist_ref[hist_idx];
    if (pf_ref >= thresh_pf) {
        vis_out[out_idx]     = 255;
        vis_out[out_idx + 1] = 255;
        vis_out[out_idx + 2] = 255;
    } else {
        vis_out[out_idx]     = 0;
        vis_out[out_idx + 1] = 0;
        vis_out[out_idx + 2] = 255;
    }
}

__host__ void h_ColorConsistencyRef(
    unsigned char* vis_out,
    unsigned char* rgb_image,
    unsigned char* mask_image,
    float* hist_ref,
    int bin_per_ch,
    float thresh_pf,
    int width,
    int height,
    int hist_size
){
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    color_consistency_ref_kernel<<<grid, block>>>(
        vis_out,
        rgb_image,
        mask_image,
        hist_ref,
        bin_per_ch,
        thresh_pf,
        width,
        height,
        hist_size
    );
}


/*-------------------------------------------------------------------------------------
内容　RAW画像(ベイヤー配列)からRGB画像へ変換
------------------------ 
Camera Kelnal Module 
// BGGR debayer kernal implementation
// TODO : Boost performance by use of "Shard-memory".
-------------------------------------------------------*/
__global__ void g_RawToRGB(unsigned char* rgb24_img, unsigned char* raw_img, int width_raw_img, int height_raw_img, int roi_x, int roi_y, int roi_width, int roi_height, float gamma){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * roi_width + ix;
    
    if (ix >= roi_width || iy >= roi_height || ix >= width_raw_img - 1 || iy >= height_raw_img - 1) return;
    
    // operations over image ROI
    unsigned int ix_offset = ix + roi_x;
    unsigned int iy_offset = iy + roi_y;
    unsigned int offset_idx = ix_offset + iy_offset * width_raw_img;
    
    int _case = 0;
    if (ix_offset % 2 == 0 && iy_offset % 2 == 0){
		_case = 1; // this is 'B' pattern
	}else if (ix_offset % 2 == 1 && iy_offset % 2 == 0){
		_case = 2; // this is 'G1' pattern
	}else if (ix_offset % 2 == 0 && iy_offset % 2 == 1){
		_case = 3; // this is 'G2' pattern
	}else{
		_case = 4; // this is 'R' pattern
	}
	
	short R,G,B;
	short R1,R2,R3,R4;
	short G1,G2,G3,G4;
	short B1,B2,B3,B4;
	
	if (_case == 1){
		G1 = raw_img[(ix_offset - 1) + iy_offset * width_raw_img];
		G2 = raw_img[(ix_offset + 1) + iy_offset * width_raw_img];
		G3 = raw_img[(ix_offset) + (iy_offset - 1) * width_raw_img];
		G4 = raw_img[(ix_offset) + (iy_offset + 1) * width_raw_img];
			
		B1 = raw_img[(ix_offset - 2) + iy_offset * width_raw_img];
		B2 = raw_img[(ix_offset + 2) + iy_offset * width_raw_img];
		B3 = raw_img[(ix_offset) + (iy_offset + 2) * width_raw_img];
		B4 = raw_img[(ix_offset) + (iy_offset - 2) * width_raw_img];
			
		R1 = raw_img[(ix_offset - 1) + (iy_offset - 1) * width_raw_img];
		R2 = raw_img[(ix_offset + 1) + (iy_offset - 1) * width_raw_img];
		R3 = raw_img[(ix_offset - 1) + (iy_offset + 1) * width_raw_img];
		R4 = raw_img[(ix_offset + 1) + (iy_offset + 1) * width_raw_img];
			
			
		// assign R,G,B
		R = (R1 + R2 + R3 + R4) / 4;
			
		if (abs_int(B1 - B3) < abs_int(B2 - B4)){
			G = (G1 + G3) / 2;
		}else if(abs_int(B1 - B3) > abs_int(B2 - B4)){
			G = (G2 + G4) / 2;
		}else{
			G = (G1 + G2 + G3 + G4) / 4;
		}
			
		B = raw_img[offset_idx];
	}
	
	if (_case == 2){
		R1 = raw_img[(ix_offset) + (iy_offset - 1) * width_raw_img];
			R2 = raw_img[(ix_offset) + (iy_offset + 1) * width_raw_img];
			
			B1 = raw_img[(ix_offset - 1) + (iy_offset) * width_raw_img];
			B2 = raw_img[(ix_offset + 1) + (iy_offset) * width_raw_img];
			
			// assign R,G,B
			R = (R1 + R2) / 2;
			
			//G = tex2D(texRef_uchar_image_in, ix_offset, iy_offset);
			G = raw_img[offset_idx];
			
			B = (B1 + B2) / 2;
	}
	
	if (_case == 3){
		R1 = raw_img[(ix_offset - 1) + (iy_offset) * width_raw_img];
			R2 = raw_img[(ix_offset + 1) + (iy_offset) * width_raw_img];
			
			B1 = raw_img[(ix_offset) + (iy_offset - 1) * width_raw_img];
			B2 = raw_img[(ix_offset) + (iy_offset + 1) * width_raw_img];
			
			// assign R,G,B
			R = (R1 + R2) / 2;
			
			//G = tex2D(texRef_uchar_image_in, ix_offset, iy_offset);
			G = raw_img[offset_idx];
			
			B = (B1 + B2) / 2;
	}
	
	if (_case == 4){
		G1 = raw_img[(ix_offset - 1) + iy_offset * width_raw_img];
			G2 = raw_img[(ix_offset + 1) + iy_offset * width_raw_img];
			G3 = raw_img[(ix_offset) + (iy_offset - 1) * width_raw_img];
			G4 = raw_img[(ix_offset) + (iy_offset + 1) * width_raw_img];
			
			R1 = raw_img[(ix_offset - 2) + iy_offset * width_raw_img];
			R2 = raw_img[(ix_offset + 2) + iy_offset * width_raw_img];
			R3 = raw_img[(ix_offset) + (iy_offset + 2) * width_raw_img];
			R4 = raw_img[(ix_offset) + (iy_offset - 2) * width_raw_img];
			
			B1 = raw_img[(ix_offset - 1) + (iy_offset - 1) * width_raw_img];
			B2 = raw_img[(ix_offset + 1) + (iy_offset - 1) * width_raw_img];
			B3 = raw_img[(ix_offset - 1) + (iy_offset + 1) * width_raw_img];
			B4 = raw_img[(ix_offset + 1) + (iy_offset + 1) * width_raw_img];
			
			// assign R,G,B
			B = (B1 + B2 + B3 + B4) / 4;
			
			if (abs_int(R1 - R3) < abs_int(R2 - R4)) {
				G = (G1 + G3) / 2;
			}else if(abs_int(R1 - R3) > abs_int(R2 - R4)) {
				G = (G2 + G4) / 2;
			}else{
				G = (G1 + G2 + G3 + G4) / 4;
			}
			
			R = raw_img[offset_idx];
	}
	
	//gamma translate
	//float power=3.0;
	float B_value=B;
	float G_value=G;
	float R_value=R;
	
	B=B_value/0.44;
	G=G_value;
	R=R_value/0.63;
	
	B=255*std::pow((float) B/255, 1.0/gamma);
	G=255*std::pow((float) G/255, 1.0/gamma);
	R=255*std::pow((float) R/255, 1.0/gamma);
	
	rgb24_img[idx * 3] = B;
	rgb24_img[idx * 3 + 1] = G;
	rgb24_img[idx * 3 + 2] = R;
	
	//printf("rgb: [ %d, %d, %d ] from ( %d, %d)\n", R, G, B, ix, iy);
}

__host__ void h_RawToRGB(unsigned char* rgb24_img, unsigned char* raw8_img, int raw8_img_width, int raw8_img_height, int roi_x, int roi_y, int roi_img_width, int roi_img_height, float gamma){
	
	dim3 grid(32, 32); //32x32 grid matrix
	dim3 block(16, 16); //16x16 block matrix
	
	g_RawToRGB<<< grid, block >>>(rgb24_img, raw8_img, raw8_img_width, raw8_img_height, roi_x, roi_y, roi_img_width, roi_img_height, gamma); 
}

/*--------------------------------------------------
内容：ダウンサンプリングの関数
引数：(入力画像(512*512), 出力画像(指定), ダウンサンプリング係数, width, height)
--------------------------------------------------*/
__global__ void g_DownSampling(unsigned char* img_dst, unsigned char* img_src, int res_width, int res_height, int width, int height, int num){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * width + ix;

	img_dst[idx*3] = img_src[(num * iy * res_width + ix* num) *3];
	img_dst[idx*3+1] = img_src[(num * iy * res_width + ix* num)*3+1];
	img_dst[idx*3+2] = img_src[(num * iy * res_width + ix* num)*3+2];
}

__host__ void h_DownSampling(unsigned char* img_dst, unsigned char* img_src, int res_width, int res_height, int width, int height, int level){
	dim3 grid;
	dim3 block;
	int samp_num;
	if(level==1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
		samp_num=2;
	}
	else if(level==2){
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
		samp_num=4;
	}
	
	g_DownSampling<<<grid, block>>>(img_dst, img_src, res_width, res_height, width, height, samp_num);
}
/* ------------------------ */
/* Kelnal IMPL Module */

/// image binary kernal
//TODO : make it more fast? now :[0.037 ms]
__global__ void g_MaskImageGet(unsigned char* image_dst, float* image_src, int image_width, int image_height, int thresthold){
	// set thread ID
    //unsigned int tid = threadIdx.x;
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * image_width + ix;
    //unsigned int src_idx = (iy * image_width + ix) * 4; //The input is a openGL color texture image, which format is 8UC4
    float src = image_src[idx];
    unsigned char dst = 0;
    
    if (src > 0.1){
		dst = 255;
	}
	
	image_dst[idx] = dst;
	
}

__global__ void g_MaskImageGet_single_channel(unsigned char* image_dst, unsigned char* image_src, int image_width, int image_height, int thresthold){
	// set thread ID
    //unsigned int tid = threadIdx.x;
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * image_width + ix;
    unsigned int src_idx = (iy * image_width + ix) * 1; //
    
    if (image_src[src_idx] >= thresthold){
		image_dst[idx] = 255;
	}else{
		image_dst[idx] = 0;
	}
	
	if (ix == 0||iy == 0||ix == (image_width - 1)||iy == (image_height - 1)){
		image_dst[idx] = 0;
	}
}


/// warpper for image binary kernal
__host__ void h_MaskImageGet(unsigned char* image_dst, float* image_src, int image_wdith, int image_height, int thresthold, int level){
	//CUDA_CHECK();
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 32u;
		grid.y = 32u;
		block.x = 16u;
		block.y = 16u;
	}else if(level == 1){
		grid.x = 16u;
		grid.y = 16u;
		block.x = 16u;
		block.y = 16u;
	}else{
		grid.x = 8u;
		grid.y = 8u;
		block.x = 16u;
		block.y = 16u;
	}

	g_MaskImageGet<<<grid, block >>>(image_dst, image_src, image_wdith, image_height, thresthold);
}

__host__ void launch_kernal_image_binary_single_channel(unsigned char* image_dst, unsigned char* image_src, int image_wdith, int image_height, int thresthold, cudaStream_t stream = 0){
	//CUDA_CHECK();
	dim3 grid(32, 32);
	dim3 block(16, 16);
	
	g_MaskImageGet_single_channel<<<grid, block, 0, stream>>>(image_dst, image_src, image_wdith, image_height, thresthold);
}

/*--------------------------------------------------
内容　RGB画像からグレースケール変換
--------------------------------------------------*/
//rgb image -> grayscale image
__global__ void g_RGBToGray(unsigned char* img_grayscale, unsigned char* img_rgb_24, int roi_width, int roi_height){
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * roi_width + ix;
    
    img_grayscale[idx]=
        (unsigned char)(0.299f*(float)img_rgb_24[idx*3]
        +0.587f*(float)img_rgb_24[idx*3+1]
        +0.114f*(float)img_rgb_24[idx*3+2]);
}
__host__ void h_RGBToGray(unsigned char* img_grayscale, unsigned char* img_rgb_24, int roi_width, int roi_height, int level){
    
	dim3 grid;
	dim3 block;
	
	if(level==0){
		grid.x = 32;
		grid.y = 32;
		block.x = 16;
		block.y = 16;
	}
	else if(level==1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
	}
	else if(level==2){
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
	}
	
	g_RGBToGray<<<grid, block>>>(img_grayscale, img_rgb_24, roi_width, roi_height);
}

__global__ void morph_gradient_7x7_ellipse_kernel(unsigned char* band, const unsigned char* mask, int width, int height){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
	if (ix >= (unsigned int)width || iy >= (unsigned int)height) return;

	unsigned char maxv = 0;
	unsigned char minv = 255;

	for (int dy = -3; dy <= 3; ++dy){
		int yy = (int)iy + dy;
		if (yy < 0 || yy >= height) continue;
		for (int dx = -3; dx <= 3; ++dx){
			if (dx * dx + dy * dy > 9) continue;
			int xx = (int)ix + dx;
			if (xx < 0 || xx >= width) continue;
			unsigned char v = mask[yy * width + xx];
			if (v > maxv) maxv = v;
			if (v < minv) minv = v;
		}
	}

	band[iy * width + ix] = maxv - minv;
}

__host__ void h_MorphGradient7x7(unsigned char* band, unsigned char* mask, int width, int height){
	dim3 block(16, 16);
	dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
	
	morph_gradient_7x7_ellipse_kernel<<<grid, block>>>(band, mask, width, height);
}

__global__ void edge_band_kernel(unsigned char* edge_band, const unsigned char* edge, const unsigned char* band, int width, int height){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
	if (ix >= (unsigned int)width || iy >= (unsigned int)height) return;

	unsigned int idx = iy * width + ix;
	edge_band[idx] = (band[idx] != 0) ? edge[idx] : 0;
}

__host__ void h_EdgeBand(unsigned char* edge_band, unsigned char* edge, unsigned char* band, int width, int height){
	dim3 block(16, 16);
	dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
	
	edge_band_kernel<<<grid, block>>>(edge_band, edge, band, width, height);
}

__global__ void abs_float_kernel(float* image, int width, int height){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
	if (ix >= (unsigned int)width || iy >= (unsigned int)height) return;

	unsigned int idx = iy * width + ix;
	float v = image[idx];
	image[idx] = (v < 0.0f) ? -v : v;
}

__host__ void h_AbsFloat(float* image, int width, int height){
	dim3 block(16, 16);
	dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
	
	abs_float_kernel<<<grid, block>>>(image, width, height);
}


/// contour extration kernal
__global__ void g_ContourImageGet(char* device_memory_contour_image, unsigned char* device_memory_mask_image, int image_width, int image_height){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
	
	unsigned int idx = iy * image_width + ix;
    unsigned int c3_idx = idx; // * 3;
	
    //device_memory_contour_image[c3_idx + 1]  = ix / 2; 
    //device_memory_contour_image[c3_idx + 2]  = iy / 2; 
    
    int big_num = 10;
    int little_num = 3;
    int tmp_x, tmp_y;
    
    //Laplasian filter
    // fist horizontal direction
    {
		tmp_x = little_num * tex2D(texRef_uchar_image_in, ix - 1, iy - 1) + big_num * tex2D(texRef_uchar_image_in, ix, iy - 1) + little_num * tex2D(texRef_uchar_image_in, ix + 1, iy - 1) - little_num * tex2D(texRef_uchar_image_in, ix - 1, iy + 1) - big_num * tex2D(texRef_uchar_image_in, ix, iy + 1) - little_num * tex2D(texRef_uchar_image_in, ix + 1, iy + 1);
	}
	
	// second vertical direction
    {
		tmp_y = little_num * tex2D(texRef_uchar_image_in, ix - 1, iy - 1) + big_num * tex2D(texRef_uchar_image_in, ix - 1, iy) + little_num * tex2D(texRef_uchar_image_in, ix - 1, iy + 1) - little_num * tex2D(texRef_uchar_image_in, ix + 1, iy - 1) - big_num * tex2D(texRef_uchar_image_in, ix + 1, iy) - little_num * tex2D(texRef_uchar_image_in, ix + 1, iy + 1);
	}

	int all = __sad(tmp_x, 0, 0) +  __sad(tmp_y, 0, 0); //absolute number
	if ((all>0)&&(device_memory_mask_image[idx])){
		reinterpret_cast<unsigned char*>(device_memory_contour_image)[c3_idx] = 0; // before device_memory_contour_image[idx]  = __sad(tmp_x, 0, 0) +  __sad(tmp_y, 0, 0);
	}else{
		reinterpret_cast<unsigned char*>(device_memory_contour_image)[c3_idx] = 255;
	}
}

__host__ void h_ContourImageGet(char* out_contour_image, unsigned char* in_image, int image_width, int image_height, int level){
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 32;
		grid.y = 32;
		block.x = 16;
		block.y = 16;
	}else if(level == 1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
	}else{
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
	}
	
	// bind device linear memory to texture memory
	/**/
	size_t offset;
	cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<unsigned char>();
	int pitch = image_width;
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
	cudaBindTexture2D(&offset, texRef_uchar_image_in, in_image, channelDesc, image_width, image_height, pitch);
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
	
	g_ContourImageGet<<<grid, block>>>(out_contour_image, in_image, image_width, image_height);
}

/// Test contour image kernal, which used for appoxiemte SDF(signed distance transform)
__global__ void image_contour_test_kernal(unsigned char* binary_img, unsigned char* contour_img, unsigned char* visualize_img, int width){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * width + ix;
    
    if (binary_img[idx] == 255 && contour_img[idx] == 255){
		visualize_img[idx * 3] = 255; // B
		visualize_img[idx * 3 + 1] = 0; // G
		visualize_img[idx * 3 + 2] = 0; // R
	}else if(binary_img[idx] == 255){
		visualize_img[idx * 3] = 255; // B
		visualize_img[idx * 3 + 1] = 255; // G
		visualize_img[idx * 3 + 2] = 255; // R
	}else if(contour_img[idx] == 255){
		visualize_img[idx * 3] = 0; // B
		visualize_img[idx * 3 + 1] = 0; // G
		visualize_img[idx * 3 + 2] = 255; // R
	}else{
		;
	}
}

__host__ void launch_kernal_test_contour(unsigned char* binary_img, unsigned char* contour_img, unsigned char* visualize_img, int width = 512){
	dim3 grid(32, 16);
	dim3 block(16, 32);
	
	image_contour_test_kernal<<<grid, block>>>(binary_img, contour_img, visualize_img, width);
}

/*離散化レベルセット関数の計算関数
*/
__global__ void g_LevelsetImageGet(char* sdf_image, unsigned char* mask_image, char foreground_val, char background_val, int image_height, int image_width){
	
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * image_width + ix;
	
    //Discrete levelset function
    if(sdf_image[idx]!=0 && mask_image[idx]!=0) sdf_image[idx] = foreground_val ; //内側の値 = 5 、内部は負の値を取るがあとの処理で負に変換される。
    else if(sdf_image[idx]!=0 && mask_image[idx]==0) sdf_image[idx] = background_val; //外部の値 = 10.
    else sdf_image[idx] = 0; //輪郭上の値 = 0.
}

__host__ void h_LevelsetImageGet(char* sdf_image, unsigned char* mask_image, char foreground_val, char background_val, int image_height, int image_width, int level){	
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 32;
		grid.y = 32;
		block.x = 16;
		block.y = 16;
	}else if(level == 1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
	}else{
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
	}
	
	//dim3 grid(32, 16);
	//dim3 block(16, 32);
	
	g_LevelsetImageGet<<<grid, block>>>(sdf_image, mask_image, foreground_val, background_val, image_height, image_width);
}

/// New proposed level-set function(2020.10.21)
__global__ void image_gpu_sdf_kernal(char* sdf_image, unsigned char* mask_image, int image_height, int image_width, int fore_num, int back_num, int level_num, bool row_direction = 1){
	
	unsigned int ix = blockIdx.x;
	unsigned int iy = threadIdx.x;
	unsigned int idx = ix*image_width+iy;
	
    __shared__ volatile unsigned char sdata[(511) * 3]; // padding is a magic number?
    

	if(sdf_image[(idx)*3]!=0 && mask_image[idx]!=0) sdf_image[(idx)*3] = fore_num ; //inner region = 5 (This will become negative value at jacobian step)
    else if(sdf_image[(idx)*3]!=0 && mask_image[idx]==0) sdf_image[idx*3] = back_num; //outer region = 10
    else sdf_image[idx*3]=0;
	
	
    //Discrete levelset function
    
    /*
    // write data in shared-memory
    if (row_direction){ //row=1(row)
		sdata[(iy) * 3] = sdf_image[(ix * image_width + iy) * 3];
		sdata[(iy) * 3 + 1] = sdf_image[(ix * image_width + iy) * 3 + 1];
		sdata[(iy) * 3 + 2] = sdf_image[(ix * image_width + iy) * 3 + 2];
	}else{ //row=0(column)
		sdata[(iy) * 3] = sdf_image[(iy * image_width + ix) * 3];
		sdata[(iy) * 3 + 1] = sdf_image[(iy * image_width + ix) * 3 + 1];
		sdata[(iy) * 3 + 2] = sdf_image[(iy * image_width + ix) * 3 + 2];
	}
	
	__syncthreads();
	
    if ((ix >= image_width - 1) || (iy >= image_height - 1) || ix == 0 || iy == 0) return;
    
    int A, B, east_, west_, beta;
    int i = 0, write_flag = 0;
    for (beta = -1; i != level_num; i++){
		
		beta = beta + 2;
		A = sdata[(iy) * 3]; //target pixcel
		east_ = sdata[(iy + 1) * 3] + beta;
		west_ = sdata[(iy - 1) * 3] + beta;
		B = min(min(A, east_), west_);
    
		if (A != B){
			sdata[(iy) * 3] = B;
		
			sdata[(iy) * 3 + 1] = sdata[(iy - 1) * 3 + 1];
			sdata[(iy) * 3 + 2] = sdata[(iy - 1) * 3 + 2];
			if (B == east_){
				sdata[(iy) * 3 + 1] = sdata[(iy + 1) * 3 + 1];
				sdata[(iy) * 3 + 2] = sdata[(iy + 1) * 3 + 2];
			}
			
			write_flag = 1; // only changed data should be write into global memory.
		}
		
		__syncthreads();
	}
	
	if (write_flag){
		if (row_direction){
			sdf_image[(ix * image_width + iy) * 3] = sdata[(iy) * 3];
			sdf_image[(ix * image_width + iy) * 3 + 1] = sdata[(iy) * 3 + 1];
			sdf_image[(ix * image_width + iy) * 3 + 2] = sdata[(iy) * 3 + 2];
		}else{
			sdf_image[(iy * image_width + ix) * 3] = sdata[(iy) * 3];
			sdf_image[(iy * image_width + ix) * 3 + 1] = sdata[(iy) * 3 + 1];
			sdf_image[(iy * image_width + ix) * 3 + 2] = sdata[(iy) * 3 + 2];
		}
	}
	*/
}

// NOTE : This function is Not in its FINAL-OPTIMIZATION FORM.
//        You can further boost the excute speed by:
//			1. use only 1 block within 512 x 512 thread. (To use block-level `__syncthreads`)
//			2. use 1 block within (512 / 4 = 128) x 512 thread, with each thread processing 4 rows data.

__host__ void launch_kernal_gpu_distance_field(char* sdf_image, unsigned char* mask_image, int image_height, int image_width, int fore_num, int back_num, int level_num, bool row = 1, int level = 0){	
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 512;
		block.x = 512*2;
	}else if(level == 1){
		grid.x = 256;
		block.x = 256;
	}else{
		grid.x = 128;
		block.x = 128;
	}
	
	//dim3 grid(32, 16);
	//dim3 block(16, 32);
	
	image_gpu_sdf_kernal<<<grid, block>>>(sdf_image, mask_image, image_height, image_width, fore_num, back_num, level_num, row);
}

/// Image histogram kernal
__global__ void g_HistogramCalculate(float merge_alpha_f, float merge_alpha_b, unsigned char* camera_rgb_image, unsigned char* binary_mask_image, float* not_normalized_f, float* not_normalized_b, float* normalized_f, float* normalized_b, int* total_pixel_f_and_b, int image_height, int image_width, int flag_already_initilized){
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * image_width + ix;
    unsigned int normal_idx = iy * image_height + ix;
    //unsigned int image_idx = iy * image_width * 3 + ix;
    
     // check boundary condition
    //if (ix >= image_width || iy >= image_height) return;
    
    
    int r, g, b; 
    r = camera_rgb_image[idx * 3];
    g = camera_rgb_image[idx * 3 + 1];
    b = camera_rgb_image[idx * 3 + 2];
	
   
    // maybe use cuda math function for speed-up
    //int r_idx = r/8;
    //int g_idx = g/8;
    //int b_idx = b/8;
    
    int r_idx = __fdividef(r, 8.0f);
    int g_idx = __fdividef(g, 8.0f);
    int b_idx = __fdividef(b, 8.0f);
    
    int histogram_idx = (r_idx + (g_idx * 32)) * 32 + b_idx;
    
    // watchout for atomic operation!
    if(binary_mask_image[normal_idx] > 0){
		atomicAdd(&not_normalized_f[histogram_idx], 1.0f);
		atomicAdd(&total_pixel_f_and_b[0], 1);
	}else{
		atomicAdd(&not_normalized_b[histogram_idx], 1.0f);
		atomicAdd(&total_pixel_f_and_b[1], 1); // this operation can be optimized : background_pixel = Total_pixels - foreground_pixel
	}
}

__global__ void g_HistogramUpdate(float merge_alpha_f, float merge_alpha_b, float* not_normalized_f, float* not_normalized_b, int* total_pixel_f_and_b, float* normalized_f, float* normalized_b, bool flag_already_initilized){
	unsigned int histogram_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
	float sumHistogramForeground, sumHistogramBackground;
	float total_f, total_b;
	
	total_f = total_pixel_f_and_b[0];
	total_b = total_pixel_f_and_b[1];
	sumHistogramForeground = (total_f != 0) ? __fdividef(1.0f, total_f) : 0.0f;
	sumHistogramBackground = (total_b != 0) ? __fdividef(1.0f, total_b) : 0.0f;
	
	if (flag_already_initilized){
		normalized_f[histogram_idx] = normalized_f[histogram_idx] * (1.0f - merge_alpha_f) + not_normalized_f[histogram_idx] * sumHistogramForeground * merge_alpha_f;
		normalized_b[histogram_idx] = normalized_b[histogram_idx] * (1.0f - merge_alpha_b) + not_normalized_b[histogram_idx] * sumHistogramBackground * merge_alpha_b;
	}else{
		normalized_f[histogram_idx] = not_normalized_f[histogram_idx] * sumHistogramForeground;
		normalized_b[histogram_idx] = not_normalized_b[histogram_idx] * sumHistogramBackground;
		}
}

__global__ void image_hsv_histogram_kernal(float merge_alpha_f, int* total_pixel_f_and_b, float* hsv_hist_not, float* hsv_hist_norm, bool flag_already_initilized_hsv){
	unsigned int histogram_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
	float sumHistogramForeground; //, sumHistogramBackground;
	float total_f; //, total_b;
	
	total_f = total_pixel_f_and_b[0];
	//total_b = total_pixel_f_and_b[1];
	sumHistogramForeground = (total_f != 0) ? __fdividef(1.0f, total_f) : 0.0f;
	//sumHistogramBackground = (total_b != 0) ? __fdividef(1.0f, total_b) : 0.0f;
	
	if (flag_already_initilized_hsv){
		hsv_hist_norm[histogram_idx] = hsv_hist_norm[histogram_idx] * (1.0f - merge_alpha_f) + hsv_hist_not[histogram_idx] * sumHistogramForeground * merge_alpha_f;
	}else{
		hsv_hist_norm[histogram_idx] = hsv_hist_not[histogram_idx] * sumHistogramForeground;
	}
}

/// warpper for image histogram kernal
__host__ void h_HistogramCalculate(float merge_alpha_f, float merge_alpha_b, unsigned char* camera_rgb_image, unsigned char* binary_mask_image, float* not_normalized_f, float* not_normalized_b, float* normalized_f, float* normalized_b, int* total_pixel_f_and_b, int image_height, int image_width, int flag_already_initilized, int level, cudaStream_t stream = 0){
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 32;
		grid.y = 32;
		block.x = 16;
		block.y = 16;
	}else if(level == 1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
	}else{
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
	}
	g_HistogramCalculate<<<grid, block, 0, stream>>>(merge_alpha_f, merge_alpha_b, camera_rgb_image, binary_mask_image, not_normalized_f, not_normalized_b, normalized_f, normalized_b, total_pixel_f_and_b, image_height, image_width, flag_already_initilized);
	
	dim3 grid_2(512);
	dim3 block_2(64); // 64 = 32^3 / 512 = 32768 / 512
	g_HistogramUpdate<<<grid_2, block_2, 0, stream>>>(merge_alpha_f, merge_alpha_b, not_normalized_f, not_normalized_b, total_pixel_f_and_b, normalized_f, normalized_b, flag_already_initilized);
	
		
	//CUDA_CHECK(cudaMemset(not_normalized_f, 0, 32 * 32 * 32 * sizeof(float))); // if this ready necessary?
	//CUDA_CHECK(cudaMemset(not_normalized_b, 0, 32 * 32 * 32 * sizeof(float)));
	//CUDA_CHECK(cudaMemset(total_pixel_f_and_b, 0, 2 * sizeof(int)));
	CUDA_CHECK(cudaMemsetAsync(not_normalized_f, 0, 32 * 32 * 32 * sizeof(float), stream)); // if this ready necessary?
	CUDA_CHECK(cudaMemsetAsync(not_normalized_b, 0, 32 * 32 * 32 * sizeof(float), stream));
	CUDA_CHECK(cudaMemsetAsync(total_pixel_f_and_b, 0, 2 * sizeof(int), stream));
}

/*
/// Image histogram kernal
__global__ void image_histogram_calculate_kernal(float merge_alpha_f, float merge_alpha_b, 
												unsigned char* camera_rgb_image_1, unsigned char* binary_mask_image_1, float* not_normalized_f_1, float* not_normalized_b_1, float* normalized_f_1, float* normalized_b_1, int* total_pixel_f_and_b_1,
												unsigned char* camera_rgb_image_2, unsigned char* binary_mask_image_2, float* not_normalized_f_2, float* not_normalized_b_2, float* normalized_f_2, float* normalized_b_2, int* total_pixel_f_and_b_2,
												int image_height, int image_width, int flag_already_initilized_1, int flag_already_initilized_2){
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * image_width + ix;
    unsigned int normal_idx = iy * image_height + ix;
    //unsigned int image_idx = iy * image_width * 3 + ix;
    
     // check boundary condition
    //if (ix >= image_width || iy >= image_height) return;
    
    int r_1, g_1, b_1;
    r_1 = camera_rgb_image_1[idx * 3];
    g_1 = camera_rgb_image_1[idx * 3 + 1];
    b_1 = camera_rgb_image_1[idx * 3 + 2];
    int r_2, g_2, b_2;
    r_2 = camera_rgb_image_2[idx * 3];
    g_2 = camera_rgb_image_2[idx * 3 + 1];
    b_2 = camera_rgb_image_2[idx * 3 + 2];
    // maybe use cuda math function for speed-up
    //int r_idx_1 = r_1/8;
    //int g_idx_1 = g_1/8;
    //int b_idx_1 = b_1/8;
    
    int r_idx_1 = __fdividef(r_1, 8.0f);
    int g_idx_1 = __fdividef(g_1, 8.0f);
    int b_idx_1 = __fdividef(b_1, 8.0f);
    int r_idx_2 = __fdividef(r_2, 8.0f);
    int g_idx_2 = __fdividef(g_2, 8.0f);
    int b_idx_2 = __fdividef(b_2, 8.0f);
    
    int histogram_idx_1 = (r_idx_1 + (g_idx_1 * 32)) * 32 + b_idx_1;
    int histogram_idx_2 = (r_idx_2 + (g_idx_2 * 32)) * 32 + b_idx_2;
    
    // watchout for atomic operation!
    if(binary_mask_image_1[normal_idx] > 0){
		atomicAdd(&not_normalized_f_1[histogram_idx_1], 1.0f);
		atomicAdd(&total_pixel_f_and_b_1[0], 1);
	}else{
		atomicAdd(&not_normalized_b_1[histogram_idx_1], 1.0f);
		atomicAdd(&total_pixel_f_and_b_1[1], 1); // this operation can be optimized : background_pixel = Total_pixels - foreground_pixel
	}
	if(binary_mask_image_2[normal_idx] > 0){
		atomicAdd(&not_normalized_f_2[histogram_idx_2], 1.0f);
		atomicAdd(&total_pixel_f_and_b_2[0], 1);
	}else{
		atomicAdd(&not_normalized_b_2[histogram_idx_1], 1.0f);
		atomicAdd(&total_pixel_f_and_b_2[1], 1); // this operation can be optimized : background_pixel = Total_pixels - foreground_pixel
	}
}

__global__ void image_histogram_update_kernal(float merge_alpha_f, float merge_alpha_b, float* not_normalized_f_1, float* not_normalized_b_1, int* total_pixel_f_and_b_1, float* normalized_f_1, float* normalized_b_1, bool flag_already_initilized_1,
											float* not_normalized_f_2, float* not_normalized_b_2, int* total_pixel_f_and_b_2, float* normalized_f_2, float* normalized_b_2, bool flag_already_initilized_2){
	unsigned int histogram_idx_1 = blockIdx.x * blockDim.x + threadIdx.x;
    
	float sumHistogramForeground_1, sumHistogramBackground_1;
	float sumHistogramForeground_2, sumHistogramBackground_2;
	float total_f_1, total_b_1;
	float total_f_2, total_b_2;
	
	total_f_1 = total_pixel_f_and_b_1[0];
	total_b_1 = total_pixel_f_and_b_1[1];
	sumHistogramForeground_1 = (total_f_1 != 0) ? __fdividef(1.0f, total_f_1) : 0.0f;
	sumHistogramBackground_1 = (total_b_1 != 0) ? __fdividef(1.0f, total_b_1) : 0.0f;
	total_f_2 = total_pixel_f_and_b_2[0];
	total_b_2 = total_pixel_f_and_b_2[1];
	sumHistogramForeground_2 = (total_f_2 != 0) ? __fdividef(1.0f, total_f_2) : 0.0f;
	sumHistogramBackground_2 = (total_b_2 != 0) ? __fdividef(1.0f, total_b_2) : 0.0f;

	if (flag_already_initilized_1){
		normalized_f_1[histogram_idx_1] = normalized_f_1[histogram_idx_1] * (1.0f - merge_alpha_f) + not_normalized_f_1[histogram_idx_1] * sumHistogramForeground_1 * merge_alpha_f;
		normalized_b_1[histogram_idx_1] = normalized_b_1[histogram_idx_1] * (1.0f - merge_alpha_b) + not_normalized_b_1[histogram_idx_1] * sumHistogramBackground_1 * merge_alpha_b;
		normalized_f_2[histogram_idx_1] = normalized_f_2[histogram_idx_1] * (1.0f - merge_alpha_f) + not_normalized_f_2[histogram_idx_1] * sumHistogramForeground_2 * merge_alpha_f;
		normalized_b_2[histogram_idx_1] = normalized_b_2[histogram_idx_1] * (1.0f - merge_alpha_b) + not_normalized_b_2[histogram_idx_1] * sumHistogramBackground_2 * merge_alpha_b;
	}else{
		normalized_f_1[histogram_idx_1] = not_normalized_f_1[histogram_idx_1] * sumHistogramForeground_1;
		normalized_b_1[histogram_idx_1] = not_normalized_b_1[histogram_idx_1] * sumHistogramBackground_1;
		normalized_f_2[histogram_idx_1] = not_normalized_f_2[histogram_idx_1] * sumHistogramForeground_2;
		normalized_b_2[histogram_idx_1] = not_normalized_b_2[histogram_idx_1] * sumHistogramBackground_2;
	}
}

/// warpper for image histogram kernal
/// warpper for image histogram kernal
__host__ void launch_kernal_calculate_histogram(float merge_alpha_f, float merge_alpha_b, 
												unsigned char* camera_rgb_image_1, unsigned char* binary_mask_image_1, float* not_normalized_f_1, float* not_normalized_b_1, float* normalized_f_1, float* normalized_b_1, int* total_pixel_f_and_b_1,
												unsigned char* camera_rgb_image_2, unsigned char* binary_mask_image_2, float* not_normalized_f_2, float* not_normalized_b_2, float* normalized_f_2, float* normalized_b_2, int* total_pixel_f_and_b_2,
												int image_height, int image_width, int flag_already_initilized_1, int flag_already_initilized_2, int level, cudaStream_t stream = 0){
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 32;
		grid.y = 32;
		block.x = 16;
		block.y = 16;
	}else if(level == 1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
	}else{
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
	}
	image_histogram_calculate_kernal<<<grid, block, 0, stream>>>(merge_alpha_f, merge_alpha_b, camera_rgb_image_1, binary_mask_image_1, not_normalized_f_1, not_normalized_b_1, normalized_f_1, normalized_b_1, total_pixel_f_and_b_1, 
																camera_rgb_image_2, binary_mask_image_2, not_normalized_f_2, not_normalized_b_2, normalized_f_2, normalized_b_2, total_pixel_f_and_b_2,
																image_height, image_width, flag_already_initilized_1, flag_already_initilized_2);
	
	dim3 grid_2(512);
	dim3 block_2(64); // 64 = 32^3 / 512 = 32768 / 512
	image_histogram_update_kernal<<<grid_2, block_2, 0, stream>>>(merge_alpha_f, merge_alpha_b, not_normalized_f_1, not_normalized_b_1, total_pixel_f_and_b_1, normalized_f_1, normalized_b_1, flag_already_initilized_1,
																not_normalized_f_2, not_normalized_b_2, total_pixel_f_and_b_2, normalized_f_2, normalized_b_2, flag_already_initilized_2);
	//CUDA_CHECK(cudaMemset(not_normalized_f, 0, 32 * 32 * 32 * sizeof(float))); // if this ready necessary?
	//CUDA_CHECK(cudaMemset(not_normalized_b, 0, 32 * 32 * 32 * sizeof(float)));
	//CUDA_CHECK(cudaMemset(total_pixel_f_and_b, 0, 2 * sizeof(int)));
	CUDA_CHECK(cudaMemsetAsync(not_normalized_f_1, 0, 32 * 32 * 32 * sizeof(float), stream)); // if this ready necessary?
	CUDA_CHECK(cudaMemsetAsync(not_normalized_b_1, 0, 32 * 32 * 32 * sizeof(float), stream));
	CUDA_CHECK(cudaMemsetAsync(total_pixel_f_and_b_1, 0, 2 * sizeof(int), stream));
	CUDA_CHECK(cudaMemsetAsync(not_normalized_f_2, 0, 32 * 32 * 32 * sizeof(float), stream)); // if this ready necessary?
	CUDA_CHECK(cudaMemsetAsync(not_normalized_b_2, 0, 32 * 32 * 32 * sizeof(float), stream));
	CUDA_CHECK(cudaMemsetAsync(total_pixel_f_and_b_2, 0, 2 * sizeof(int), stream));
}
*/
/// Image distance-transform kernal
// first step calculation of Image Signed-Distance-Transfrom
__global__ void processDT_step1(unsigned char* gray_image, float* dt_image_step1, int* dt_image_pos_x, int* dt_image_pos_y_step1, int dt_width, int dt_height, int dt_full_width, int min_x, int min_y, int max_x, int max_y){
	int j, i_original;
	int pre_v_zero = min_y;
	
	int col_index_i, col_index_j, row_index, dt_height_original, col_index_min;
	
	int offset_x = min_x + threadIdx.x + blockIdx.x * blockDim.x;
	
	if (offset_x >= max_x){
		return;
	}
	
	row_index = offset_x;
	dt_height_original = dt_height + min_y;
	col_index_min = row_index + (min_y * dt_full_width);
	
	// Enter main loop
	for(i_original = min_y; i_original < dt_height_original; i_original++){
		col_index_i = row_index + (i_original * dt_full_width);
		dt_image_step1[col_index_i] = INF_INT;// 0xFFFF is better?
		dt_image_pos_y_step1[col_index_i] = INF_INT;// 0xFFFF is better?
		
		if (gray_image[col_index_i] != 0 || i_original == dt_height_original - 1 || i_original == min_y){
			if ((pre_v_zero == min_y) && gray_image[col_index_min] == 0 && i_original != min_y && i_original != dt_height_original - 1){
				for (j = i_original; j >= pre_v_zero; j--){
					col_index_j = row_index + (j * dt_full_width);
					dt_image_step1[col_index_j] = __mul24(i_original - j, i_original - j);// define square
					dt_image_pos_y_step1[col_index_j] = i_original;
				}
				pre_v_zero = i_original;
				continue;
			}
			
			if (i_original == dt_height_original - 1 && pre_v_zero == min_y && gray_image[col_index_min] != 0){
				for (j = i_original; j >= pre_v_zero; j--){
					col_index_j = row_index + (j * dt_full_width);
					dt_image_step1[col_index_j] = __mul24(i_original - j, i_original - j);
					dt_image_pos_y_step1[col_index_j] = i_original;
				}
				pre_v_zero = i_original;
				continue;
			}
			
			if (i_original == dt_height_original - 1 && gray_image[col_index_i] == 0 && pre_v_zero != min_y){
				for (j = i_original; j >= pre_v_zero; j--){
					col_index_j = row_index + (j * dt_full_width);
					dt_image_step1[col_index_j] = __mul24(j - pre_v_zero, j - pre_v_zero);
					dt_image_pos_y_step1[col_index_j] = pre_v_zero;
				}
			pre_v_zero = i_original;
			continue;
			}
			
			if (((i_original == dt_height_original - 1) || (pre_v_zero == min_y && i_original == min_y )) && gray_image[col_index_i] == 0){
				continue;
			}
			
			for (j = i_original; j >= i_original - (i_original - pre_v_zero)/2; j--){
				col_index_j = row_index + (j * dt_full_width);
				dt_image_step1[col_index_j] = __mul24(i_original - j, i_original - j);
				dt_image_pos_y_step1[col_index_j] = i_original;
			}

			for (j = pre_v_zero; j < i_original - (i_original - pre_v_zero)/2; j++){
				col_index_j = row_index + (j * dt_full_width);
				dt_image_step1[col_index_j] = __mul24(j - pre_v_zero, j - pre_v_zero);
				dt_image_pos_y_step1[col_index_j] = pre_v_zero;
			}
			
			pre_v_zero = i_original;
		}
	}
}

// second step calculation of Image Signed-Distance-Transfrom
// this is the normal one
/**/
__global__ void processDT_step2(float* dt_image_step2, int dt_full_width, int dt_full_height, float* dt_image_step1, float* z_image, int* v_image, unsigned char* sign_mask, int* dt_image_pos_x, int* dt_image_pos_y_step1, int* dt_image_pos_y_step2, int dt_width, int dt_height, int min_x, int min_y, int max_x, int max_y){
	//int offset_x = min_x;
	//int offset_y = threadIdx.x + (blockIdx.x * blockDim.x) + min_y;
	//int idx = threadIdx.x + (blockIdx.x * blockDim.x);
	//if (offset_x >= max_x || offset_y >= max_y){
		//return;
	//}
	
	int row = threadIdx.x + blockIdx.x * blockDim.x;
	if (row >= dt_height) return;
	int offset = row * dt_full_width;
	
	float* f = dt_image_step1 + offset;

	float* d = dt_image_step2 + offset;
	
	//float* he = H_e + offset;
	//float* de = delta_e + offset;
	
	float* z = z_image + offset;
	int* v = v_image + offset;

	int* f_pos = dt_image_pos_y_step1 + offset;
	int* pos_x_row = dt_image_pos_x + offset;
	int* pos_y_row = dt_image_pos_y_step2 + offset;

	unsigned char* sign_mask_row = sign_mask + offset;

	int k = 0, q, dq;
	int dist; //band_size_squared = 64; 
	//band_size_squared = __mul24(band_size, band_size); // maybe use cuda math library for speedup?

	float fqpqq, s;
	v[0] = 0;
	z[0] = -INF_INT;
	z[1] = +INF_INT;
	
	for (q = 0; q < dt_width; q++){
		if (f[q] != +INF_INT){
			fqpqq = f[q] + __mul24(q, q);
			dq = 2 * q;

			s = (q == 0) ? (fqpqq - (f[v[k]] + __mul24(v[k], v[k]))) : __fdividef((fqpqq - (f[v[k]] + __mul24(v[k], v[k]))),(dq - __mul24(2, v[k])));//define IMUL

			while (s <= z[k]){
				k--;
				if (k < 0){
					break;
				}
				s = (q == 0) ? (fqpqq - (f[v[k]] + __mul24(v[k], v[k]))) : __fdividef((fqpqq - (f[v[k]] + __mul24(v[k], v[k]))),(dq - __mul24(2, v[k])));
			}
		
		k++;
		v[k] = q;
		z[k] = s;
		}else{
			s = (f[v[k]] == +INF_INT) ? 0 : +INF_INT;
			k++;
			v[k] = q;
			z[k] = s;
			z[k+1] = +INF_INT;
		}
	}
	
	k = 0;
	for (q = 0; q < dt_width; q++){
		while (z[k+1] < q && (k+1) < dt_width){
			k++;
		}
		
		if (v[k] < dt_width){
			dist = __mul24(q - v[k], q - v[k]) + f[v[k]];
			//if (dist < band_size_squared){
				
				//d[q] = __fsqrt_ru(__mul24(q - v[k], q - v[k]) + f[v[k]]);
				//d[q] = __fsqrt_ru(dist);
				int px = v[k] + min_x;
				int py_raw = f_pos[v[k]];
				bool py_valid = (py_raw >= min_y && py_raw < max_y);
				int py = py_raw;
				if (px < min_x) px = min_x;
				else if (px >= max_x) px = max_x - 1;
				if (py < min_y) py = min_y;
				else if (py >= max_y) py = max_y - 1;
				pos_x_row[q] = px;
				pos_y_row[q] = py;
				if (py_valid) {
					d[q] = (sign_mask_row[q] == sign_mask[px + ( py * dt_width )]) ? -__fsqrt_ru(dist) : __fsqrt_ru(dist);
				} else {
					d[q] = __fsqrt_ru(dist);
				}
			//}
		}
  }
  
}

/// warpper for distance-transfrom kernal
__host__ void launch_kernal_processDT(float* image_dt, int* pos_x_dt, int* pos_y_dt, unsigned char* gray_image, unsigned char* sign_mask, int* roi, float* dt_image_step1, int* dt_image_pos_y_step1, float* dt_z_image, int* dt_v_image, cudaStream_t stream = 0){
	//processDT(image_dt, pos_x_dt, pos_y_dt, gray_image, sign_mask, roi, band_size, dt_image_step1, dt_image_pos_y_step1, dt_z_image, dt_v_image);
	int image_full_width = roi[4];
	int image_full_height = roi[5];

	// grid, blocks for calculate distance-transform
	dim3 block_dt_column(4);
	dim3 block_dt_row(2);
	dim3 grid_dt_column((image_full_width + block_dt_column.x - 1) / block_dt_column.x);
	dim3 grid_dt_row((image_full_height + block_dt_row.x - 1) / block_dt_row.x);
	
	// grid, blocks for calculate H_e and delta_e
	//dim3 grid_stepFunc(16, 32);
	//dim3 block_stepFunc(32, 16);

	//CUDA_CHECK(cudaMemset(dt_image_step1, 0, (width_roi) * (height_roi) * sizeof(float)));// before is (width_roi/height_roi) + 16
	//CUDA_CHECK(cudaMemset(image_dt, 0, (width_roi) * (height_roi) * sizeof(float)));
	//CUDA_CHECK(cudaMemset(pos_x_dt, -1, (width_roi) * (height_roi) * sizeof(int)));
	//CUDA_CHECK(cudaMemset(pos_y_dt, -1, (width_roi) * (height_roi) * sizeof(int)));
	CUDA_CHECK(cudaMemsetAsync(dt_image_step1, 0, (image_full_width) * (image_full_height) * sizeof(float), stream));
	CUDA_CHECK(cudaMemsetAsync(image_dt, 0, (image_full_width) * (image_full_height) * sizeof(float), stream));
	CUDA_CHECK(cudaMemsetAsync(pos_x_dt, -1, (image_full_width) * (image_full_height) * sizeof(int), stream));
	CUDA_CHECK(cudaMemsetAsync(pos_y_dt, -1, (image_full_width) * (image_full_height) * sizeof(int), stream));
	
	processDT_step1<<<grid_dt_column, block_dt_column, 0, stream>>>(gray_image, dt_image_step1, pos_x_dt, dt_image_pos_y_step1, image_full_width, image_full_height, image_full_width, roi[0], roi[1], roi[2], roi[3]);
	//CUDA_CHECK(cudaDeviceSynchronize());
	processDT_step2<<<grid_dt_row, block_dt_row, 0, stream>>>(image_dt, image_full_width, image_full_height, dt_image_step1, dt_z_image, dt_v_image, sign_mask, pos_x_dt, dt_image_pos_y_step1, pos_y_dt, image_full_width, image_full_height, roi[0], roi[1], roi[2], roi[3]);
}

/// 2020.11.27
// parallel computing function for Jacobian and Hessian of 6-Dof pose
/*----------------------------------------------------------------------------------------------------------------------------
関数名　process_JACOBIN_proposed
内容　　ヤコビ行列の計算
備考　　2022.9 テクスチャエネルギーの導入
-------------------------------------------------------------------------------------*/
__global__ void g_JacobianCalculation(float* J_0, float* J_1, float* J_2, float* J_3, float* J_4, float* J_5,
										float* J_00, float* J_01, float* J_02, float* J_03, float* J_04, float* J_05, 
										float* J_11, float* J_12, float* J_13, float* J_14, float* J_15, 
										float* J_22, float* J_23, float* J_24, float* J_25, 
										float* J_33, float* J_34, float* J_35, 
										float* J_44, float* J_45, 
										float* J_55, 
										float pwp3d_energy_smooth_func_const, float contour_lamda,
										float texture_energy_smooth_func_const, float texture_lamda,
										char* sdf_image_1, unsigned char* binary_image_1,
										unsigned char* occ_mask_1,                
										float* gl_depth_map_1,
										unsigned char* gray_image_now_1, unsigned char* gray_image_pre_1, 
										unsigned char* camera_rgb_image_1,
										float* camera_matrix_k, float* inverse_camera_matrix_k, 
										float* histogram_pf_1, float* histogram_pb_1, 
										float Z_f, float Z_n, int width, int height){
			
	/// map thread index to image coordinates
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * width + ix;
 	unsigned int normal_level2_idx = iy * width + ix;

	if (ix >= (unsigned)width || iy >= (unsigned)height) return;
	bool is_occ = (occ_mask_1 != nullptr) && (occ_mask_1[idx] != 0);
	
    
	float J0_1 = 0, J1_1 = 0, J2_1 = 0, J3_1 = 0, J4_1 = 0, J5_1 = 0; 
	float J0_t_1 = 0, J1_t_1 = 0, J2_t_1 = 0, J3_t_1 = 0, J4_t_1 = 0, J5_t_1 = 0; 
    float F_1 = 0;
	
	// 輪郭エネルギーのヘビサイド関数の計算
	float H_contour_1, delta_H_contour_1;
	float s_contour = pwp3d_energy_smooth_func_const;
	float v_1 = sdf_image_1[normal_level2_idx]; //sqrtf(sdf_image[normal_level2_idx * 3]); 
	float value_1 = binary_image_1[normal_level2_idx]?-v_1:v_1; //inner : -v , outer : v
	H_contour_1 = contour_lamda / CUDART_PI_F * ( -atanf( s_contour * value_1 ) + CUDART_PI_F / 2 ); //Heavy side step function
	delta_H_contour_1 = contour_lamda * s_contour / ( CUDART_PI_F * value_1 * value_1 * s_contour * s_contour + CUDART_PI_F );
	
	//テクスチャエネルギーのヘビサイド関数の計算
	float H_texture_1 , delta_H_texture_1;
	float s_texture=texture_energy_smooth_func_const;
	int diff_texture_1 = gray_image_pre_1 [ idx ] - gray_image_now_1 [ idx ];
	H_texture_1 = texture_lamda / CUDART_PI_F * ( atanf ( s_texture * ( diff_texture_1 ) ) + CUDART_PI_F / 2) - texture_lamda / 2;
	delta_H_texture_1 = texture_lamda * s_texture / ( CUDART_PI_F * ( 1 + s_texture * s_texture * ( diff_texture_1 ) * ( diff_texture_1 ) ) );
	
	// sdf,textureの勾配の変数
	float diff_num = 0.5f;
	float dt_right_pixel_1 = 0, dt_left_pixel_1 = 0, dt_up_pixel_1 = 0, dt_down_pixel_1 = 0;
	float sdf_diff_x_1 = 0, sdf_diff_y_1 = 0;
	float texture_diff_x_1=0, texture_diff_y_1=0;
	
	if (ix != 0 && iy != 0 && ix != (width - 1) && iy != (height - 1)){
		texture_diff_x_1 = 0.5*( gray_image_pre_1 [ iy * width + ix +1] - gray_image_pre_1 [ iy * width + ix -1]);
		texture_diff_y_1 = 0.5*( gray_image_pre_1 [( iy + 1) * width + ix ] - gray_image_pre_1 [( iy - 1) * width + ix ]);
		
		dt_right_pixel_1 = binary_image_1[(iy * height + ix + 1)]?-(sdf_image_1[(iy * height + ix + 1) ]):(sdf_image_1[(iy * height + ix + 1) ]);
		dt_left_pixel_1 = binary_image_1[(iy * height + ix - 1)]?-(sdf_image_1[(iy * height + ix - 1) ]):(sdf_image_1[(iy * height + ix - 1) ]);
		dt_up_pixel_1 = binary_image_1[(( iy + 1) * height + ix)]?-(sdf_image_1[(( iy + 1) * height + ix)]):(sdf_image_1[(( iy + 1) * height + ix) ]);
		dt_down_pixel_1 = binary_image_1[(( iy - 1) * height + ix)]?-(sdf_image_1[(( iy - 1) * height + ix) ]):(sdf_image_1[(( iy - 1) * height + ix) ]);
		sdf_diff_x_1 = diff_num * (dt_right_pixel_1 - dt_left_pixel_1);
		sdf_diff_y_1 = diff_num * (dt_up_pixel_1 - dt_down_pixel_1);

		// define back-projection X_1,Y_1,Z_1
		float Zn = Z_n;
		float Zf = Z_f;
		float X_1 = 0, Y_1 = 0, Z_1 = 0, Z2_1 = 0;
		
		// define contour histogram
		int histogram_idx_1 = 0;
		int r_index_1 = 0, g_index_1 = 0, b_index_1 = 0;
		int r_1 = 0, g_1 = 0, b_1 = 0;
		float p_f_1 = 0, p_b_1 = 0;
		
		// define contour jacobian
		float diff_F_1 = 0;
		float e1_1 = 0, e2_1 = 0, e3_1 = 0;
		float e1_t_1 = 0 , e2_t_1 = 0 , e3_t_1 = 0;
		
		//投影行列の成分
		float fx=camera_matrix_k[0]; //投影行列のfx。
		float fy=camera_matrix_k[4]; //投影行列のfy。
		// 対象画素の画素値を求める。
		r_1 = camera_rgb_image_1[idx * 3];
		g_1 = camera_rgb_image_1[idx * 3 + 1];
		b_1 = camera_rgb_image_1[idx * 3 + 2];
		
		//画素値の分類をする(事後確率を求めるため)。
		r_index_1 = __fdividef(r_1, 8.0f);
		g_index_1 = __fdividef(g_1, 8.0f);
		b_index_1 = __fdividef(b_1, 8.0f);
		histogram_idx_1 = (r_index_1 + (g_index_1 * 32)) * 32 + b_index_1; //color index number
			
		//事後確率を求める。
		p_f_1 = histogram_pf_1[histogram_idx_1] + 0.0000001f; //foreground color amount of idx
		p_b_1 = histogram_pb_1[histogram_idx_1] + 0.0000001f; //background color amout of idx
		
		/*-------------------------------------------------------------------------------------------
		カメラ１のヤコビアンを求める.J0~J5を求めることが最終ゴール。
		---------------------------------------------------------------------------------------------*/
		float depth_1 = gl_depth_map_1[idx];
		if ( depth_1  > 0.5 ){
			// X1,Y1,Z1を,depth値から求める。
			Z_1 = __fdividef( 2.0f * Zn * Zf , ( Zf + Zn - ( 2.0f * (gl_depth_map_1[idx]) - 1.0f ) * ( Zf - Zn )) );
			X_1 = Z_1 * ( inverse_camera_matrix_k[0] * ix + inverse_camera_matrix_k[2] );
			Y_1 = Z_1 * ( inverse_camera_matrix_k[4] * iy + inverse_camera_matrix_k[5] );
			Z2_1 = Z_1 * Z_1;

			// dΦ/dXを求める(1×3ベクトル)。
			e1_1 = sdf_diff_x_1 * fx / Z_1; //dΦ/dX.
			e2_1 = sdf_diff_y_1 * fy / Z_1; //dΦ/dY.
			e3_1 = sdf_diff_x_1 * (-X_1) * fx / Z2_1 + sdf_diff_y_1 * (-Y_1) * fy / Z2_1; //dΦ/dZ.

			//輪郭エネルギー関数(E_contour)を求める
			F_1 = -log( H_contour_1 * p_f_1 + ( 1 - H_contour_1 ) * p_b_1 );

			//dE_contour/dHを求める.
			diff_F_1 = (p_f_1 - p_b_1) / ( H_contour_1 * ( p_f_1 - p_b_1 ) + p_b_1 ) * delta_H_contour_1;
	
			// ヤコビアン dE_contour/dξ　を求める。
			J0_1 = diff_F_1 * ((-Z_1) * e2_1 +  Y_1 * e3_1);
			J1_1 = diff_F_1 * ( Z_1 * e1_1 + (-X_1) * e3_1);
			J2_1 = diff_F_1 * ((-Y_1) * e1_1 +  X_1 * e2_1);
			J3_1 = diff_F_1 * (e1_1);
			J4_1 = diff_F_1 * (e2_1);
			J5_1 = diff_F_1 * (e3_1);

			//テクスチャエネルギーのヤコビアンの計算。
			e1_t_1 = texture_diff_x_1 * fx / Z_1 ;
			e2_t_1 = texture_diff_y_1 * fy / Z_1 ;
			e3_t_1 = texture_diff_x_1 * ( - X_1 ) * fx / Z2_1 + texture_diff_y_1 * ( - Y_1 ) * fy / Z2_1 ;
			J0_t_1 = delta_H_texture_1 * (( - Z_1 ) * e2_t_1 + Y_1 * e3_t_1 );
			J1_t_1 = delta_H_texture_1 * ( Z_1 * e1_t_1 + ( - X_1 ) * e3_t_1 );
			J2_t_1 = delta_H_texture_1 * (( - Y_1 ) * e1_t_1 + X_1 * e2_t_1 );
			J3_t_1 = delta_H_texture_1 * ( e1_t_1 );
			J4_t_1 = delta_H_texture_1 * ( e2_t_1 );
			J5_t_1 = delta_H_texture_1 * ( e3_t_1 );
		}
	}
	if (is_occ) {
    // contour + texture 모두 제거
    F_1 = 0.0f;
    J0_1 = 0.0f; J1_1 = 0.0f; J2_1 = 0.0f;
    J3_1 = 0.0f; J4_1 = 0.0f; J5_1 = 0.0f;
    J0_t_1 = 0.0f; J1_t_1 = 0.0f; J2_t_1 = 0.0f;
    J3_t_1 = 0.0f; J4_t_1 = 0.0f; J5_t_1 = 0.0f;
    H_texture_1 = 0.0f;
}

	// Assign value to device memory
	J_0[normal_level2_idx] = F_1 * J0_1 + H_texture_1 * J0_t_1;
	J_1[normal_level2_idx] = F_1 * J1_1 + H_texture_1 * J1_t_1;
	J_2[normal_level2_idx] = F_1 * J2_1 + H_texture_1 * J2_t_1;
	J_3[normal_level2_idx] = F_1 * J3_1 + H_texture_1 * J3_t_1;
	J_4[normal_level2_idx] = F_1 * J4_1 + H_texture_1 * J4_t_1;
	J_5[normal_level2_idx] = F_1 * J5_1 + H_texture_1 * J5_t_1;
	
	J_00[normal_level2_idx] = J0_1 * J0_1 + J0_t_1 * J0_t_1;
	J_01[normal_level2_idx] = J0_1 * J1_1 + J0_t_1 * J1_t_1;
	J_02[normal_level2_idx] = J0_1 * J2_1 + J0_t_1 * J2_t_1;
	J_03[normal_level2_idx] = J0_1 * J3_1 + J0_t_1 * J3_t_1;
	J_04[normal_level2_idx] = J0_1 * J4_1 + J0_t_1 * J4_t_1;
	J_05[normal_level2_idx] = J0_1 * J5_1 + J0_t_1 * J5_t_1;
	
	J_11[normal_level2_idx] = J1_1 * J1_1 + J1_t_1 * J1_t_1;
	J_12[normal_level2_idx] = J1_1 * J2_1 + J1_t_1 * J2_t_1;
	J_13[normal_level2_idx] = J1_1 * J3_1 + J1_t_1 * J3_t_1;
	J_14[normal_level2_idx] = J1_1 * J4_1 + J1_t_1 * J4_t_1;
	J_15[normal_level2_idx] = J1_1 * J5_1 + J1_t_1 * J5_t_1;
	
	J_22[normal_level2_idx] = J2_1 * J2_1 + J2_t_1 * J2_t_1;
	J_23[normal_level2_idx] = J2_1 * J3_1 + J2_t_1 * J3_t_1;
	J_24[normal_level2_idx] = J2_1 * J4_1 + J2_t_1 * J4_t_1;
	J_25[normal_level2_idx] = J2_1 * J5_1 + J2_t_1 * J5_t_1;
	
	J_33[normal_level2_idx] = J3_1 * J3_1 + J3_t_1 * J3_t_1;
	J_34[normal_level2_idx] = J3_1 * J4_1 + J3_t_1 * J4_t_1;
	J_35[normal_level2_idx] = J3_1 * J5_1 + J3_t_1 * J5_t_1;
	
	J_44[normal_level2_idx] = J4_1 * J4_1 + J4_t_1 * J4_t_1;
	J_45[normal_level2_idx] = J4_1 * J5_1 + J4_t_1 * J5_t_1;
	
	J_55[normal_level2_idx] = J5_1 * J5_1 + J5_t_1 * J5_t_1;
	
	//__syncthreads();
}

/// warpper for process JACOBIN kernal
__host__ void h_JacobianCalculation(float* J_0, float* J_1, float* J_2, float* J_3, float* J_4, float* J_5,
										float* J_00, float* J_01, float* J_02, float* J_03, float* J_04, float* J_05, 
										float* J_11, float* J_12, float* J_13, float* J_14, float* J_15, 
										float* J_22, float* J_23, float* J_24, float* J_25, 
										float* J_33, float* J_34, float* J_35, 
										float* J_44, float* J_45, 
										float* J_55, 
										float pwp3d_energy_smooth_func_const, float lamda1,
										float texture_energy_smooth_func_const, float lamda2,
										char* sdf_image_1, unsigned char* binary_image_1,
										unsigned char* occ_mask_1, 
										float* gl_depth_map_1,
										unsigned char* gray_image_now_1, unsigned char* gray_image_pre_1, 
										unsigned char* camera_rgb_image_1,
										float* camera_matrix_k, float* inverse_camera_matrix_k, 
										float* histogram_pf_1, float* histogram_pb_1,
										float Z_f, float Z_n, int width, int height, int level){
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 32;
		grid.y = 32;
		block.x = 16;
		block.y = 16;
	}else if(level == 1){
		grid.x = 16;
		grid.y = 16;
		block.x = 16;
		block.y = 16;
	}else{
		grid.x = 8;
		grid.y = 8;
		block.x = 16;
		block.y = 16;
	}
	
	g_JacobianCalculation<<<grid, block>>>(J_0, J_1, J_2, J_3, J_4, J_5,
					J_00, J_01, J_02, J_03, J_04, J_05, 
					J_11, J_12, J_13, J_14, J_15, 
					J_22, J_23, J_24, J_25, 
					J_33, J_34, J_35, 
					J_44, J_45, 
					J_55, 
					pwp3d_energy_smooth_func_const, lamda1,
					texture_energy_smooth_func_const, lamda2,
					sdf_image_1, binary_image_1,
					occ_mask_1,
					gl_depth_map_1,
					gray_image_now_1, gray_image_pre_1,
					camera_rgb_image_1, 
					camera_matrix_k, inverse_camera_matrix_k, 
					histogram_pf_1, histogram_pb_1, 
					Z_f, Z_n, width, height);
}

/// kernal for matrix redunction (version 1.0)
__global__ void matrix_reduct(float *g_idata, float *g_odata, unsigned int n){
    extern __shared__ float smem[];

    // set thread ID
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x * 4 + threadIdx.x;

    // unrolling 4
    float tmpSum = 0;

    if (idx + 3 * blockDim.x < n)
    {
        float a1 = g_idata[idx];
        float a2 = g_idata[idx + blockDim.x];
        float a3 = g_idata[idx + 2 * blockDim.x];
        float a4 = g_idata[idx + 3 * blockDim.x];
        tmpSum = a1 + a2 + a3 + a4;
    }

    smem[tid] = tmpSum;
    __syncthreads();

    // in-place reduction in global memory
    if (blockDim.x >= 1024 && tid < 512)  smem[tid] += smem[tid + 512];

    __syncthreads();

    if (blockDim.x >= 512 && tid < 256)  smem[tid] += smem[tid + 256];

    __syncthreads();

    if (blockDim.x >= 256 && tid < 128) smem[tid] += smem[tid + 128];

    __syncthreads();

    if (blockDim.x >= 128 && tid < 64) smem[tid] += smem[tid + 64];

    __syncthreads();

    // unrolling warp
    if (tid < 32)
    {
        volatile float *vsmem = smem;
        vsmem[tid] += vsmem[tid + 32];
        vsmem[tid] += vsmem[tid + 16];
        vsmem[tid] += vsmem[tid +  8];
        vsmem[tid] += vsmem[tid +  4];
        vsmem[tid] += vsmem[tid +  2];
        vsmem[tid] += vsmem[tid +  1];
    }

    // write result for this block to global mem
    if (tid == 0) g_odata[blockIdx.x] = smem[0];
}

__host__ void launch_kernal_matrix_reduction(float* device_memory_out0, float* device_memory_in0, unsigned int length, cudaStream_t stream = 0){
	dim3 grid(4 * 512 / 4, 1);
	dim3 block(128, 1);
	matrix_reduct<<<grid, block, 128 * sizeof(float), stream>>>(device_memory_in0, device_memory_out0, length);
	matrix_reduct<<<grid, block, 128 * sizeof(float), stream>>>(device_memory_out0, device_memory_in0, length);
	//matrix_reduct<<<grid, block, 128 * sizeof(float), stream>>>(device_memory_out0, device_memory_in0, device_memory_out1, device_memory_in1, device_memory_out2, device_memory_in2, length);
}

/* ------------------------ */
/* UTILS CUDA FUNCTIONS */
/// Merge some matrix for speed up memory transfer
__global__ void g_JacobianHessianMerge(float* device_memory_result_matrix,
								float* device_memory_J0, float* device_memory_J1, float* device_memory_J2, float* device_memory_J3, float* device_memory_J4, float* device_memory_J5, 
								float* device_memory_J00, float* device_memory_J01, float* device_memory_J02, float* device_memory_J03, float* device_memory_J04, float* device_memory_J05, 
								float* device_memory_J11, float* device_memory_J12, float* device_memory_J13, float* device_memory_J14, float* device_memory_J15, 
								float* device_memory_J22, float* device_memory_J23, float* device_memory_J24, float* device_memory_J25, 
								float* device_memory_J33, float* device_memory_J34, float* device_memory_J35, 
								float* device_memory_J44, float* device_memory_J45,	
								float* device_memory_J55){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * 512 + ix;
    
    if (idx == 0){
		// fist 6 elements are Jaconbin
		device_memory_result_matrix[0] = device_memory_J0[0] ;
		device_memory_result_matrix[1] = device_memory_J1[0] ;
		device_memory_result_matrix[2] = device_memory_J2[0] ;
		device_memory_result_matrix[3] = device_memory_J3[0] ;
		device_memory_result_matrix[4] = device_memory_J4[0] ;
		device_memory_result_matrix[5] = device_memory_J5[0] ;
		
		// then is JJT
		device_memory_result_matrix[6] = device_memory_J00[0] ;
		device_memory_result_matrix[7] = device_memory_J01[0] ;
		device_memory_result_matrix[8] = device_memory_J02[0] ;
		device_memory_result_matrix[9] = device_memory_J03[0] ;
		device_memory_result_matrix[10] = device_memory_J04[0] ;
		device_memory_result_matrix[11] = device_memory_J05[0] ;
		
		device_memory_result_matrix[12] = device_memory_J11[0] ;
		device_memory_result_matrix[13] = device_memory_J12[0] ;
		device_memory_result_matrix[14] = device_memory_J13[0] ;
		device_memory_result_matrix[15] = device_memory_J14[0] ;
		device_memory_result_matrix[16] = device_memory_J15[0] ;
		
		device_memory_result_matrix[17] = device_memory_J22[0] ;
		device_memory_result_matrix[18] = device_memory_J23[0] ;
		device_memory_result_matrix[19] = device_memory_J24[0] ;
		device_memory_result_matrix[20] = device_memory_J25[0] ;
		
		device_memory_result_matrix[21] = device_memory_J33[0] ;
		device_memory_result_matrix[22] = device_memory_J34[0] ;
		device_memory_result_matrix[23] = device_memory_J35[0] ;
		
		device_memory_result_matrix[24] = device_memory_J44[0] ;
		device_memory_result_matrix[25] = device_memory_J45[0] ;
		
		device_memory_result_matrix[26] = device_memory_J55[0] ;
	}
}

/// OPENgl addweight function IMPL
__global__ void g_OverlayResultImage(unsigned char* record_image, unsigned char* gl_render_image, unsigned char* camera_rgb_image, float gl_merge_num, float camera_merge_num, int width, int height){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * width + ix;
    
    // We need 8UC4 format image, gl_render_texture is 8UC4, but camera image is 8UC3
    // 8UC4 -> r_1:[0], g_1:[1], b_1:[2], a:[3]
    
    record_image[idx * 4 + 0] = camera_rgb_image[idx * 3 + 2];
    record_image[idx * 4 + 1] = camera_rgb_image[idx * 3 + 1];
    record_image[idx * 4 + 2] = camera_rgb_image[idx * 3 + 0];
    record_image[idx * 4 + 3] = 1;
    
    unsigned char key = gl_render_image[idx];
    if (key){
		record_image[idx * 4 + 0] = gl_merge_num * (ix / 2) + camera_merge_num * camera_rgb_image[idx * 3 + 2]; // here camera image format is : BGR
		record_image[idx * 4 + 1] = gl_merge_num * (iy / 2) + camera_merge_num * camera_rgb_image[idx * 3 + 1];
		record_image[idx * 4 + 2] = gl_merge_num * ( (ix / 4) + (iy / 4) ) + camera_merge_num * camera_rgb_image[idx * 3 + 0];
	}
}

/// warpper for addweight kernal
__host__ void h_OverlayResultImage(unsigned char* record_image, unsigned char* gl_render_image, unsigned char* camera_rgb_image, float gl_merge_num, float camera_merge_num, int width, int height){
	dim3 grid(16, 32);
	dim3 block(32, 16);
	
	g_OverlayResultImage<<<grid, block>>>(record_image, gl_render_image, camera_rgb_image, gl_merge_num, camera_merge_num, width, height);
}

__host__ void h_JacobianHessianMerge(float* device_memory_result_matrix, float* device_memory_J0, float* device_memory_J1, float* device_memory_J2, float* device_memory_J3, float* device_memory_J4, float* device_memory_J5, float* device_memory_J00, float* device_memory_J01, float* device_memory_J02, float* device_memory_J03, float* device_memory_J04, float* device_memory_J05, float* device_memory_J11, float* device_memory_J12, float* device_memory_J13, float* device_memory_J14, float* device_memory_J15, float* device_memory_J22, float* device_memory_J23, float* device_memory_J24, float* device_memory_J25, float* device_memory_J33, float* device_memory_J34, float* device_memory_J35, float* device_memory_J44, float* device_memory_J45,	float* device_memory_J55){
	dim3 grid(1, 1);
	dim3 block(1, 1);
	g_JacobianHessianMerge<<<grid, block>>>(device_memory_result_matrix, device_memory_J0, device_memory_J1, device_memory_J2, device_memory_J3, device_memory_J4, device_memory_J5, device_memory_J00, device_memory_J01, device_memory_J02, device_memory_J03, device_memory_J04, device_memory_J05, device_memory_J11, device_memory_J12, device_memory_J13, device_memory_J14, device_memory_J15, device_memory_J22, device_memory_J23, device_memory_J24, device_memory_J25, device_memory_J33, device_memory_J34, device_memory_J35, device_memory_J44, device_memory_J45, device_memory_J55);
}


template <unsigned int blockSize>
__global__ void cuda_reduction(float *array_in, float *array_out, size_t array_len){
    extern volatile __shared__ float sdata[];
    
    size_t  tid        = threadIdx.x,
            gridSize   = blockSize * gridDim.x,
            i          = blockIdx.x * blockSize + tid;
    
    sdata[tid] = 0;
    
    while (i < array_len){ 
		sdata[tid] += array_in[i];
        i += gridSize;
    }
    
    __syncthreads();
	
	if (blockSize >= 512){
		if (tid < 256){
			sdata[tid] += sdata[tid + 256];
		}
		__syncthreads();
	}
	
    if (blockSize >= 256){
		if (tid < 128){
			sdata[tid] += sdata[tid + 128];
		}
		__syncthreads();
	}
    
    if (blockSize >= 128){
		if (tid <  64){
			sdata[tid] += sdata[tid + 64];
		}
		__syncthreads();
	}
    
    if (tid < 32){
		if (blockSize >= 64){
			sdata[tid] += sdata[tid + 32];
		}
        if (blockSize >= 32){
			sdata[tid] += sdata[tid + 16];
		}
        if (blockSize >= 16){
			sdata[tid] += sdata[tid + 8];
		}
        if (blockSize >= 8){
			sdata[tid] += sdata[tid + 4];
		}
        if (blockSize >= 4){
			sdata[tid] += sdata[tid + 2];
		}
        if (blockSize >= 2){
			sdata[tid] += sdata[tid + 1];
		}
    }
    
    if (tid == 0){
		array_out[blockIdx.x] = sdata[0];
	}
}

__host__ void launch_kernal_reduction6(float *array_out, float *array_in, size_t array_len){
	/*
	dim3 grid = 32;
	dim3 block = 16;
	
	cuda_reduction<16><<< grid, block, 32 * 4 >>>(array_in, array_out, array_len);
	cuda_reduction<16><<< 1, block, 32 * 4 >>>(array_out, array_out, 32);
	*/
	
	dim3 grid = 512;
	dim3 block = 128;
	
	cuda_reduction<128><<< grid, block, 128 * 4 >>>(array_in, array_out, array_len);
	cuda_reduction<128><<< 1, block, 128 * 4 >>>(array_out, array_out, 512);
}

// worked kernal for 2-arrays reduction
/*
template <unsigned int blockSize>
__global__ void g_JacobianElementTogether(float *array_out0, float *array_out1, float *array_in0, float *array_in1, size_t array_len){
    extern volatile __shared__ float sdata[];
    
    size_t  tid        = threadIdx.x,
            gridSize   = blockSize * gridDim.x,
            i          = blockIdx.x * blockSize + tid;
    
    sdata[tid] = 0;
    sdata[tid + blockSize] = 0;
    
    while (i < array_len){ 
		sdata[tid] += array_in0[i];
		sdata[tid + blockSize] += array_in1[i];
        i += gridSize;
    }
    
    __syncthreads();
	
	if (blockSize >= 512){
		if (tid < 256){
			sdata[tid] += sdata[tid + 256];
			sdata[tid + blockSize] += sdata[tid + blockSize + 256];
		}
		__syncthreads();
	}
	
    if (blockSize >= 256){
		if (tid < 128){
			sdata[tid] += sdata[tid + 128];
			sdata[tid + blockSize] += sdata[tid + blockSize + 128];
		}
		__syncthreads();
	}
    
    if (blockSize >= 128){
		if (tid <  64){
			sdata[tid] += sdata[tid + 64];
			sdata[tid + blockSize] += sdata[tid + blockSize + 64];
		}
		__syncthreads();
	}
    
    if (tid < 32){
		if (blockSize >= 64){
			sdata[tid] += sdata[tid + 32];
			sdata[tid + blockSize] += sdata[tid + blockSize + 32];
		}
        if (blockSize >= 32){
			sdata[tid] += sdata[tid + 16];
			sdata[tid + blockSize] += sdata[tid + blockSize + 16];
		}
        if (blockSize >= 16){
			sdata[tid] += sdata[tid + 8];
			sdata[tid + blockSize] += sdata[tid + blockSize + 8];
		}
        if (blockSize >= 8){
			sdata[tid] += sdata[tid + 4];
			sdata[tid + blockSize] += sdata[tid + blockSize + 4];
		}
        if (blockSize >= 4){
			sdata[tid] += sdata[tid + 2];
			sdata[tid + blockSize] += sdata[tid + blockSize + 2];
		}
        if (blockSize >= 2){
			sdata[tid] += sdata[tid + 1];
			sdata[tid + blockSize] += sdata[tid + blockSize + 1];
		}
    }
    
    if (tid == 0){
		array_out0[blockIdx.x] = sdata[0];
		array_out1[blockIdx.x] = sdata[blockSize];
	}
}*/


template <unsigned int blockSize>
__global__ void g_JacobianElementTogether(float *array_out0, float *array_out1, float *array_out2, float *array_out3, float *array_out4, float *array_out5, float *array_out6, float *array_out7, float *array_out8, float *array_out9, float *array_out10, float *array_out11, float *array_out12, float *array_out13, float *array_out14, float *array_out15, float *array_out16, float *array_out17, float *array_out18, float *array_out19, float *array_out20, float *array_out21, float *array_out22, float *array_out23, float *array_out24, float *array_out25, float *array_out26,
											float *array_in0, float *array_in1, float *array_in2, float *array_in3, float *array_in4, float *array_in5, float *array_in6, float *array_in7, float *array_in8, float *array_in9, float *array_in10, float *array_in11, float *array_in12, float *array_in13, float *array_in14, float *array_in15, float *array_in16, float *array_in17, float *array_in18, float *array_in19, float *array_in20, float *array_in21, float *array_in22, float *array_in23, float *array_in24, float *array_in25, float *array_in26, 
											size_t array_len){
    extern volatile __shared__ float sdata[];
	    
    size_t  tid        = threadIdx.x,
            gridSize   = blockSize * gridDim.x,
            i          = blockIdx.x * blockSize + tid;
    
    int array_num = 27;
    int i_tmp;
    for (i_tmp = 0; i_tmp != array_num; i_tmp++){
		sdata[tid + blockSize * i_tmp] = 0;
		//sdata[tid + blockSize] = 0;
	}

    
    while (i < array_len){ 
		sdata[tid] += array_in0[i];
		sdata[tid + blockSize] += array_in1[i];
		sdata[tid + blockSize * 2] += array_in2[i];
		sdata[tid + blockSize * 3] += array_in3[i];
		sdata[tid + blockSize * 4] += array_in4[i];
		sdata[tid + blockSize * 5] += array_in5[i];
		sdata[tid + blockSize * 6] += array_in6[i];
		sdata[tid + blockSize * 7] += array_in7[i];
		sdata[tid + blockSize * 8] += array_in8[i];
		sdata[tid + blockSize * 9] += array_in9[i];
		sdata[tid + blockSize * 10] += array_in10[i];
		sdata[tid + blockSize * 11] += array_in11[i];
		sdata[tid + blockSize * 12] += array_in12[i];
		sdata[tid + blockSize * 13] += array_in13[i];
		sdata[tid + blockSize * 14] += array_in14[i];
		sdata[tid + blockSize * 15] += array_in15[i];
		sdata[tid + blockSize * 16] += array_in16[i];
		sdata[tid + blockSize * 17] += array_in17[i];
		sdata[tid + blockSize * 18] += array_in18[i];
		sdata[tid + blockSize * 19] += array_in19[i];
		sdata[tid + blockSize * 20] += array_in20[i];
		sdata[tid + blockSize * 21] += array_in21[i];
		sdata[tid + blockSize * 22] += array_in22[i];
		sdata[tid + blockSize * 23] += array_in23[i];
		sdata[tid + blockSize * 24] += array_in24[i];
		sdata[tid + blockSize * 25] += array_in25[i];
		sdata[tid + blockSize * 26] += array_in26[i];
		i += gridSize;
    }
    
    __syncthreads();
	
	if (blockSize >= 512){
		if (tid < 256){
			//sdata[tid] += sdata[tid + 256];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 256];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 256];
			}
			
		}
		__syncthreads();
	}
	
    if (blockSize >= 256){
		if (tid < 128){
			//sdata[tid] += sdata[tid + 128];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 128];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 128];
			}
			
		}
		__syncthreads();
	}
    
    if (blockSize >= 128){
		if (tid <  64){
			//sdata[tid] += sdata[tid + 64];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 64];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 64];
			}
			
		}
		__syncthreads();
	}
    
    if (tid < 32){
		if (blockSize >= 64){
			//sdata[tid] += sdata[tid + 32];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 32];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 32];
			}
			
		}
        if (blockSize >= 32){
			//sdata[tid] += sdata[tid + 16];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 16];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 16];
			}
			
		}
        if (blockSize >= 16){
			//sdata[tid] += sdata[tid + 8];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 8];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 8];
			}
			
		}
        if (blockSize >= 8){
			//sdata[tid] += sdata[tid + 4];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 4];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 4];
			}
			
		}
        if (blockSize >= 4){
			//sdata[tid] += sdata[tid + 2];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 2];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 2];
			}
			
		}
        if (blockSize >= 2){
			//sdata[tid] += sdata[tid + 1];
			//sdata[tid + blockSize] += sdata[tid + blockSize + 1];
			for (i_tmp = 0; i_tmp != array_num; i_tmp++){
				sdata[tid + blockSize * i_tmp] += sdata[tid + blockSize * i_tmp + 1];
			}
			
		}
    }
    
    if (tid == 0){
		array_out0[blockIdx.x] = sdata[0];
		array_out1[blockIdx.x] = sdata[blockSize];
		array_out2[blockIdx.x] = sdata[blockSize * 2];
		array_out3[blockIdx.x] = sdata[blockSize * 3];
		array_out4[blockIdx.x] = sdata[blockSize * 4];
		array_out5[blockIdx.x] = sdata[blockSize * 5];
		array_out6[blockIdx.x] = sdata[blockSize * 6];
		array_out7[blockIdx.x] = sdata[blockSize * 7];
		array_out8[blockIdx.x] = sdata[blockSize * 8];
		array_out9[blockIdx.x] = sdata[blockSize * 9];
		array_out10[blockIdx.x] = sdata[blockSize * 10];
		array_out11[blockIdx.x] = sdata[blockSize * 11];
		array_out12[blockIdx.x] = sdata[blockSize * 12];
		array_out13[blockIdx.x] = sdata[blockSize * 13];
		array_out14[blockIdx.x] = sdata[blockSize * 14];
		array_out15[blockIdx.x] = sdata[blockSize * 15];
		array_out16[blockIdx.x] = sdata[blockSize * 16];
		array_out17[blockIdx.x] = sdata[blockSize * 17];
		array_out18[blockIdx.x] = sdata[blockSize * 18];
		array_out19[blockIdx.x] = sdata[blockSize * 19];
		array_out20[blockIdx.x] = sdata[blockSize * 20];
		array_out21[blockIdx.x] = sdata[blockSize * 21];
		array_out22[blockIdx.x] = sdata[blockSize * 22];
		array_out23[blockIdx.x] = sdata[blockSize * 23];
		array_out24[blockIdx.x] = sdata[blockSize * 24];
		array_out25[blockIdx.x] = sdata[blockSize * 25];
		array_out26[blockIdx.x] = sdata[blockSize * 26];
	}
}

__host__ void h_JacobianElementTogether(float *array_out0, float *array_out1, float *array_out2, float *array_out3, float *array_out4, float *array_out5, float *array_out6, float *array_out7, float *array_out8, float *array_out9, float *array_out10, float *array_out11, float *array_out12, float *array_out13, float *array_out14, float *array_out15, float *array_out16, float *array_out17, float *array_out18, float *array_out19, float *array_out20, float *array_out21, float *array_out22, float *array_out23, float *array_out24, float *array_out25, float *array_out26,
											float *array_in0, float *array_in1, float *array_in2, float *array_in3, float *array_in4, float *array_in5, float *array_in6, float *array_in7, float *array_in8, float *array_in9, float *array_in10, float *array_in11, float *array_in12, float *array_in13, float *array_in14, float *array_in15, float *array_in16, float *array_in17, float *array_in18, float *array_in19, float *array_in20, float *array_in21, float *array_in22, float *array_in23, float *array_in24, float *array_in25, float *array_in26, 
											size_t array_len, int level){
	
	dim3 grid;
	dim3 block;
		
	if (level == 0){
		grid.x = 512;
		block.x = 128;
		
		g_JacobianElementTogether<128><<< grid, block, 128 * 4 * 27>>>(array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26,
																	array_in0, array_in1, array_in2, array_in3, array_in4, array_in5, array_in6, array_in7, array_in8, array_in9, array_in10, array_in11, array_in12, array_in13, array_in14, array_in15, array_in16, array_in17, array_in18, array_in19, array_in20, array_in21, array_in22, array_in23, array_in24, array_in25, array_in26, array_len);
		g_JacobianElementTogether<128><<< 1, block, 128 * 4 * 27>>>(array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26,
																	array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26, 512);
																
	}else if(level == 1){
		grid.x = 256;
		block.x = 128;
		
		g_JacobianElementTogether<128><<< grid, block, 128 * 4 * 27>>>(array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26,
																	array_in0, array_in1, array_in2, array_in3, array_in4, array_in5, array_in6, array_in7, array_in8, array_in9, array_in10, array_in11, array_in12, array_in13, array_in14, array_in15, array_in16, array_in17, array_in18, array_in19, array_in20, array_in21, array_in22, array_in23, array_in24, array_in25, array_in26, array_len);
		g_JacobianElementTogether<128><<< 1, block, 128 * 4 * 27>>>(array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26,
																	array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26, 256);
	}else{
		grid.x = 128;
		block.x = 128;
		
		g_JacobianElementTogether<128><<< grid, block, 128 * 4 * 27>>>(array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26,
																	array_in0, array_in1, array_in2, array_in3, array_in4, array_in5, array_in6, array_in7, array_in8, array_in9, array_in10, array_in11, array_in12, array_in13, array_in14, array_in15, array_in16, array_in17, array_in18, array_in19, array_in20, array_in21, array_in22, array_in23, array_in24, array_in25, array_in26, array_len);
		g_JacobianElementTogether<128><<< 1, block, 128 * 4 * 27>>>(array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26,
																	array_out0, array_out1, array_out2, array_out3, array_out4, array_out5, array_out6, array_out7, array_out8, array_out9, array_out10, array_out11, array_out12, array_out13, array_out14, array_out15, array_out16, array_out17, array_out18, array_out19, array_out20, array_out21, array_out22, array_out23, array_out24, array_out25, array_out26, 128);
	}
}

/*------------------------------------------------------------------
内容　　成功指標
引数　　１：入力画像
		２：出力画像
		３：マスク画像
		４：前景のヒストグラム
		５：背景のヒストグラム
-------------------------------------------------------------------*/
__global__ void success_posterior(unsigned char* camera_rgb_image, unsigned char* EvalImage, unsigned char* MaskImage, float* PosterFore, float* PosterBack){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int idx = iy * 512 + ix;
	(void)PosterBack;
    
	if(0<MaskImage[idx]){
	    int histogram_idx_1 = 0;
	    int r_1 = 0, g_1 = 0, b_1 = 0;
	    float r_index_1=0;
	    float g_index_1=0;
	    float b_index_1=0;
	
	    // update histogram model (pf and pb)
	    r_1 = camera_rgb_image[idx * 3];
	    g_1 = camera_rgb_image[idx * 3 + 1];
	    b_1 = camera_rgb_image[idx * 3 + 2];

	    r_index_1 = __fdividef(r_1, 8.0f);
	    g_index_1 = __fdividef(g_1, 8.0f);
	    b_index_1 = __fdividef(b_1, 8.0f);
	
	    histogram_idx_1 = (r_index_1 + (g_index_1 * 32)) * 32 + b_index_1; //color index number
	
	    float PosterForeVal=0.0f;
	
	    //前景、背景の事後確率を算出
	    PosterForeVal=PosterFore[histogram_idx_1];
	
	    //背景＜前景ならば、前景にカウントする。
		if(0.10f<=PosterForeVal) EvalImage[idx]=1;
	    else EvalImage[idx]=0;
		/*
	    if(PosterBackVal <= PosterForeVal) EvalImage[idx]=1;
	    else EvalImage[idx]=0;
		*/
	    //eps=PosterBackVal-PosterForeVal;
	    //if(0<eps && 0.02>eps) EvalImage[idx]=0;
	}
}
__host__ void success_posterior_evaluation(unsigned char* camera_rgb_image, unsigned char* EvalImage, unsigned char* MaskImage, float* PosterFore, float* PosterBack){
    dim3 grid(32,32);
	dim3 block(16,16);
	
	success_posterior<<<grid, block>>>(camera_rgb_image, EvalImage, MaskImage, PosterFore, PosterBack);
}

__global__ void hsv_diff_square_func(float* hsv_diff_square, unsigned int* hsv_value, unsigned char* mask_image, int hsv_avg, int region_count, int width, int height){
	unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = iy * 512 + ix;

	if(mask_image[idx]>0){
		float hsv_diff=0.0f;
		hsv_diff = (hsv_value[idx]-hsv_avg)*(hsv_value[idx]-hsv_avg);
		hsv_diff_square[idx]= hsv_diff / region_count;
	}
	else hsv_diff_square[idx]=0;

}

__host__ void launch_hsv_diff_square(float* hsv_diff_square, unsigned int* hsv_value, unsigned char* mask_image, int hsv_avg, int region_count, int width, int height){
	dim3 grid(32,32);
	dim3 block(16,16);
	hsv_diff_square_func<<<grid, block>>>(hsv_diff_square, hsv_value, mask_image, hsv_avg, region_count, width, height);
}
