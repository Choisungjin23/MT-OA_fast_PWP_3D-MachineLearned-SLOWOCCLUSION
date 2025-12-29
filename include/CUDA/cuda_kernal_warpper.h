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
 
#ifndef CUDA_KERNAL_WARPPER_
#define CUDA_KERNAL_WARPPER_

#define CUBLASAPI
#include <cublas_api.h>

// c warpper for launch cuda kernal

/* ------------------------ */
/* Cuda Deive Init&Finish Module */
extern void init_cuda_device(int device_num);

extern void init_device_memory(unsigned char*& memory_device, size_t memory_size);

extern void init_device_memory(char*& memory_device, size_t memory_size);

extern void init_device_memory(float*& memory_device, size_t memory_size);

extern void init_device_memory(int*& memory_device, size_t memory_size);

extern void init_device_memory(unsigned int*& memory_device, size_t memory_size);

extern void set_device_memory(unsigned char*& memory_device, int value, size_t memory_size);

extern void set_device_memory(float*& memory_device, int value, size_t memory_size);

extern void set_device_memory(int*& memory_device, int value, size_t memory_size);

extern void set_device_memory(unsigned int*& memory_device, int value, size_t memory_size);

extern void copy_device_to_device_memory(unsigned char*& memory_device_to, unsigned char*& memory_device_from, size_t memory_size_);

extern void copy_device_to_device_memory(unsigned char*& memory_device_to, float*& memory_device_from, size_t memory_size_);

extern void copy_to_device_memory(unsigned char* memory_device, const unsigned char* memory_host, size_t memory_size);

extern void copy_to_device_memory(float* memory_device, const float* memory_host, size_t memory_size);

extern void copy_to_device_memory(int* memory_device, const int* memory_host, size_t memory_size);

extern void copy_to_device_memory(unsigned int* memory_device, const unsigned int* memory_host, size_t memory_size);

extern void copy_to_host_memory(unsigned char* memory_host, const unsigned char* memory_device, size_t memory_size);

extern void copy_to_host_memory(char* memory_host, const char* memory_device, size_t memory_size);

extern void copy_to_host_memory(float* memory_host, const float* memory_device, size_t memory_size);

extern void copy_to_host_memory(int* memory_host, const int* memory_device, size_t memory_size);

extern void copy_to_host_memory(unsigned int* memory_host, const unsigned int* memory_device, size_t memory_size);

extern void free_device_memory(unsigned char*& device_memory);

extern void free_device_memory(char*& device_memory);

extern void free_device_memory(float*& device_memory);

extern void free_device_memory(int*& device_memory);

extern void free_device_memory(unsigned int*& device_memory);

extern void reset_cuda_device();

/* ------------------------ */
/* Cuda Syntronise Module */
extern void cuda_device_synchronize();

/* ------------------------ */
/* Common Image-processing Module */

extern void launch_kernal_copy_into_visionwork_rgb_plane(unsigned char* img_rgb_24, unsigned char* img_8u_r, unsigned char* img_8u_g, unsigned char* img_8u_b);

extern void h_RGBToGray(unsigned char* img_grayscale, unsigned char* img_rgb_24, int roi_width, int roi_height, int level);

extern void h_DownSampling(unsigned char* img_dst, unsigned char* img_src, int res_width, int res_height, int width, int height, int level);

// morph gradient + edge band + abs
extern void h_MorphGradient7x7(unsigned char* band, unsigned char* mask, int width, int height);

extern void h_EdgeBand(unsigned char* edge_band, unsigned char* edge, unsigned char* band, int width, int height);

extern void h_AbsFloat(float* image, int width, int height);
/* ------------------------ */
/* Camera Color Conversion Module */

extern void h_RawToRGB(unsigned char* rgb24_img, unsigned char* raw8_img, int raw8_img_width, int raw8_img_height, int roi_x, int roi_y, int roi_img_width, int roi_img_height, float gamma);

/* ------------------------ */
/* Interface For Camera Calibration Module */

extern void h_OverlayResultImage(unsigned char* record_image, unsigned char* gl_render_image, unsigned char* camera_rgb_image, float gl_merge_num, float camera_merge_num, int width, int height);

extern void h_JacobianHessianMerge(float* device_memory_result_matrix, float* device_memory_J0, float* device_memory_J1, float* device_memory_J2, float* device_memory_J3, float* device_memory_J4, float* device_memory_J5, float* device_memory_J00, float* device_memory_J01, float* device_memory_J02, float* device_memory_J03, float* device_memory_J04, float* device_memory_J05, float* device_memory_J11, float* device_memory_J12, float* device_memory_J13, float* device_memory_J14, float* device_memory_J15, float* device_memory_J22, float* device_memory_J23, float* device_memory_J24, float* device_memory_J25, float* device_memory_J33, float* device_memory_J34, float* device_memory_J35, float* device_memory_J44, float* device_memory_J45, float* device_memory_J55);
//extern void launch_kernal_merge_result_matrix(float* device_memory_result_matrix_1, float* device_memory_result_matrix_2, float* device_memory_J0_1, float* device_memory_J1_1, float* device_memory_J2_1, float* device_memory_J3_1, float* device_memory_J4_1, float* device_memory_J5_1, float* device_memory_J00_1, float* device_memory_J01_1, float* device_memory_J02_1, float* device_memory_J03_1, float* device_memory_J04_1, float* device_memory_J05_1, float* device_memory_J11_1, float* device_memory_J12_1, float* device_memory_J13_1, float* device_memory_J14_1, float* device_memory_J15_1, float* device_memory_J22_1, float* device_memory_J23_1, float* device_memory_J24_1, float* device_memory_J25_1, float* device_memory_J33_1, float* device_memory_J34_1, float* device_memory_J35_1, float* device_memory_J44_1, float* device_memory_J45_1,	float* device_memory_J55_1, 
//float* device_memory_J0_2, float* device_memory_J1_2, float* device_memory_J2_2, float* device_memory_J3_2, float* device_memory_J4_2, float* device_memory_J5_2, float* device_memory_J00_2, float* device_memory_J01_2, float* device_memory_J02_2, float* device_memory_J03_2, float* device_memory_J04_2, float* device_memory_J05_2, float* device_memory_J11_2, float* device_memory_J12_2, float* device_memory_J13_2, float* device_memory_J14_2, float* device_memory_J15_2, float* device_memory_J22_2, float* device_memory_J23_2, float* device_memory_J24_2, float* device_memory_J25_2, float* device_memory_J33_2, float* device_memory_J34_2, float* device_memory_J35_2, float* device_memory_J44_2, float* device_memory_J45_2,	float* device_memory_J55_2);

/* ------------------------ */
/* Interface For Utils Module */

// pararrel reduction for single matrix - draft version
extern void launch_kernal_matrix_reduction(float* device_memory_out, float* device_memory_in, unsigned int length, cudaStream_t stream = 0);

// pararrel reduction for single matrix - final version
extern void launch_kernal_reduction6(float *array_out, float *array_in, size_t array_len);

// pararrel reduction for multi matrix
extern void h_JacobianElementTogether(float *array_out0, float *array_out1, float *array_out2, float *array_out3, float *array_out4, float *array_out5, float *array_out6, float *array_out7, float *array_out8, float *array_out9, float *array_out10, float *array_out11, float *array_out12, float *array_out13, float *array_out14, float *array_out15, float *array_out16, float *array_out17, float *array_out18, float *array_out19, float *array_out20, float *array_out21, float *array_out22, float *array_out23, float *array_out24, float *array_out25, float *array_out26,
											float *array_in0, float *array_in1, float *array_in2, float *array_in3, float *array_in4, float *array_in5, float *array_in6, float *array_in7, float *array_in8, float *array_in9, float *array_in10, float *array_in11, float *array_in12, float *array_in13, float *array_in14, float *array_in15, float *array_in16, float *array_in17, float *array_in18, float *array_in19, float *array_in20, float *array_in21, float *array_in22, float *array_in23, float *array_in24, float *array_in25, float *array_in26, 
											size_t array_len, int level);
									
/* ------------------------ */
/* Interface For Core Kernal Module */

extern void h_MaskImageGet(unsigned char* image_dst, float* image_src, int image_wdith, int image_height, int thresthold, int level);

extern void h_ContourImageGet(char* out_contour_image, unsigned char* in_image, int image_width, int image_height, int level);

// image histogram
extern void h_HistogramCalculate(float merge_alpha_f, float merge_alpha_b, unsigned char* camera_rgb_image, unsigned char* binary_mask_image, float* not_normalized_f, float* not_normalized_b, float* normalized_f, float* normalized_b, int* total_pixel_f_and_b, int image_height, int image_width, int flag_already_initilized, int level, cudaStream_t stream = 0);

// jacobian & hessian
extern void h_JacobianCalculation(float* J_0, float* J_1, float* J_2, float* J_3, float* J_4, float* J_5,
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
										float Z_f, float Z_n, int width, int height, int level);

// distance-field
extern void launch_kernal_gpu_distance_field(char* sdf_image, unsigned char* mask_image, int image_height, int image_width, int fore_num, int back_num, int level_num, bool row = 1, int level = 0);

extern void h_LevelsetImageGet(char* sdf_image, unsigned char* mask_image, char foreground_val, char background_val, int image_height, int image_width, int level);

extern void launch_kernal_processDT(float* image_dt, int* pos_x_dt, int* pos_y_dt, unsigned char* gray_image, unsigned char* sign_mask, int* roi, float* dt_image_step1, int* dt_image_pos_y_step1, float* dt_z_image, int* dt_v_image, cudaStream_t stream = 0);

//success evaluation
extern void success_posterior_evaluation(unsigned char* rgbColorImage, unsigned char* EvalImage, unsigned char* MaskImage, float* PosterFore, float* PosterBack);

// test func
extern void launch_kernal_test_contour(unsigned char* binary_img, unsigned char* contour_img, unsigned char* visualize_img, int width = 512);

extern void launch_kernal_image_binary_single_channel(unsigned char* image_dst, unsigned char* image_src, int image_wdith, int image_height, int thresthold);

extern void launch_hsv_diff_square(float* hsv_diff_square, unsigned int* hsv_value, unsigned char* mask_image, int hsv_avg, int region_count, int width, int height);

// color consistency check
extern void h_ColorConsistencyRef(unsigned char* vis_out, unsigned char* rgb_image, unsigned char* mask_image, float* hist_ref, int bin_per_ch, float thresh_pf, int width, int height, int hist_size);

#endif
