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

#ifndef HISTOGRAM__H_
#define HISTOGRAM__H_

//#include <opencv2/opencv.hpp>
#include <cstring>
#include <math.h>

// a simple class calculates image histogram distribution of pwp3d formulation.
class histogram{
	public:
		histogram(int channel_num, int bin_number_per_channel, float merge_alpha_f = 0.001f, float merge_alphe_b = 0.002f);
		~histogram();
		
		// interface for calculate
		void Build_histogram(unsigned char* rgb_image, unsigned char* image_mask, const int& image_height, const int& image_width);
		void Update_histogram();
		
		void Get_value(float* foreground, float* background, int r, int g, int b);
		
	//private:
		histogram(){};
		void add_point(float foreground, float background, int r, int g, int b);
		void clear_buffer();
		// 
		int bins_all;
		int channel_number;
		int bin_number_per_channel;
		float* pixel_numbers_per_bin;
		
		// pwp3d
		float mergeAlphaForeground;
		float mergeAlphaBackground;

		float* normalised_f;
		float* normalised_b;
		
		float* notnormalised_f;
		float* notnormalised_b;
		
		float totalForegroundPixels, totalBackgroundPixels;
		
		bool alreadyInitialised;
};

histogram::histogram(int channel_num, int bin_num_p_c, float merge_alpha_f, float merge_alphe_b):pixel_numbers_per_bin(nullptr),normalised_f(nullptr),normalised_b(nullptr),notnormalised_f(nullptr),notnormalised_b(nullptr){
	channel_number = channel_num;
	bin_number_per_channel = bin_num_p_c;
	
	// Init structure
	bins_all = pow(bin_number_per_channel, channel_number);
	pixel_numbers_per_bin = new float[bins_all];
	normalised_f = new float[bins_all];
	normalised_b = new float[bins_all];
	notnormalised_f = new float[bins_all];
	notnormalised_b = new float[bins_all];
	
	std::memset(pixel_numbers_per_bin, 0, bins_all * 4);
	std::memset(normalised_f, 0, bins_all * 4);
	std::memset(normalised_b, 0, bins_all * 4);
	std::memset(notnormalised_f, 0, bins_all * 4);
	std::memset(notnormalised_b, 0, bins_all * 4);
	
	mergeAlphaForeground = merge_alpha_f;
	mergeAlphaBackground = merge_alphe_b;
	
	totalForegroundPixels = 0.0f;
	totalBackgroundPixels = 0.0f;
	
	alreadyInitialised = false;
}

histogram::~histogram(){
	//delete[] pixel_numbers_per_bin;
	//delete[] normalised_f;
	//delete[] normalised_b;
	//delete[] notnormalised_f;
	//delete[] notnormalised_b;
}

// IMPL of interface
void histogram::Build_histogram(unsigned char* rgb_image, unsigned char* image_mask, const int& image_height, const int& image_width){
	int j, i, ii, idx_rgb, idx_mask;
	unsigned char r, g, b;
	//#pragma omp parallel for
	//#pragma omp parallel for
	for (j = 0; j < image_height; j++){
		for (i = 0, ii = 0; i < (image_width * 3);ii++){
			idx_rgb = i + j * image_width * 3;
			idx_mask = ii + j * image_width;
			
			r = rgb_image[idx_rgb];
			g = rgb_image[idx_rgb+1];
			b = rgb_image[idx_rgb+2];
			
			if (image_mask[idx_mask] != 0){
				add_point(1.0, 0.0, r, g, b);
			}else{
				add_point(0.0, 1.0, r, g, b);
			}
			
			i = i + 3;
		}
	}
}

void histogram::add_point(float foreground, float background, int r, int g, int b){
	int tmp = 256/bin_number_per_channel;
	
	int r_ = (r/tmp);
	int g_ = (g/tmp);
	int b_ = (b/tmp);
	
	int idx = (r_ + (g_ * bin_number_per_channel)) * bin_number_per_channel + b_;
	//pixel_numbers_per_bin[idx] = pixel_numbers_per_bin[idx] + 1.0f;
	notnormalised_f[idx] += foreground;
	notnormalised_b[idx] += background;
	
	totalForegroundPixels += foreground;
	totalBackgroundPixels += background;
}

void histogram::Get_value(float* foreground, float* background, int r, int g, int b){
	int tmp = 256/bin_number_per_channel;
	
	int r_ = (r/tmp);
	int g_ = (g/tmp);
	int b_ = (b/tmp);
	
	int idx = (r_ + (g_ * bin_number_per_channel)) * bin_number_per_channel + b_;
	
	*foreground = normalised_f[idx];
	*background = normalised_b[idx];
	
}

void histogram::Update_histogram(){
	/**/
	int i, j, k, histIndex, histNo;
	float sumHistogramForeground, sumHistogramBackground;

	//sumHistogramForeground = totalForegroundPixels;
	//sumHistogramBackground = totalBackgroundPixels;

	sumHistogramForeground = (totalForegroundPixels != 0) ? 1.0f / totalForegroundPixels : 0;
	sumHistogramBackground = (totalBackgroundPixels != 0) ? 1.0f / totalBackgroundPixels : 0;

	//#pragma omp parallel for
	for (i = 0; i < bin_number_per_channel; i++){
		for (j = 0; j < bin_number_per_channel; j++){
			for (k = 0; k < bin_number_per_channel; k++){
				histIndex = (i + j * bin_number_per_channel) * bin_number_per_channel + k;
				
				if (alreadyInitialised){
					normalised_f[histIndex] = normalised_f[histIndex] * (1.0f - mergeAlphaForeground) + notnormalised_f[histIndex] * sumHistogramForeground * mergeAlphaForeground;
					normalised_b[histIndex] = normalised_b[histIndex] * (1.0f - mergeAlphaBackground) + notnormalised_b[histIndex] * sumHistogramBackground * mergeAlphaBackground;
				}else{
					normalised_f[histIndex] = notnormalised_f[histIndex] * sumHistogramForeground;
					normalised_b[histIndex] = notnormalised_b[histIndex] * sumHistogramBackground;
				}
			}
		}
	}
	if (!alreadyInitialised) alreadyInitialised = true;
}

void histogram::clear_buffer(){
	totalForegroundPixels = 0.0f;
	totalBackgroundPixels = 0.0f;
	
	std::memset(notnormalised_f, 0, bins_all * 4);
	std::memset(notnormalised_b, 0, bins_all * 4);
}

#endif
