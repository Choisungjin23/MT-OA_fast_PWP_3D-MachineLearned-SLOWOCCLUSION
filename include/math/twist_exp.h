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

#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>

cv::Matx44f twist_exp(const cv::Matx61f& xi){
    cv::Matx44f T = cv::Matx44f::eye();
    
    // rotational part of the twist coordinates (orientation)
    cv::Vec3f r = cv::Vec3f(xi(0, 0), xi(1, 0), xi(2, 0));
    
    // translational part of the twist coordinates (velocity)
    cv::Vec3f v = cv::Vec3f(xi(3, 0), xi(4, 0), xi(5, 0));
    
    // angle of the twist/rotation
    float theta = cv::norm(r);
    
    // return the identity group element for theta == 0, as there is no motion
    if(abs(theta) < 1e-9){
        return T;
    }else{
        // compute the rotation matrix as the matrix exponential of r
        cv::Matx33f R;
        cv::Rodrigues(r, R);
        
        // copy R to final pose
        T(0, 0) = R(0, 0); T(0, 1) = R(0, 1); T(0, 2) = R(0, 2);
        T(1, 0) = R(1, 0); T(1, 1) = R(1, 1); T(1, 2) = R(1, 2);
        T(2, 0) = R(2, 0); T(2, 1) = R(2, 1); T(2, 2) = R(2, 2);
        
        // compute the translation vector t
        cv::Matx33f I = cv::Matx33f::eye();
        cv::Vec3f w = r/theta;
        cv::Matx33f w_x = cv::Matx33f(0,  -w[2],  w[1],
                                      w[2],  0,  -w[0],
                                     -w[1],  w[0],  0);
        v /= theta;
        
        cv::Vec3f t = (I - R)*w_x*v + w*w.t()*v*theta;
        
        // copy t to final pose
        T(0, 3) = t[0];
        T(1, 3) = t[1];
        T(2, 3) = t[2];
    }
    
    return T;
}
