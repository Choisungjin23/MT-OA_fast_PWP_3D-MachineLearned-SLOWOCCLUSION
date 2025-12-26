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
 
 
#ifndef UDP_HANDLE_____MY
#define UDP_HANDLE_____MY
#include <iostream>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#include <memory.h>
/*
union socket_data{
			char *c;
			double *d;
			float *f;
		};*/
//static const int BUFFER_SIZE = 65500;
static const int BUFFER_SIZE = 48;
enum class UDP_MODE{
	WITH_BLOCK,
	WITHOUT_BLOCK
};
class Udp_Engine{
	public:
		~Udp_Engine(){
			//delete data[];
		}
		
		// user interface
		static Udp_Engine& Get_handle(){
			static Udp_Engine handle_;
			return handle_;
		}
		
		// receive a socket from spec port...
		void Receive_from(float* data, const int& data_size_in_float, const int& port){
			// set udp receive port
			addr.sin_port = htons(port);
			
			// register info to the socket
			bind(sock, (struct sockaddr *)&addr, sizeof(addr));
			
			// receive socket
			recv(sock, data, data_size_in_float * 4, 0);
		}
		
		void Receive_from(double* data, int data_size_in_double, int port){
			// set udp receive port
			addr.sin_port = htons(port);
			
			// register info to the socket
			bind(sock, (struct sockaddr *)&addr, sizeof(addr));
			
			// receive socket
			recv(sock, data, data_size_in_double * 8, 0);
		}
		
		// send a socket to ...
		void Send_to(float* data_, int data_size_in_float, char* ip_address_, int port){
			// set socket
		    addr.sin_addr.s_addr = inet_addr(ip_address_);
			addr.sin_port = htons(port);
			
			// register info to the socket
			bind(sock, (struct sockaddr *)&addr, sizeof(addr));
			
			// send socket
			sendto(sock, data_, data_size_in_float * 4, 0, (struct sockaddr *)&addr, sizeof(addr));
			
			// for debug
			//std::cout<<"size of (data_) = "<<data_size_in_float<<std::endl;
		}
		
		void Send_to(unsigned char* data_, int data_size_in_char, char* ip_address_, int port){
			// set socket
		    addr.sin_addr.s_addr = inet_addr(ip_address_);
			addr.sin_port = htons(port);
			
			// register info to the socket
			bind(sock, (struct sockaddr *)&addr, sizeof(addr));
			
			// send socket
			sendto(sock, data_, data_size_in_char, 0, (struct sockaddr *)&addr, sizeof(addr));
			
			// for debug
			//std::cout<<"size of (data_) = "<<data_size_in_float<<std::endl;
		}
		
		void Send_to(double* data_, int data_size_in_double, char* ip_address_, int port){
			// set socket
		    addr.sin_addr.s_addr = inet_addr(ip_address_);
			addr.sin_port = htons(port);
			
			// register info to the socket
			bind(sock, (struct sockaddr *)&addr, sizeof(addr));
			
			// send socket
			sendto(sock, data_, data_size_in_double * 8, 0, (struct sockaddr *)&addr, sizeof(addr));
			
			// for debug
			//std::cout<<"size of (data_) = "<<data_size_in_float<<std::endl;
		}
	
	private:
		// not allowed to use by instantce.
		Udp_Engine(){
			sock = socket(AF_INET, SOCK_DGRAM, 0);
			addr.sin_family = AF_INET;
			addr.sin_addr.s_addr = INADDR_ANY;
			
			// apply time-out to receive so non-blocking
			timeout_with_block.tv_sec = 0;
			timeout_with_block.tv_usec = 0;
			
			timeout_without_block.tv_sec = 0;
			timeout_without_block.tv_usec = 10;
			
			//setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (char *)&timeout_with_block, sizeof(timeout_with_block));
			setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (char *)&timeout_without_block, sizeof(timeout_without_block));
                
			// set buffer data to 0
			memset(data, 0, sizeof(data));
		}
		
		// our socket buffer data
		//int data_size_float;
		char data[BUFFER_SIZE];
		
		int sock;
		struct sockaddr_in addr;
		struct timeval timeout_with_block;
		struct timeval timeout_without_block;
};

#endif

/*a simple example*/
/*
int main(){
	float data_test[4] = {1.1, 2.2, 4.3, 5.5};
	float data_test1[4] = {0.0, 0.0, 0.0, 0.0};
	//udp_handle.Send_to(data_test, 4, "10.1.196.183", 12345);
	Udp_Engine::Get_handle().Send_to(data_test, 2, "127.0.0.1", 12345);
	Udp_Engine::Get_handle().Receive_from(data_test1, 3, 12345);
	
	std::cout<<"receive data [1] : "<<data_test1[0]<<std::endl;
	std::cout<<"receive data [2] : "<<data_test1[1]<<std::endl;
	std::cout<<"receive data [3] : "<<data_test1[2]<<std::endl;
	std::cout<<"receive data [4] : "<<data_test1[3]<<std::endl;
	
	return 0;
}*/

