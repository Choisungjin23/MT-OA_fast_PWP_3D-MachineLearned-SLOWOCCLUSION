#ifndef CAMERA_H__
#define CAMERA_H__

#include <cmath>
#include <iostream>

#define GLM_ENABLE_EXPERIMENTAL
#define _USE_MATH_DEFINES
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/euler_angles.hpp>

class CTargetCamera{
	
public:
	CTargetCamera(void);
	~CTargetCamera(void);

	void Update();
	
	void Rotate(const float y, const float p, const float r){
		
		yaw=glm::radians(y);
		pitch=glm::radians(p);
		roll=glm::radians(r);
		Update();
	}
	 
	void SetTarget(const glm::vec3 tgt);
	const glm::vec3 GetTarget() const;
	
	inline void SetPosition(const glm::vec3& p){ position = p; }
	inline const glm::vec3 GetPosition() const{  return position; }
	
	inline const glm::mat4 GetViewMatrix() const{ return V; }

	void Pan(const float dx, const float dy);
	void Zoom(const float amount );
	void Move(const float dx, const float dz);
	
	//void SetupProjection(const float fovy, const float aspectRatio, const float near=0.1f, const float far=100.0f);
	//const glm::mat4 GetProjectionMatrix() const;
	

protected:
	glm::mat4 V; //view matrix
	
	static glm::vec3 WORLD_UP;
	
	float yaw, pitch, roll;
	glm::vec3 look;
	glm::vec3 up;
	glm::vec3 right; 
	
	glm::vec3 position;
	glm::vec3 target;   
	float distance;
	
	float minRy, maxRy;
	float minDistance, maxDistance;

};
glm::vec3 CTargetCamera::WORLD_UP = glm::vec3(0,-1,0); // this is to match real world camera coordinates.

CTargetCamera::CTargetCamera(){  
	right = glm::vec3(1,0,0);
	up = glm::vec3(0,-1,0);
	look = glm::vec3(0,0,1);
	minRy = -80;
	maxRy = 80;
	minDistance = 0.1;
	maxDistance = 500;
}


CTargetCamera::~CTargetCamera()
{
}
 
void CTargetCamera::Update(){
	 
	glm::mat4 R = glm::yawPitchRoll(yaw,pitch,0.0f);
	glm::vec3 T = glm::vec3(0,0,distance);
	T = glm::vec3(R*glm::vec4(T,0.0f));
	
	position = target + T;
	
	look = glm::normalize(target-position);
	up = glm::vec3(R*glm::vec4(WORLD_UP,0.0f));
	right = glm::cross(look, up);
	
	V = glm::lookAt(position, target, up); 
}

void CTargetCamera::SetTarget(const glm::vec3 tgt) {
	target = tgt; 
	distance = glm::distance(position, target);
	distance = std::max(minDistance, std::min(distance, maxDistance));
}

const glm::vec3 CTargetCamera::GetTarget() const {
	return target;
} 
 
void CTargetCamera::Pan(const float dx, const float dy) {
	glm::vec3 X = right*dx;
	glm::vec3 Y = up*dy;
	position += X + Y;
	  target += X + Y;
	Update();
}

 
void CTargetCamera::Zoom(const float amount) { 
	position += look * amount;
	distance = glm::distance(position, target); 
	distance = std::max(minDistance, std::min(distance, maxDistance));
	Update();
}
 
void CTargetCamera::Move(const float dx, const float dy) {
	glm::vec3 X = right*dx;
	glm::vec3 Y = look*dy;
	position += X + Y;
	  target += X + Y;
	Update();
}


#endif
