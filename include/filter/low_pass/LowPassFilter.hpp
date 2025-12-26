
#ifndef _LowPassFilter_hpp_
#define _LowPassFilter_hpp_

#include <iostream>
#include <cmath>

class LowPassFilter{
public:
	//constructors
	LowPassFilter();
	LowPassFilter(float iCutOffFrequency);
	LowPassFilter(float iCutOffFrequency, float iDeltaTime);
	//functions
	float update(float input);
	float update(float input, float deltaTime);
	//get and set funtions
	float getOutput();
	float getCutOffFrequency();
	void setCutOffFrequency(float input);
	void setDeltaTime(float input);
private:
	float output;
	float cutOffFrequency;
	float ePow;
};

// IMPL of Lowpass filter
LowPassFilter::LowPassFilter():
	output(0), 
	cutOffFrequency(0){}

LowPassFilter::LowPassFilter(float iCutOffFrequency):
	output(0), 
	cutOffFrequency(iCutOffFrequency),
	ePow(0){}

LowPassFilter::LowPassFilter(float iCutOffFrequency, float iDeltaTime):
	output(0), 
	cutOffFrequency(iCutOffFrequency),
	ePow(1-exp(-iDeltaTime * iCutOffFrequency)){}

float LowPassFilter::update(float input){
	return output += (input - output) * ePow;
}

float LowPassFilter::update(float input, float deltaTime){
	setDeltaTime(deltaTime); //Changes ePow accordingly.
	return output += (input - output) * ePow;
}

float LowPassFilter::getOutput(){
	return output;
}

float LowPassFilter::getCutOffFrequency(){
	return cutOffFrequency;
}

void LowPassFilter::setCutOffFrequency(float input){
	if (input >= 0){
		cutOffFrequency = input;
	}
	else{
		cutOffFrequency = 0;
		std::cout << "Warning: A LowPassFilter instance has been configured with 0 Hz as cut-off frequency.";
	}
}

void LowPassFilter::setDeltaTime(float deltaTime){
	if (deltaTime >= 0){
		ePow = 1-exp(-deltaTime * cutOffFrequency);
	}
	else{
		ePow = 0;
		std::cout << "Warning: A LowPassFilter instance has been configured with 0 s as delta time.";
	}
}

#endif //_LowPassFilter_hpp_
