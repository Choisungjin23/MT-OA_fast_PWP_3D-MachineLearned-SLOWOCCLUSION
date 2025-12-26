#ifndef CONPANION_TRIANGLE_HH
#define CONPANION_TRIANGLE_HH

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <iostream>
#include <vector>
class triangle{
	public:
		triangle();
		~triangle();
		void Init();
		void Draw();
	private:
		std::vector<float> vertices;
		// VAO, VBO, EBO
		GLuint triangle_VAO = 0;
		GLuint triangle_VBO;
		GLuint triangle_EBO;
		//unsigned int triangleIndexSize;
		
	private:
		GLuint triangle_ProgramID;
		GLuint CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader );
};

#endif
