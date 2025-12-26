#ifndef MESH_H__
#define MESH_H__

//#include <glad/glad.h>
//#include <GLFW/glfw3.h>

//#include <iostream>
#include <vector>
class mesh_quad{
	
	public:
		mesh_quad(){};
		~mesh_quad(){};
		void Init(const std::vector<float>& vertices_, const std::vector<unsigned int>& index_);
		void Draw();
	
	private:
		std::vector<float> vertices;
		std::vector<unsigned int> index;
		
		// VAO, VBO, EBO
		GLuint _VAO = 0;
		GLuint _VBO;
		GLuint _EBO;
		//unsigned int triangleIndexSize;
		
	private:
		//GLuint ProgramID;
		//GLuint CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader );
};

/* IMPL of quad class */
void mesh_quad::Init(const std::vector<float>& v, const std::vector<unsigned int>& i){
	// copy data to vertices
	this -> vertices = v;
	this -> index = i;
	
	glGenVertexArrays(1, &_VAO);
    glGenBuffers(1, &_VBO);
    glGenBuffers(1, &_EBO);
    
    // bind the Vertex Array Object first, then bind and set vertex buffer(s), and then configure vertex attributes(s).
    glBindVertexArray(_VAO);

    glBindBuffer(GL_ARRAY_BUFFER, _VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), &vertices[0], GL_STATIC_DRAW);

	// 3-dimension position value
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    
    // 2-dimension texture coordinates
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, _EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, index.size() * sizeof(int), &index[0], GL_STATIC_DRAW);

    // note that this is allowed, the call to glVertexAttribPointer registered VBO as the vertex attribute's bound vertex buffer object so afterwards we can safely unbind
    glBindBuffer(GL_ARRAY_BUFFER, 0); 

    // You can unbind the VAO afterwards so other VAO calls won't accidentally modify this VAO, but this rarely happens. Modifying other
    // VAOs requires a call to glBindVertexArray anyways so we generally don't unbind VAOs (nor VBOs) when it's not directly necessary.
    glBindVertexArray(0);
}

void mesh_quad::Draw(){
	//glUseProgram(program_id);
    glBindVertexArray(_VAO);
    //glDrawArrays(GL_TRIANGLES, 0, 3);
    glDrawElements(GL_TRIANGLES, index.size(), GL_UNSIGNED_INT, 0);
}

#endif
