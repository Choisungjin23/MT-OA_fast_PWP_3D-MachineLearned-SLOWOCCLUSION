#ifndef CONPANION_COMPONENT_HH
#define CONPANION_COMPONENT_HH

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include "tools/Matrices.h"
//#include "shader.hh"

struct FramebufferDesc{
	GLuint DepthBufferId;
	GLuint RenderTextureId;
	GLuint RenderFramebufferId;
	GLuint ResolveTextureId;
	GLuint ResolveFramebufferId;
	};

struct VertexDataWindow{
	Vector2 position;
	Vector2 texCoord;
	VertexDataWindow( const Vector2 & pos, const Vector2 tex ) :  position(pos), texCoord(tex) {	}
	};
	
	enum conpanionWindow_type{Left = 1, Right = 2};

class conpanionWindow_component{
	
	
	public:
	conpanionWindow_component();
	~conpanionWindow_component();
	public:
		void Init();
		void Set_render_window(int width, int height);
		void Bind_frameBuffer(conpanionWindow_type type_);
		void Generate_mutisampler(int width_, int height_, conpanionWindow_type type_);
		void RenderCompanionWindow(unsigned int width_, unsigned int height_);
		void CreatShader();
		GLuint CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader );
	private:
		// VAO, VBO, EBO
		GLuint CompanionWindowVAO;
		GLuint CompanionWindowIDVertBuffer;
		GLuint CompanionWindowIDIndexBuffer;
		unsigned int CompanionWindowIndexSize;
		
	private:
		//Shader companionShader;
		//Shader rendertestShader;
		GLuint CompanionWindowProgramID;
		//Shader CompanionWindow_GLSL;
		
	private:
		bool CreateFrameBuffer( int nWidth, int nHeight, FramebufferDesc &framebufferDesc );
		FramebufferDesc leftEyeDesc;
		FramebufferDesc rightEyeDesc;
};
#endif
