#include "companionWindow.hh"
#include <vector>

conpanionWindow_component::conpanionWindow_component(){
}

conpanionWindow_component::~conpanionWindow_component(){
	
}

GLuint conpanionWindow_component::CompileGLShader( const char *pchVertexShader, const char *pchFragmentShader )
{
	GLuint unProgramID = glCreateProgram();

	GLuint nSceneVertexShader = glCreateShader(GL_VERTEX_SHADER);
	glShaderSource( nSceneVertexShader, 1, &pchVertexShader, NULL);
	glCompileShader( nSceneVertexShader );

	GLint vShaderCompiled = GL_FALSE;
	glGetShaderiv( nSceneVertexShader, GL_COMPILE_STATUS, &vShaderCompiled);
	if ( vShaderCompiled != GL_TRUE)
	{
		//dprintf("%s - Unable to compile vertex shader %d!\n", pchShaderName, nSceneVertexShader);
		glDeleteProgram( unProgramID );
		glDeleteShader( nSceneVertexShader );
		return 0;
	}
	glAttachShader( unProgramID, nSceneVertexShader);
	glDeleteShader( nSceneVertexShader ); // the program hangs onto this once it's attached

	GLuint  nSceneFragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource( nSceneFragmentShader, 1, &pchFragmentShader, NULL);
	glCompileShader( nSceneFragmentShader );

	GLint fShaderCompiled = GL_FALSE;
	glGetShaderiv( nSceneFragmentShader, GL_COMPILE_STATUS, &fShaderCompiled);
	if (fShaderCompiled != GL_TRUE)
	{
		//dprintf("%s - Unable to compile fragment shader %d!\n", pchShaderName, nSceneFragmentShader );
		glDeleteProgram( unProgramID );
		glDeleteShader( nSceneFragmentShader );
		return 0;	
	}

	glAttachShader( unProgramID, nSceneFragmentShader );
	glDeleteShader( nSceneFragmentShader ); // the program hangs onto this once it's attached

	glLinkProgram( unProgramID );

	GLint programSuccess = GL_TRUE;
	glGetProgramiv( unProgramID, GL_LINK_STATUS, &programSuccess);
	if ( programSuccess != GL_TRUE )
	{
		//dprintf("%s - Error linking program %d!\n", pchShaderName, unProgramID);
		glDeleteProgram( unProgramID );
		return 0;
	}

	glUseProgram( unProgramID );
	glUseProgram( 0 );

	return unProgramID;
}

void conpanionWindow_component::CreatShader(){
	CompanionWindowProgramID = CompileGLShader(
		// vertex shader
		"#version 410 core\n"
		"layout(location = 0) in vec4 position;\n"
		"layout(location = 1) in vec2 v2UVIn;\n"
		"noperspective out vec2 v2UV;\n"
		"void main()\n"
		"{\n"
		"	v2UV = v2UVIn;\n"
		"	gl_Position = position;\n"
		"}\n",

		// fragment shader
		"#version 410 core\n"
		"uniform sampler2D mytexture;\n"
		"noperspective in vec2 v2UV;\n"
		"out vec4 outputColor;\n"
		"void main()\n"
		"{\n"
		"		outputColor = texture(mytexture, v2UV);\n"
		"}\n"
		);
}

void conpanionWindow_component::Init(){
	CreatShader();
	std::vector<VertexDataWindow> vVerts;

	// left eye verts
	vVerts.push_back( VertexDataWindow( Vector2(-1, -1), Vector2(0, 1)) );
	vVerts.push_back( VertexDataWindow( Vector2(0, -1), Vector2(1, 1)) );
	vVerts.push_back( VertexDataWindow( Vector2(-1, 1), Vector2(0, 0)) );
	vVerts.push_back( VertexDataWindow( Vector2(0, 1), Vector2(1, 0)) );

	// right eye verts
	vVerts.push_back( VertexDataWindow( Vector2(0, -1), Vector2(0, 1)) );
	vVerts.push_back( VertexDataWindow( Vector2(1, -1), Vector2(1, 1)) );
	vVerts.push_back( VertexDataWindow( Vector2(0, 1), Vector2(0, 0)) );
	vVerts.push_back( VertexDataWindow( Vector2(1, 1), Vector2(1, 0)) );

	GLushort vIndices[] = { 0, 1, 3,   0, 3, 2,   4, 5, 7,   4, 7, 6};
	CompanionWindowIndexSize = 3 * 4;

	glGenVertexArrays( 1, &CompanionWindowVAO );
	glBindVertexArray( CompanionWindowVAO );

	glGenBuffers( 1, &CompanionWindowIDVertBuffer );
	glBindBuffer( GL_ARRAY_BUFFER, CompanionWindowIDVertBuffer );
	glBufferData( GL_ARRAY_BUFFER, vVerts.size()*sizeof(VertexDataWindow), &vVerts[0], GL_STATIC_DRAW );

	glGenBuffers( 1, &CompanionWindowIDIndexBuffer );
	glBindBuffer( GL_ELEMENT_ARRAY_BUFFER, CompanionWindowIDIndexBuffer );
	glBufferData( GL_ELEMENT_ARRAY_BUFFER, CompanionWindowIndexSize *sizeof(GLushort), &vIndices[0], GL_STATIC_DRAW );

	glEnableVertexAttribArray( 0 );
	glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(VertexDataWindow), (void *)offsetof( VertexDataWindow, position ) );

	glEnableVertexAttribArray( 1 );
	glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(VertexDataWindow), (void *)offsetof( VertexDataWindow, texCoord ) );

	glBindVertexArray( 0 );

	glDisableVertexAttribArray(0);
	glDisableVertexAttribArray(1);

	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

void conpanionWindow_component::Set_render_window(int width, int height){
	CreateFrameBuffer(width, height, leftEyeDesc);
	CreateFrameBuffer(width, height, rightEyeDesc);
}

bool conpanionWindow_component::CreateFrameBuffer( int nWidth, int nHeight, FramebufferDesc &framebufferDesc ){
	glGenFramebuffers(1, &framebufferDesc.RenderFramebufferId );
	glBindFramebuffer(GL_FRAMEBUFFER, framebufferDesc.RenderFramebufferId);

	glGenRenderbuffers(1, &framebufferDesc.DepthBufferId);
	glBindRenderbuffer(GL_RENDERBUFFER, framebufferDesc.DepthBufferId);
	glRenderbufferStorageMultisample(GL_RENDERBUFFER, 2, GL_DEPTH_COMPONENT, nWidth, nHeight );
	glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,	framebufferDesc.DepthBufferId );

	glGenTextures(1, &framebufferDesc.RenderTextureId );
	glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, framebufferDesc.RenderTextureId );
	glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 2, GL_RGBA8, nWidth, nHeight, true);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, framebufferDesc.RenderTextureId, 0);

	glGenFramebuffers(1, &framebufferDesc.ResolveFramebufferId );
	glBindFramebuffer(GL_FRAMEBUFFER, framebufferDesc.ResolveFramebufferId);

	glGenTextures(1, &framebufferDesc.ResolveTextureId );
	glBindTexture(GL_TEXTURE_2D, framebufferDesc.ResolveTextureId );
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, nWidth, nHeight, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, framebufferDesc.ResolveTextureId, 0);

	// check FBO status
	GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
	if (status != GL_FRAMEBUFFER_COMPLETE)
	{
		return false;
	}

	glBindFramebuffer( GL_FRAMEBUFFER, 0 );

	return true;
}

void conpanionWindow_component::Bind_frameBuffer(conpanionWindow_type type_){
	switch(type_){
		case conpanionWindow_type::Left:
			// Left Eye
			glEnable( GL_MULTISAMPLE );
			glBindFramebuffer( GL_FRAMEBUFFER, leftEyeDesc.RenderFramebufferId );
			break;
		case conpanionWindow_type::Right:
			// Right Eye
			glEnable( GL_MULTISAMPLE );
			glBindFramebuffer( GL_FRAMEBUFFER, rightEyeDesc.RenderFramebufferId );
			break;
	}
}

void conpanionWindow_component::Generate_mutisampler(int width_, int height_, conpanionWindow_type type_){
	switch(type_){
		case conpanionWindow_type::Left:
			// Left Eye
			glBindFramebuffer( GL_FRAMEBUFFER, 0 );
			glDisable( GL_MULTISAMPLE );
			
			glBindFramebuffer(GL_READ_FRAMEBUFFER, leftEyeDesc.RenderFramebufferId);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, leftEyeDesc.ResolveFramebufferId );
			glBlitFramebuffer( 0, 0, width_, height_, 0, 0, width_, height_, GL_COLOR_BUFFER_BIT, GL_LINEAR );

			glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0 );
			break;
		case conpanionWindow_type::Right:
			// Right Eye
			glBindFramebuffer( GL_FRAMEBUFFER, 0 );
			glDisable( GL_MULTISAMPLE );
			
			glBindFramebuffer(GL_READ_FRAMEBUFFER, rightEyeDesc.RenderFramebufferId);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, rightEyeDesc.ResolveFramebufferId );
			glBlitFramebuffer( 0, 0, width_, height_, 0, 0, width_, height_, GL_COLOR_BUFFER_BIT, GL_LINEAR );

			glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0 );
			break;
	}
}

void conpanionWindow_component::RenderCompanionWindow(unsigned int width_, unsigned int height_){
	glDisable(GL_DEPTH_TEST);
	glViewport( 0, 0, width_, height_ );

	glBindVertexArray( CompanionWindowVAO );
	glUseProgram( CompanionWindowProgramID );
	//CompanionWindow_GLSL.use();

	// render left eye (first half of index array )
	glBindTexture(GL_TEXTURE_2D, leftEyeDesc.ResolveTextureId );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR );
	glDrawElements( GL_TRIANGLES, CompanionWindowIndexSize/2, GL_UNSIGNED_SHORT, 0 );

	// render right eye (second half of index array )
	glBindTexture(GL_TEXTURE_2D, rightEyeDesc.ResolveTextureId  );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR );
	glDrawElements( GL_TRIANGLES, CompanionWindowIndexSize/2, GL_UNSIGNED_SHORT, (const void *)(uintptr_t)(CompanionWindowIndexSize) );

	glBindVertexArray( 0 );
	glUseProgram( 0 );
}
