#ifndef TEXTURE2D_H__
#define TEXTURE2D_H__

//#define GLEW_STATIC
//#include <GL/glew.h>

class Texture2D
{
	private:
		// holds the ID of the texture object
		GLuint ID = 0;
    
		// Texture image dimensions
		GLuint Width = 0; // width of loaded image in pixels
		GLuint Height = 0; // height of loaded image in pixels
    
		// Texture Format
		GLenum InternalFormat = GL_RGBA8; // format of texture object
		//GLenum ImageFormat    = GL_RGB; // format of loaded image
    
		// Texture configuration
		GLenum FilterMin      = GL_LINEAR;          // filtering mode if texture pixels < screen pixels
		GLenum FilterMax      = GL_LINEAR;          // filtering mode if texture pixels > screen pixels
		GLenum WrapS          = GL_MIRRORED_REPEAT; // wrapping mode on S axis
		GLenum WrapT          = GL_MIRRORED_REPEAT; // wrapping mode on T axis
    
    
	public:
		// 
		Texture2D(){}
		
		// generates texture from array of image data
		void Generate(GLuint width, GLuint height, const unsigned char *data = 0);
		
		void Update(GLuint width, GLuint height, const unsigned char *data);
		
		inline GLuint Get_ID(){ return ID; }
		inline GLuint* Get_ID_ptr(){ return &ID; }
		
		// binds the texture as the current active GL_TEXTURE_2D texture object and texture unit if given
		inline void Bind() const{ glBindTexture(GL_TEXTURE_2D, ID); }
		inline void unBind() const{ glBindTexture(GL_TEXTURE_2D, 0); }
};

/* IMPL of Texture2D class */
void Texture2D::Generate(GLuint width, GLuint height, const unsigned char *data){
	
	glCreateTextures(GL_TEXTURE_2D, 1, &ID);

    this->Width = width;
    this->Height = height;
    
    // Specify texture storage
    glTextureStorage2D(ID, 1, InternalFormat, Width, Height);
    glBindTexture(GL_TEXTURE_2D, ID);
    
    // update image data to texture storage
    if (data != 0)
		glTextureSubImage2D(ID, 0, 0, 0, Width, Height, GL_RGB, GL_UNSIGNED_BYTE, data);
    
    //glTexImage2D(GL_TEXTURE_2D, 0, InternalFormat, width, height, 0, ImageFormat, GL_UNSIGNED_BYTE, data);
    // Set Texture wrap and filter modes
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, WrapS);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, WrapT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, FilterMin);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, FilterMax);
    
    // Unbind texture
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Texture2D::Update(GLuint width, GLuint height, const unsigned char *data){
	//glTextureSubImage2D(ID, 0, 0, 0, width, height, GL_RGBA, GL_FLOAT, data);
	glTextureSubImage2D(ID, 0, 0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, data);
}

#endif
