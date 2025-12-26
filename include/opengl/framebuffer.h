#ifndef FRAME_BUFFER__H__
#define FRAME_BUFFER__H__

class frame_buffer{
	public:
		// frame buffer must created with right way
		frame_buffer(){};
		virtual ~frame_buffer();
		
		/* method for interface frame buffer class */
		// generate a framebuffer
		void Generate(int width_, int heigh_);
		void Destory();
		
		// bind this frame buffer
		inline void bind(){ glBindFramebuffer(GL_FRAMEBUFFER, fbo); }
		inline void unbind(){ glBindFramebuffer(GL_FRAMEBUFFER, 0); }
		
		// get color texture
		inline const GLuint& get_color_tex(){ return color_texture; }
		inline const GLuint& get_depth_tex(){ return depth_texture; } 
		
	private:
		int frame_width_;
		int frame_height_;
		
		//unsigned int m_FBO, m_RBO;      // the underlying OpenGL object IDs of the framebuffer and underlying render buffer object	
		GLuint fbo;
		GLuint color_texture;
		GLuint depth_texture;
		
};

/* IMPL of frame buffer class */
static const GLenum draw_buffers[1] = { GL_COLOR_ATTACHMENT0 };
//GLenum frame_buffer::fbo = 0;
//GLenum frame_buffer::color_texture = 0;
//GLenum frame_buffer::depth_texture = 0;

void frame_buffer::Generate(int w, int h){
	//draw_buffers[1] = { GL_COLOR_ATTACHMENT0 };
	
	this -> frame_width_ = w;
	this -> frame_height_ = h;

	//glGenFramebuffers(1, &fbo);
    glCreateFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

	// for now, texture use 1 mipmap level
    glGenTextures(1, &color_texture);
    glBindTexture(GL_TEXTURE_2D, color_texture);
    glTextureStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, frame_width_, frame_height_);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glGenTextures(1, &depth_texture);
    glBindTexture(GL_TEXTURE_2D, depth_texture);
    glTextureStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, frame_width_, frame_height_);

    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, color_texture, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depth_texture, 0);

    // specify which buffer to draw
    glDrawBuffers(1, draw_buffers);
    
	// back to default framebuffer
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

frame_buffer::~frame_buffer(){
	//glDeleteFramebuffers(1, &fbo);
    //glDeleteTextures(1, &color_texture);
}

void frame_buffer::Destory(){
	glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &color_texture);
}


#endif
