#include "../include/PWP3D.hpp"

//PWP3Dを実行するソースコード。
//事前準備
//1．カメラを利用可能にするコマンド（以下）をターミナル上でプロジェクトフォルダ内で実行。(コマンド：sudo sh +x Xiema\ camera\ setting)
//2. 「build」内で「make」を実行する。
//3. 「./main」でプログラムを実行する。

int main(int argc, char** argv){
	glfw3_window *My_app = new pwp3d();
	My_app -> SetInstance(My_app);
	My_app -> CreateWindow(GL_WINDOW_WIDTH, GL_WINDOW_HEIGHT, "tracking application");
	My_app -> Initilize();
	My_app -> RunMainLoop();
	My_app -> Destory_all();
	
	delete My_app;	
	return 0;
}

