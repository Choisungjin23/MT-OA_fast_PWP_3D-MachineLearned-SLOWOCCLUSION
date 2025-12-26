cmake_minimum_required(VERSION 3.5)
project(2cam_Fast-PWP3D) ##default : monocular_k2_tracker

## Compile as C++11, supported in ROS Kinetic and newer
add_compile_options(-std=c++14)
#add_compile_options(-fopenmp)

find_package(OpenCV REQUIRED)
find_package(PythonLibs REQUIRED)

###########
## Build ##
###########

## Specify additional locations of header files
## Your package locations should be listed before other locations
include_directories(
  /usr/include
  ${PROJECT_SOURCE_DIR}/include
  /usr/local/cuda/include
  ${PYTHON_INCLUDE_DIRS}
)


# compile CUDA
link_directories(${PROJECT_SOURCE_DIR}/CUDA_C_src)
link_directories(/usr/local/cuda/lib64)
set(OBJS -lcuda_kernal -lcudart)

# compile third library
add_library(GLAD_LIB_ "include/glad/glad.c")
set(LIBS GLAD_LIB_ ${OpenCV_LIBRARIES})

set(LIBS ${LIBS} glfw3 X11 Xrandr Xinerama Xi Xcursor GL dl pthread assimp -lm3api)

#For OpenMP
find_package(OpenMP REQUIRED)
if(OpenMP_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

# ==== Build CUDA shared library (libcuda_kernal.so) automatically ====
set(CUDA_KERNAL_SRC ${PROJECT_SOURCE_DIR}/CUDA_C_src/cuda_kernal.cu)
set(CUDA_KERNAL_LIB ${PROJECT_SOURCE_DIR}/CUDA_C_src/libcuda_kernal.so)

add_custom_command(
    OUTPUT ${CUDA_KERNAL_LIB}
    COMMAND /usr/local/cuda/bin/nvcc
            -Xcompiler -fPIC
            -shared
            -O3
            -o ${CUDA_KERNAL_LIB}
            ${CUDA_KERNAL_SRC}
            -I${PROJECT_SOURCE_DIR}/include
            -I/usr/local/cuda/include
            -lcudart
    DEPENDS ${CUDA_KERNAL_SRC}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    COMMENT "Building ${CUDA_KERNAL_LIB} from ${CUDA_KERNAL_SRC}"
    VERBATIM
)

add_custom_target(cuda_kernal_build ALL DEPENDS ${CUDA_KERNAL_LIB})

## MAIN
add_executable(main src/main.cpp src/CameraLevelData.cpp src/JacobianLevel.cpp src/CameraData.cpp)
add_dependencies(main cuda_kernal_build)
target_link_libraries(main ${OBJS} ${LIBS} ${PYTHON_LIBRARIES} -lstdc++fs)

add_executable(test_se3 test/test_se3.cpp)
target_link_libraries(test_se3 ${LIBS})
