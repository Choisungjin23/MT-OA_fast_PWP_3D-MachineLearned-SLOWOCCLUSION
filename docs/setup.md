# Setup and operation

This guide covers the live single-camera `main` target. The build steps are derived from the checked-in source and CMake configuration. Confirm the dependency and acquisition checks on your camera workstation before running an experiment.

## Platform and dependencies

| Component | Requirements |
| --- | --- |
| Host | Native Linux with a graphical session and an NVIDIA GPU that can share OpenGL textures with CUDA |
| Camera | One XIMEA camera with xiAPI headers and the `m3api` library installed. Confirm the camera opens in CamTool or an xiAPI sample first. |
| Compiler and tools | C++14-capable GCC/G++, CMake, and OpenMP. The commands below use CMake 3.13 or newer. |
| CUDA | The CMake rule calls `/usr/local/cuda/bin/nvcc` and searches `/usr/local/cuda/lib64`. CUDA 11.8 is a starting point for the legacy runtime texture-reference API used by the source. Match the compiler, driver, toolkit, and GPU. Toolkits that removed this API require a source port. |
| Vision and graphics | OpenCV C++ development libraries with `ximgproc` from OpenCV contrib and a working HighGUI backend, plus GLFW, an OpenGL 4.5 core context, X11 development libraries, and Assimp. GLAD and GLM headers are bundled. |
| Python headers | CMake links the Python development library. The bundled plotting header also includes NumPy's C headers, so the example passes the NumPy include path. |

Vendor installation and compatibility references are available from [XIMEA xiAPI for Linux](https://www.ximea.com/support/wiki/apis/ximea_linux_software_package), the [CUDA 11.8 Linux installation guide](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html), and the [CUDA 11.8 legacy texture-reference documentation](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-runtime-api/group__CUDART__TEXTURE.html).

### Access the Linux host from Windows

Open PowerShell and connect to the workstation using its real SSH address.

```powershell
ssh user@linux-workstation
```

Run the Linux installation and build commands below in that session. To start the GUI, use a terminal in the workstation's NVIDIA-backed graphical desktop, either locally or through remote desktop access that preserves the required OpenGL context. The tracker shares GPU textures between CUDA and OpenGL. NVIDIA lists that interoperability as unsupported under WSL. For Windows-only use, see the [offline Python tools](occlusion-workflow.md#offline-tools-on-windows). [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/#features-not-yet-supported)

### Install the Linux dependencies

Ubuntu 22.04 with a matching GPU, driver, and CUDA 11.8 toolchain is a starting configuration. Install the NVIDIA driver and toolkit and the XIMEA Linux package using the vendor guides above. Install the distribution's development packages on the Linux workstation.

```bash
sudo apt update
sudo apt install git build-essential cmake mesa-utils \
  libopencv-dev libopencv-contrib-dev libassimp-dev libglfw3-dev \
  libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev libxi-dev libxcursor-dev \
  python3-dev python3-numpy
```

Check the tools on the workstation. Run `glxinfo -B` from its graphical desktop.

```bash
nvidia-smi
/usr/local/cuda/bin/nvcc --version
glxinfo -B
```

Look for the intended NVIDIA GPU and an OpenGL core profile of at least 4.5. If the system reports a software renderer or a different GPU, correct the graphics session before launching the tracker.

## Build the tracker

```bash
git clone https://github.com/Choisungjin23/MT-OA_fast_PWP_3D-MachineLearned-SLOWOCCLUSION.git
cd MT-OA_fast_PWP_3D-MachineLearned-SLOWOCCLUSION
```

The checked-in `CMakeLists.txt` links `glfw3`. If using Ubuntu's shared `libglfw.so` from `libglfw3-dev`, change the `glfw3` link item to `glfw` in your local [CMakeLists.txt](../CMakeLists.txt) before building. If your system supplies `libglfw3.a`, keep the original link item. [Ubuntu GLFW development package](https://packages.ubuntu.com/jammy/amd64/libglfw3-dev/filelist)

```bash
numpy_include="$(/usr/bin/python3 -c 'import numpy; print(numpy.get_include())')"
cmake -S . -B build \
  -DCMAKE_CXX_FLAGS="-I${numpy_include}"

# Force the CUDA source to be newer than the checked-in shared library.
touch CUDA_C_src/cuda_kernal.cu
cmake --build build --target main --parallel
```

Check that CMake's `Found PythonLibs` entry matches the Python version used for the NumPy headers. CMake writes the rebuilt `libcuda_kernal.so` under `CUDA_C_src/`. A rebuild may show it as modified in Git. This command builds only the live tracker. The optional `test_se3` target needs the TooN headers (`libtoon-dev` on Ubuntu) and prints a comparison of two SE(3) exponential implementations.

## Configure your camera and object

1. **Check acquisition.** [`XimeaData.hpp`](../include/XimeaData.hpp) opens device index `0`, uses RAW8 with 1× downsampling, and requests 2,500 µs exposure and 350 fps. Treat the requested frame rate as a setting. Verify the camera's actual frame size, RAW8 Bayer layout, exposure, and acquisition rate in the vendor viewer. [`Parameter.hpp`](../include/Parameter.hpp) assumes a 1280 × 1024 input.
2. **Provide calibration.** Replace the values in the [cam1 intrinsic matrix](../resources/calibration_parameter/intrinsic_matrix/cam1/intrinsicMatrix.m) and [cam1 extrinsic matrix](../resources/calibration_parameter/stereo_matrix/cam1/extrinsicMatrix.m) with values for your setup. The loader reads numeric rows in the existing bracket and comma format, with 3 × 3 intrinsics and a 4 × 4 transform. The included cam1 transform is identity, consistent with taking the first camera as the reference. The live loader reads these `.m` files as text. The corresponding CSV and distortion files are reference assets.
3. **Check crop and projection together.** [`RGBImageGet`](../include/PWP3D.hpp) crops the input to 512 × 512, yielding origin (384, 256) for the default resolution. [`SetInstrinsicCameraMatrix`](../src/CameraLevelData.cpp) separately subtracts legacy offsets (260, 130) for the per-level intrinsics, and the OpenGL projection currently centers the principal point. These conventions can disagree on a new camera. Check that the silhouette remains aligned near the image edges, and reconcile the raw crop, per-level intrinsic matrices, and renderer projection if needed. The live pipeline does not apply distortion coefficients. Several image sizes are fixed in the source, so review buffers and CUDA operations before changing the tracking pyramid.
4. **Choose the object.** Put a mesh at `resources/objects/<name>/<name>.obj` and set `MODEL_NAME` to `<name>` in [`Parameter.hpp`](../include/Parameter.hpp). Use consistent units for the mesh, calibration translations, and initial pose. Default translation is (0, 0, 900) in the code's coordinate units. [`InitializeProcess`](../include/PWP3D.hpp) applies a 180° rotation around Z. Adjust the initial translation and rotation for your physical object and rebuild.

## Run a tracking session

From the repository root, on the Linux graphical desktop:

```bash
mkdir -p build/obj_pose_data
cd build
./main
```

The working directory matters because `PROJECT_PATH` is derived from its parent. Give the tracker window keyboard focus, start with an unobstructed object, and use the buffer overlay to align the starting pose before tracking. Keep the target in the cropped region.

| Key | Action |
| --- | --- |
| `R` | Reset the pose and histogram-initialization flags |
| `B` | Render the mesh silhouette at the current pose |
| `P` | Start iterative pose tracking |
| `Esc` | Exit the tracker and close acquisition |
| `F1`, `F2` | Switch to fullscreen or windowed mode |

The main loop also calls `AutoTracking()`. It first selects buffer mode around 20 seconds and tracking around 30 seconds, and later resets the pose. For manual-only experiments, remove or disable the `AutoTracking(currentTime)` call in [`PWP3D.hpp`](../include/PWP3D.hpp) in your local copy and rebuild.

### What a working run shows

- **Tracker overlay.** The pose follows a slowly moved object, and the rendered contour returns to the object boundary after small movements.
- **Occlusion debug view.** Tracking opens `Occ_ML_Candidates_BIG`. A selected mask shows estimated occluded pixels in red and the rest of the rendered silhouette in green. With the default logging flag, accepted masks also print `[OCCL_MASK] applied pixels=…`.
- **Pose output.** `build/obj_pose_data/` contains one translation file per axis and one file per rotation-matrix entry. Samples are written at iteration index 5, the last of the default six iterations, including during initialization or buffer mode. The current loop creates `time.txt` through `IOFile` but does not write timestamps to it. Each run opens these files for a new recording.
- **Speed output.** `[Proposed Method Speed]` is a 20-tracking-frame average for the tracking section, including GPU synchronization. Camera acquisition and final display are outside that timing interval. The displayed processing frequency is separate from the camera acquisition rate.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `opencv2/ximgproc.hpp` missing | Install the OpenCV contrib development headers and make sure CMake finds the same OpenCV installation. |
| `numpy/arrayobject.h` missing | Verify the NumPy include path in the configure command and use Python development headers for the same interpreter. |
| `cannot find -lglfw3` | Check the library filename. Ubuntu's shared GLFW uses the `glfw` CMake link item. |
| `m3api/xiApi.h` missing or `-lm3api` unavailable | Install the official XIMEA Linux SDK. Check where it installed the headers and linker library. |
| A shared library is missing at startup | Run `ldd build/main` from the repository root to identify the missing dependency. Check the CUDA and xiAPI library paths. |
| `texture is not a template` or legacy texture binding errors | Check the exact `nvcc` CMake invokes. Use a compatible 11.x toolkit or port the kernels to texture objects. For a kernel-image error, check the GPU architectures the toolkit can target. The custom CMake `nvcc` command controls those flags. |
| GLFW fails to initialize or CUDA–OpenGL registration fails | Use a session with OpenGL 4.5 core on the CUDA-capable NVIDIA GPU. Check both `glxinfo -B` and `nvidia-smi`. |
| No image, a corrupt image, or a crash during acquisition | Verify that device 0 works in CamTool, and that the actual RAW8 image size and Bayer pattern match the source. The current camera wrapper has minimal xiAPI return-code handling. |
| Mesh or shader files fail to load | Launch from the repository's `build/` directory. Check the mesh name, file name, and calibration paths. |
| Overlay starts correctly near the center but drifts at the edges | Check calibration, crop offsets, projection, and lens distortion before tuning the classifier. |
| No pose files | Create `build/obj_pose_data/` before starting. Give the program write access to it. |
