# Occlusion-Aware Fast-PWP3D

A research implementation of real-time 6-DoF object tracking from a single XIMEA camera. The tracker aligns a known 3D mesh to live images. A logistic-regression classifier identifies likely occlusion boundaries so that the estimated occluded pixels can be excluded from the pose update at one pyramid level.

## Start here

| Goal | Instructions |
| --- | --- |
| Build the tracker, calibrate a camera, and track a physical object | [Setup and operation](docs/setup.md) |
| Understand the pose update and occlusion classifier | [Method and experiment workflow](docs/occlusion-workflow.md#tracking-and-occlusion) |
| Collect examples, label edges, or measure image-space tracking error | [Data collection and evaluation](docs/occlusion-workflow.md#collect-and-label-edge-candidates) |

The C++ tracker targets a **native Linux workstation with an NVIDIA GPU, a working CUDA–OpenGL desktop session, and one XIMEA camera**. From Windows, use PowerShell to access the Linux host. The offline Python labeling and evaluation tools can run directly on Windows with previously recorded data. See [platform requirements](docs/setup.md#platform-and-dependencies) before installing packages.

## First tracking session

1. Follow [Setup and operation](docs/setup.md) to install the dependencies and build the `main` target. The build uses legacy CUDA texture references and expects CUDA under `/usr/local/cuda`.
2. Prepare the camera calibration and initial mesh pose. The source defaults to the bundled `kendama` mesh, and the physical object should be fully visible for the first alignment.
3. Launch `./main` from the repository's `build/` directory. The application finds shaders, meshes, and calibration relative to that working directory.
4. With the tracker window focused, press **R** to reset the pose, **B** to render the predicted silhouette, and **P** to start tracking once the silhouette aligns. Press **Esc** to exit. The default build also switches modes on a timer.
5. Check the overlay in the tracker window. During tracking, the `Occ_ML_Candidates_BIG` window shows the occlusion visualization. A successful accepted mask also produces `[OCCL_MASK] applied pixels=…` in the terminal.

## How it works

1. The camera supplies RAW8 frames. CUDA debayers and crops the image and builds a three-level pyramid.
2. OpenGL projects the mesh at the current pose to produce a depth image and silhouette. CUDA computes contour and texture terms for the next pose update.
3. At the 256 × 256 pyramid level, the tracker scores candidate edges observed inside the rendered silhouette. If the best edge passes the classifier threshold, a separate rule selects which side of the edge is likely occluded.
4. The tracker masks that region when accumulating the level-1 Jacobian and Hessian. It solves a six-parameter pose increment and updates the rigid transform on SE(3).

The application runs a live camera stream. The checked-in classifier is embedded in C++, and the JSON file records the corresponding parameters for inspection. The repository includes tools for candidate labeling and frame evaluation. See [the workflow](docs/occlusion-workflow.md) for the inputs, outputs, and information needed to retrain or evaluate the model.

## Repository map

| Path | Role |
| --- | --- |
| [`src/main.cpp`](src/main.cpp) | Application entry point |
| [`include/PWP3D.hpp`](include/PWP3D.hpp) | Tracking loop, pose updates, occlusion detection, and recording |
| [`include/Parameter.hpp`](include/Parameter.hpp) | Mesh, initial translation, camera dimensions, and optimization constants |
| [`include/XimeaData.hpp`](include/XimeaData.hpp) | Live camera configuration and acquisition |
| [`src/CameraData.cpp`](src/CameraData.cpp) and [`src/CameraLevelData.cpp`](src/CameraLevelData.cpp) | Calibration loading and per-level projection |
| [`CUDA_C_src/cuda_kernal.cu`](CUDA_C_src/cuda_kernal.cu) | Image processing, distance transforms, and optimization kernels |
| [`resources/`](resources/) and [`shader/`](shader/) | Meshes, calibration examples, and GLSL shaders |
| [`occl_lr_model.json`](occl_lr_model.json) | Logistic-regression scaler and coefficients |
| [`labeling.py`](labeling.py) and [`annotate_hrlu.py`](annotate_hrlu.py) | Offline edge labels and point-based image-space evaluation |

The CMake project retains a historical two-camera name. The current `main` target opens XIMEA device index `0` and uses the `cam1` calibration.

## Upstream credit

The original K2 tracker notice in [`README.txt`](README.txt) credits Yang Liu and the Namiki Laboratory at Chiba University and identifies the upstream K2 software as GPL-3.0-or-later. The upstream tracking paper is Y. Liu, P. Sun, and A. Namiki, “Target Tracking of Moving and Rotating Object by High-Speed Monocular Active Vision,” *IEEE Sensors Journal*, 20(12), 6727–6744, 2020. [DOI](https://doi.org/10.1109/JSEN.2020.2976202)
