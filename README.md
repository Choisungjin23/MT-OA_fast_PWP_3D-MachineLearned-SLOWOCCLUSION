# Occlusion-Aware Fast-PWP3D

A research implementation of real-time 6-DoF object tracking from a single XIMEA camera. The tracker aligns a known 3D mesh to live images. A logistic-regression classifier identifies likely occlusion boundaries so that the estimated occluded pixels can be excluded from the pose update at one pyramid level.

## Demonstration Video

The following video demonstrates the MT-OA Fast-PWP3D tracking system, 
designed for robust real-time 3D object tracking under occlusion.

[![MT-OA Fast-PWP3D Demonstration](https://img.youtube.com/vi/QhIUeO6H-2o/0.jpg)](https://www.youtube.com/watch?v=QhIUeO6H-2o)

*Click the thumbnail above to watch the demonstration on YouTube.*

## Quick start

The live tracker runs on a **native Linux workstation with an NVIDIA GPU and one XIMEA camera**. From Windows, you can use PowerShell to connect to the workstation. The offline labeling tools also run directly on Windows. [Windows setup](docs/setup.md#access-the-linux-host-from-windows) · [Offline tools](docs/occlusion-workflow.md#offline-tools-on-windows)

**1. Get the code.** On the Linux workstation, run:

```bash
git clone https://github.com/Choisungjin23/MT-OA_fast_PWP_3D-MachineLearned-SLOWOCCLUSION.git
cd MT-OA_fast_PWP_3D-MachineLearned-SLOWOCCLUSION
```

**2. Build and calibrate.** Install the dependencies, build the `main` target, and set the `cam1` calibration and initial mesh pose for your setup. The default mesh is `kendama`. [Build instructions](docs/setup.md#build-the-tracker) · [Camera and object setup](docs/setup.md#configure-your-camera-and-object)

**3. Start the tracker.** Open a terminal in the workstation’s NVIDIA-backed graphical desktop. From the repository root, run:

```bash
mkdir -p build/obj_pose_data
cd build
./main
```

**4. Align and track.** Keep the object fully visible. With the tracker window focused, press **R** to reset the pose, then **B** to show the projected silhouette. Once it aligns with the object, press **P** to start tracking. Press **Esc** to exit. The default build also switches modes on a timer. [Controls and outputs](docs/setup.md#run-a-tracking-session)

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
