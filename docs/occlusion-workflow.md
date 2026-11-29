# Occlusion method and experiment workflow

## Tracking and occlusion

The tracker maintains a rigid pose for a known OBJ mesh. Each tracking frame runs six iterations across 128 × 128, 256 × 256, and 512 × 512 pyramids, with three, two, and one iteration respectively. At each iteration, the code renders the object, extracts a silhouette and a signed distance band, and accumulates a six-component derivative and symmetric Hessian on the GPU. The CPU solves the damped system by Cholesky decomposition and applies the resulting SE(3) increment to the previous pose. The relevant functions are `TrackingProcess`, `BufferFunction`, and `JacobianCalculation` in [`PWP3D.hpp`](../include/PWP3D.hpp).

With `OCCL_LR_MODEL_USE` enabled, the tracker runs the following steps once per tracking frame at level 1:

1. Apply Canny edge detection to the grayscale camera image and find candidates inside the projected silhouette.
2. Use each eligible edge to split the silhouette. Extract features from the two largest resulting regions, A and B.
3. Standardize the feature vector with the stored means and standard deviations and apply logistic regression. Accept the highest-scoring edge if its probability is at least **0.70**.
4. For that edge, mark the side with the larger `0.8 × color_mismatch_ratio + 0.2 × far_edge_ratio` as occluded. The color mismatch uses the cached foreground appearance histogram.
5. Upload the mask to CUDA. Masked level-1 pixels contribute zero to both the contour and texture derivatives in the Jacobian and Hessian. Levels 0 and 2 do not use this estimated mask. [CUDA source](../CUDA_C_src/cuda_kernal.cu)

The classifier feature order is fixed by `LRModel::ToVec13`.

| Feature columns | Meaning in the live classifier |
| --- | --- |
| `f_penetration`, `f_edge_len_norm` | Mean penetration of the candidate into the silhouette and edge pixel count normalized by image diagonal |
| `f_region_area_A`, `f_region_area_B`, `f_area_ratio` | Two region areas in pixels and the smaller-to-larger area ratio |
| `f_aspect_A`, `f_aspect_B` | Region bounding-box width divided by height |
| `f_far_ratio_A`, `f_far_ratio_B`, `f_far_diff` | Fractions of region pixels flagged by the distance-transform threshold and A minus B |
| `f_color_bad_A`, `f_color_bad_B`, `f_color_diff` | Fractions of pixels with low foreground histogram probability and A minus B |

The live parameters come from `LoadLRModel_Hardcoded` in [`PWP3D.hpp`](../include/PWP3D.hpp). [`occl_lr_model.json`](../occl_lr_model.json) mirrors the means, standard deviations, coefficients, and intercept. Its `default_threshold` is 0.5. The active C++ call passes 0.70 explicitly. Changing the JSON alone has no runtime effect.

## Offline tools on Windows

Open PowerShell in the repository root. The commands below use a local Python 3.12 environment and the GUI-enabled OpenCV package. Copy the recording or candidate dataset from your tracker workstation before running the tools.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy<2.4" opencv-python pandas
.\.venv\Scripts\python.exe .\labeling.py --help
```

The NumPy cap preserves `np.trapz`, which the evaluation script uses for time integration. [NumPy 2.4 release notes](https://numpy.org/doc/stable/release/2.4.0-notes.html)

## Collect and label edge candidates

1. Enable `OCCL_DATASET_MODE` near the top of [`PWP3D.hpp`](../include/PWP3D.hpp). Rebuild and run the tracker from `build/`. Align the mesh with a clear view of the target, start tracking, and record examples of both occlusion edges and other candidate edges.
2. Copy `build/occ_dataset/` as one folder. It contains `occl_edge_dataset.csv` plus `seg_%06d.png` and `rgb_%06d.png`, joined by `sample_id`. Each CSV row starts with `label=-1`. Archive the folder before restarting the tracker because dataset mode opens the same CSV for a new session.
3. On Windows, open the copied CSV with [`labeling.py`](../labeling.py). The default image folder is the CSV's directory. The display pairs the candidate segmentation with the camera image.

```powershell
.\.venv\Scripts\python.exe .\labeling.py --csv ".\build\occ_dataset\occl_edge_dataset.csv"
```

Adjust `--csv` to the copied path. Use `--img-dir` if the paired images live elsewhere. The script saves each labeling change to the CSV immediately.

| Key | Action |
| --- | --- |
| `1` | Label the candidate as an occlusion edge |
| `0` | Label the candidate as a non-occlusion edge |
| `S` | Clear the label to `-1` and advance |
| `N` or `D`, `P` or `A` | Move forward or backward |
| `G` | Jump to a sample ID or row index entered in the terminal |
| `Q` or `Esc` | Exit |

### Retraining considerations

The repository includes a feature log, a labeler, and model coefficients. The original labeled recordings, training script, split definitions, and training metrics are absent from the checked-in tree. For a new fit, exclude unlabeled rows, split by recording session to keep neighboring frames out of different splits, fit the scaler and logistic regression on the training split, and choose a threshold on held-out data.

Verify feature parity first. The dataset logger uses a legacy candidate-selection path and assigns its color features by putative occluded and visible sides. The live classifier assigns those features to the area-ranked regions A and B. Align the candidate generation, region ordering, and feature calculations before retraining from new logs. To deploy a replacement, update the C++ means, standard deviations, coefficients, intercept, and explicit threshold, then rebuild. Keep the JSON export in sync for inspection.

## Record and evaluate tracking frames

1. Enable `RECORD_FRAMES` alongside `OCCL_LR_MODEL_USE` in [`PWP3D.hpp`](../include/PWP3D.hpp), then rebuild and start a run from `build/`. Recorded tracking frames appear under `build/recordings/session_YYYY-MM-DD_HH-MM-SS/`.
2. Copy the entire session to the machine running the Python tools. Use a Windows path for `DATA_DIR` near the top of [`annotate_hrlu.py`](../annotate_hrlu.py), for example `r".\recordings\session_YYYY-MM-DD_HH-MM-SS"` if the session is inside the repository. The script reads `mask/` by default. For alignment of the full rendered silhouette, change `MSK_DIR` to point at `mask_full/`.
3. Start the annotator. You can pass a frame ID as the first argument to start partway through a session.

```powershell
.\.venv\Scripts\python.exe .\annotate_hrlu.py
```

| Session item | Contents |
| --- | --- |
| `rgb/frame_*.png` | Camera frames at 256 × 256 |
| `mask/frame_*.png` | Estimated occluded regions |
| `mask_full/frame_*.png` | Full rendered object silhouettes |
| `mask_vis/frame_*.png` | Composites with estimated occluded pixels in red and visible rendered pixels in green |
| `meta.csv` | `frame_id`, `t_glfw` in seconds, occluded-to-silhouette area `ratio`, tracker-estimated `isOccluded`, and pyramid `level` |

Click the mask reference points first and then the corresponding ground-truth points in the camera image. The order is **H** (top), **R** (right), **L** (left), **U** (bottom). The script saves when all eight points are entered and opens the next frame. Use `U` to undo, `R` to reset a frame, `N` and `P` to navigate, and `Q` to finish.

The session gains three CSV files:

- `annotations.csv` contains the point coordinates and mean pixel error for each labeled frame.
- `per_frame_errors.csv` contains the frame metadata and the mean Euclidean distance between the four mask points and their matching reference points.
- `metrics_summary.csv` contains counts, peak and mean image-space errors, and area under the error curve for labeled frames and for the subset the tracker marked as occluded. The code uses timestamps when at least two are available and otherwise sums the errors.

Interpret these metrics as 2D image alignment at the recording resolution. Use independent pose ground truth to measure 3D translation or rotation error, and independent occlusion labels to measure performance on ground-truth occlusion events.
