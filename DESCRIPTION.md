# CUDA NPP Image Processing Pipeline – Project Description

## Purpose

This project implements a GPU-accelerated batch image processing pipeline using
CUDA and the NVIDIA Performance Primitives (NPP) library.  The program takes a
directory of images, converts each one to grayscale and applies a Gaussian blur
on the GPU, and writes the results to an output directory.

The goal is to demonstrate practical use of GPU computing for a data-intensive
workload: processing 50+ images in a single execution, parallelizing the pixel-
level operations across thousands of CUDA cores.

---

## Algorithms / Kernels Used

### 1. RGB → Grayscale  (NPP)
`nppiRGBToGray_8u_C3C1R` computes the standard luminance-weighted sum:

    Y = 0.299·R + 0.587·G + 0.114·B

across all pixels in parallel on the GPU.  This eliminates a triple for-loop
that would otherwise run sequentially on the CPU.

### 2. Gaussian Blur  (NPP)
`nppiFilterGauss_8u_C1R` applies a separable Gaussian low-pass filter with a
configurable 3×3 to 11×11 kernel.  NPP uses optimized CUDA kernels internally,
exploiting shared memory and memory coalescing automatically.

### 3. Host↔Device Transfers
Each image is uploaded to the GPU with `cudaMemcpy` (host→device), processed,
and downloaded (device→host).  All GPU memory is managed manually via
`cudaMalloc` / `cudaFree` to give precise control over allocation timing.

---

## Lessons Learned

1. **NPP step sizes are in bytes, not pixels.**  Passing the pixel count as the
   step parameter causes silent image corruption that is hard to debug because
   the program does not crash—the output just looks scrambled.  Reading the NPP
   docs carefully was essential.

2. **Transfer overhead dominates for small images.**  For 50 × 512×512 images,
   GPU kernel execution was less than 5% of wall time; host-device copies
   accounted for the majority.  For production use, pinned (page-locked) host
   memory (`cudaMallocHost`) or asynchronous transfers with CUDA streams would
   reduce this bottleneck significantly.

3. **NPP border handling requires care.**  The Gaussian filter result is
   undefined within half-a-kernel-width of the image border.  Using the
   pre-defined `NPP_MASK_SIZE_5_X_5` enum is safer than constructing a custom
   mask, because NPP handles the border internally.

4. **C++17 `std::filesystem` simplifies directory traversal** without requiring
   extra libraries—a good match for a project that already depends on CUDA.

5. **`stb_image` vs. OpenCV:**  Using the single-header `stb_image` library
   avoids a complex OpenCV build dependency while still supporting PNG, JPEG,
   BMP, and TGA.  For a course project this trade-off is ideal.

---

## Significance / Beyond "Hello World"

- Processes **50 images** (hundreds of thousands of pixels) in a single
  execution, demonstrating real batch throughput rather than a single kernel
  call.
- Uses **two distinct NPP library calls** chained together (color conversion
  followed by spatial filtering), mirroring real image-processing pipelines.
- Provides a **fully parameterized CLI** (input dir, output dir, blur radius,
  grayscale toggle, verbose timing) that matches production tool conventions.
- Includes a **Python data generator** so the pipeline can be reproduced by
  any reviewer without a proprietary dataset.
- Follows the **Google C++ Style Guide** (naming, includes, error handling,
  macro conventions) throughout.
