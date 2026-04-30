/**
 * CUDA Image Processing Pipeline
 * Uses CUDA NPP library to apply grayscale conversion and Gaussian blur
 * to a batch of images (PNG/JPG) using GPU acceleration.
 *
 * Follows Google C++ Style Guide.
 */

#include <cuda_runtime.h>
#include <npp.h>
#include <nppi.h>
#include <nppi_filtering_functions.h>
#include <nppi_color_conversion.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <cstring>
#include <stdexcept>
#include <chrono>

// Third-party single-header image I/O
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
      std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__              \
                << " – " << cudaGetErrorString(_e) << "\n";                  \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

#define NPP_CHECK(call)                                                       \
  do {                                                                        \
    NppStatus _s = (call);                                                    \
    if (_s != NPP_SUCCESS) {                                                  \
      std::cerr << "NPP error " << __FILE__ << ":" << __LINE__               \
                << " code=" << static_cast<int>(_s) << "\n";                 \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

// ---------------------------------------------------------------------------
// CLI argument struct
// ---------------------------------------------------------------------------

struct Config {
  std::string input_dir;
  std::string output_dir;
  bool        grayscale   = true;
  bool        blur        = true;
  int         blur_radius = 5;   // must be odd, 3-11
  bool        verbose     = false;
};

void PrintUsage(const char* program_name) {
  std::cout
    << "Usage: " << program_name << " [options]\n"
    << "Options:\n"
    << "  --input  <dir>    Directory containing input images (default: ./images)\n"
    << "  --output <dir>    Directory for processed images    (default: ./output)\n"
    << "  --no-gray         Skip grayscale conversion\n"
    << "  --no-blur         Skip Gaussian blur\n"
    << "  --blur-radius <n> Gaussian kernel radius, odd 3-11  (default: 5)\n"
    << "  --verbose         Print per-image timing\n"
    << "  --help            Show this help message\n";
}

Config ParseArgs(int argc, char** argv) {
  Config cfg;
  cfg.input_dir  = "images";
  cfg.output_dir = "output";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else if (arg == "--input" && i + 1 < argc) {
      cfg.input_dir = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      cfg.output_dir = argv[++i];
    } else if (arg == "--no-gray") {
      cfg.grayscale = false;
    } else if (arg == "--no-blur") {
      cfg.blur = false;
    } else if (arg == "--blur-radius" && i + 1 < argc) {
      cfg.blur_radius = std::stoi(argv[++i]);
      if (cfg.blur_radius % 2 == 0 || cfg.blur_radius < 3 || cfg.blur_radius > 11) {
        std::cerr << "blur-radius must be odd and in [3, 11]\n";
        std::exit(EXIT_FAILURE);
      }
    } else if (arg == "--verbose") {
      cfg.verbose = true;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      std::exit(EXIT_FAILURE);
    }
  }
  return cfg;
}

// ---------------------------------------------------------------------------
// GPU image processing
// ---------------------------------------------------------------------------

/**
 * Converts an RGB image on device to grayscale using NPP.
 * Returns a newly allocated single-channel device buffer (caller frees).
 */
Npp8u* GpuRgbToGray(const Npp8u* d_rgb, int width, int height, int rgb_step,
                     int* gray_step_out) {
  NppiSize roi = {width, height};
  int gray_step = width;  // one byte per pixel, width bytes per row
  Npp8u* d_gray = nullptr;
  CUDA_CHECK(cudaMalloc(&d_gray, static_cast<size_t>(height) * gray_step));

  const Npp8u* src_arr[1] = {d_rgb};
  NPP_CHECK(nppiRGBToGray_8u_C3C1R(d_rgb, rgb_step, d_gray, gray_step, roi));

  *gray_step_out = gray_step;
  return d_gray;
}

/**
 * Applies a Gaussian blur (box approximation via NPP filter) to an 8-bit
 * single-channel image. Returns a newly allocated device buffer (caller frees).
 */
Npp8u* GpuGaussianBlur(const Npp8u* d_src, int width, int height, int step,
                        int radius) {
  NppiSize roi      = {width, height};
  NppiSize kernel   = {radius, radius};
  NppiPoint anchor  = {radius / 2, radius / 2};

  Npp8u* d_dst = nullptr;
  CUDA_CHECK(cudaMalloc(&d_dst, static_cast<size_t>(height) * step));

  NPP_CHECK(nppiFilterGauss_8u_C1R(d_src, step, d_dst, step, roi,
                                    NPP_MASK_SIZE_5_X_5));
  return d_dst;
}

// ---------------------------------------------------------------------------
// Process a single image file
// ---------------------------------------------------------------------------

bool ProcessImage(const fs::path& input_path, const fs::path& output_path,
                  const Config& cfg) {
  // --- Load from disk ---
  int width = 0, height = 0, channels = 0;
  unsigned char* h_img = stbi_load(input_path.c_str(), &width, &height,
                                   &channels, 3 /*force RGB*/);
  if (!h_img) {
    std::cerr << "  [WARN] Cannot read: " << input_path << "\n";
    return false;
  }

  size_t rgb_bytes = static_cast<size_t>(width) * height * 3;
  int    rgb_step  = width * 3;

  // --- Upload to GPU ---
  Npp8u* d_rgb = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rgb, rgb_bytes));
  CUDA_CHECK(cudaMemcpy(d_rgb, h_img, rgb_bytes, cudaMemcpyHostToDevice));
  stbi_image_free(h_img);

  Npp8u* d_result     = nullptr;
  int    result_step  = 0;
  int    result_chans = 1;

  // --- Grayscale ---
  if (cfg.grayscale) {
    int gray_step = 0;
    Npp8u* d_gray = GpuRgbToGray(d_rgb, width, height, rgb_step, &gray_step);
    cudaFree(d_rgb);
    d_rgb        = nullptr;
    d_result     = d_gray;
    result_step  = gray_step;
    result_chans = 1;
  } else {
    d_result     = d_rgb;
    result_step  = rgb_step;
    result_chans = 3;
    d_rgb        = nullptr;  // ownership transferred
  }

  // --- Blur ---
  if (cfg.blur && result_chans == 1) {
    Npp8u* d_blurred = GpuGaussianBlur(d_result, width, height,
                                        result_step, cfg.blur_radius);
    cudaFree(d_result);
    d_result = d_blurred;
  }

  // --- Download from GPU ---
  size_t out_bytes = static_cast<size_t>(height) * result_step;
  std::vector<unsigned char> h_out(out_bytes);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_result, out_bytes,
                        cudaMemcpyDeviceToHost));
  cudaFree(d_result);

  // --- Save to disk ---
  std::string out_str = output_path.string();
  int ok = stbi_write_png(out_str.c_str(), width, height, result_chans,
                           h_out.data(), result_step);
  if (!ok) {
    std::cerr << "  [WARN] Cannot write: " << output_path << "\n";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
  Config cfg = ParseArgs(argc, argv);

  // Print device info
  int device_id = 0;
  CUDA_CHECK(cudaGetDevice(&device_id));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
  std::cout << "GPU: " << prop.name
            << "  (SM " << prop.major << "." << prop.minor << ")\n";

  // Validate input directory
  if (!fs::is_directory(cfg.input_dir)) {
    std::cerr << "Input directory not found: " << cfg.input_dir << "\n";
    return EXIT_FAILURE;
  }

  // Create output directory
  fs::create_directories(cfg.output_dir);

  // Collect image paths
  std::vector<fs::path> image_paths;
  for (const auto& entry : fs::directory_iterator(cfg.input_dir)) {
    auto ext = entry.path().extension().string();
    // Convert extension to lowercase for comparison
    for (char& c : ext) c = static_cast<char>(std::tolower(c));
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
        ext == ".bmp" || ext == ".tga") {
      image_paths.push_back(entry.path());
    }
  }

  if (image_paths.empty()) {
    std::cerr << "No supported images found in: " << cfg.input_dir << "\n";
    return EXIT_FAILURE;
  }

  std::cout << "Processing " << image_paths.size() << " image(s) "
            << "(grayscale=" << cfg.grayscale
            << ", blur=" << cfg.blur
            << ", blur_radius=" << cfg.blur_radius << ")\n";

  // Process each image
  int success_count = 0;
  auto wall_start = std::chrono::high_resolution_clock::now();

  for (const auto& path : image_paths) {
    fs::path out_name = path.stem();
    out_name += "_processed.png";
    fs::path out_path = fs::path(cfg.output_dir) / out_name;

    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = ProcessImage(path, out_path, cfg);
    auto t1 = std::chrono::high_resolution_clock::now();

    if (ok) {
      ++success_count;
      if (cfg.verbose) {
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "  OK  " << path.filename().string()
                  << " -> " << out_name.string()
                  << "  (" << ms << " ms)\n";
      } else {
        std::cout << "  OK  " << path.filename().string() << "\n";
      }
    }
  }

  auto wall_end = std::chrono::high_resolution_clock::now();
  double wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

  std::cout << "\nDone: " << success_count << "/" << image_paths.size()
            << " images processed in " << wall_ms << " ms\n";
  std::cout << "Output written to: " << cfg.output_dir << "\n";

  return (success_count > 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
