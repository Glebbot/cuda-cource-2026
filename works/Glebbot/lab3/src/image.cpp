#include "image.h"

#include <lodepng.h>

#include <cstddef>
#include <cstdio>
#include <limits>
#include <utility>

namespace {

bool IsSupported(const LodePNGColorMode& color) {
  return color.bitdepth == 8 &&
         (color.colortype == LCT_GREY || color.colortype == LCT_RGB);
}

std::vector<unsigned char> ToGray(const std::vector<unsigned char>& rgb) {
  std::vector<unsigned char> gray(rgb.size() / 3);
  for (std::size_t i = 0; i < gray.size(); ++i) {
    const int scaled =
        299 * rgb[3 * i] + 587 * rgb[3 * i + 1] + 114 * rgb[3 * i + 2];
    gray[i] = static_cast<unsigned char>((scaled + 500) / 1000);
  }
  return gray;
}

std::string SaveBytes(const std::string& path,
                      const std::vector<unsigned char>& bytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return "could not open output file";
  }
  const auto written = std::fwrite(bytes.data(), 1, bytes.size(), file);
  const int closed = std::fclose(file);
  if (written != bytes.size() || closed != 0) {
    return "could not write output file";
  }
  return {};
}

}  // namespace

std::string ReadGrayPng(const std::string& path, GrayImage& image) {
  std::vector<unsigned char> bytes;
  unsigned status = lodepng::load_file(bytes, path);
  if (status != 0) {
    return lodepng_error_text(status);
  }

  unsigned width = 0;
  unsigned height = 0;
  lodepng::State state;
  status = lodepng_inspect(&width, &height, &state, bytes.data(), bytes.size());
  if (status != 0) {
    return lodepng_error_text(status);
  }
  if (!IsSupported(state.info_png.color)) {
    return "expected an 8-bit RGB or grayscale PNG";
  }
  constexpr auto max_side =
      static_cast<unsigned>(std::numeric_limits<int>::max());
  if (width > max_side || height > max_side) {
    return "PNG dimensions exceed supported range";
  }

  state.decoder.color_convert = 0;
  std::vector<unsigned char> pixels;
  status = lodepng::decode(pixels, width, height, state, bytes);
  if (status != 0) {
    return lodepng_error_text(status);
  }
  if (state.info_png.color.key_defined != 0) {
    return "PNG transparency is not supported";
  }

  image.width = static_cast<int>(width);
  image.height = static_cast<int>(height);
  image.pixels = state.info_png.color.colortype == LCT_RGB ? ToGray(pixels)
                                                           : std::move(pixels);
  return {};
}

std::string WriteGrayPng(const std::string& path, const GrayImage& image) {
  lodepng::State state;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.encoder.auto_convert = 0;

  std::vector<unsigned char> bytes;
  const unsigned status =
      lodepng::encode(bytes, image.pixels, static_cast<unsigned>(image.width),
                      static_cast<unsigned>(image.height), state);
  if (status != 0) {
    return lodepng_error_text(status);
  }
  return SaveBytes(path, bytes);
}
