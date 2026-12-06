#pragma once

#include <string>
#include <vector>

struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

// Return an empty string on success or an error message on failure.
std::string ReadGrayPng(const std::string& path, GrayImage& image);
std::string WriteGrayPng(const std::string& path, const GrayImage& image);
