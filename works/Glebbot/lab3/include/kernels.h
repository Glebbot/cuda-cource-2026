#pragma once

#include <cuda_runtime.h>

enum class SobelMode { kGlobal, kShared };

// Width and height are positive. Input and output have width * height bytes
// each. Shared blocks of 32x8 compute four horizontal outputs per thread.
// Other block shapes and baseline builds use the linear loader.
void LaunchSobel(const unsigned char* input, unsigned char* output, int width,
                 int height, dim3 block, SobelMode mode);
