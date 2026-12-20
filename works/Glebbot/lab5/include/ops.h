#ifndef WORKS_GLEBBOT_LAB5_INCLUDE_OPS_H_
#define WORKS_GLEBBOT_LAB5_INCLUDE_OPS_H_

// All pointers are device pointers; matrices are contiguous and row-major.
// Output buffers must not overlap other buffers. Calls enqueue work on the
// default stream. Empty batches are no-ops.
// LayerNorm uses per-row population variance with epsilon 1e-5. Gamma and
// beta have cols entries; normalized caches xhat and inverse_std caches one
// reciprocal standard deviation per row.
void LayerNormForward(const float* x, const float* gamma, const float* beta,
                      float* y, float* normalized, float* inverse_std, int rows,
                      int cols);

// Overwrites dx and the two column gradients; parameter gradients sum over
// rows. Pass the normalized and inverse_std caches from LayerNormForward.
void LayerNormBackward(const float* dy, const float* normalized,
                       const float* inverse_std, const float* gamma, float* dx,
                       float* dgamma, float* dbeta, int rows, int cols);

// Logits have 100 columns and labels must be in [0, 100). Writes one loss per
// row and, unless dlogits is nullptr, the gradient of the mean of those losses.
void CrossEntropy(const float* logits, const int* labels, float* losses,
                  float* dlogits, int rows);

#endif  // WORKS_GLEBBOT_LAB5_INCLUDE_OPS_H_
