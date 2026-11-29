#pragma once

#include <cuda_runtime.h>

// C (m x n) = A (m x k) * B (k x n). Все матрицы хранятся по строкам
// (row-major), указатели — на память устройства.

// Поддерживаемые размеры квадратного блока потоков и тайла.
inline constexpr int kTileSizes[] = {8, 16, 32};

// Размер по умолчанию для submission.
inline constexpr int kDefaultTile = 16;

// Наивное ядро: один поток считает один элемент C, читая A и B из global
// memory. Блок потоков — tile x tile.
void LaunchMatMulNaive(const float* a, const float* b, float* c, int m, int k,
                       int n, int tile);

// Tiled-ядро: блок tile x tile загружает тайлы A и B в shared memory и
// переиспользует их. tile — одно из kTileSizes.
void LaunchMatMulTiled(const float* a, const float* b, float* c, int m, int k,
                       int n, int tile);

// Регистры и статическая shared memory ядер (для отчёта о ресурсах).
cudaFuncAttributes MatMulNaiveAttributes();
cudaFuncAttributes MatMulTiledAttributes(int tile);
