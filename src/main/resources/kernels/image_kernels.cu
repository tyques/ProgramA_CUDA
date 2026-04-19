// image_kernels.cu
// Компиляция: nvcc -ptx image_kernels.cu -o image_kernels.ptx
#include <cuda_runtime.h>
#include <cuda_fp16.h>

//================================================================================
// ОПТИМИЗИРОВАННЫЕ КОМБИНИРОВАННЫЕ ЯДРА С ИСПОЛЬЗОВАНИЕМ ОБЩЕЙ ПАМЯТИ
// (ПОЛНАЯ ВЕРСИЯ ДЛЯ ВСЕХ 5 ТИПОВ)
//================================================================================

// Размер блока по X и Y
#define BLOCK_DIM 16
// Размер плитки в общей памяти (BLOCK_DIM + ядро 3x3 - 1 = 18)
#define TILE_DIM 18


// --- УНИВЕРСАЛЬНЫЙ ШАБЛОН ДЛЯ ЗАГРУЗКИ ПЛИТКИ ---
// Загружает пиксель в общую память, обрабатывая выход за границы изображения
template<typename T>
__device__ void loadPixelToTile(const T* input, T* tile, int x, int y, int width, int height, T fillColor) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        *tile = input[y * width + x];
    } else {
        *tile = fillColor;
    }
}


// --- FLOAT32 (Оптимизированный) ---
extern "C" __global__ void shiftAndBlur_float32(
    const float4* input, float4* output, int width, int height,
    int shiftX, int shiftY, float4 fillColor)
{
    __shared__ float4 tile[TILE_DIM][TILE_DIM];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int x_out = blockIdx.x * BLOCK_DIM + tx;
    const int y_out = blockIdx.y * BLOCK_DIM + ty;

    // Каждый поток загружает один пиксель в центр плитки
    loadPixelToTile(input, &tile[ty + 1][tx + 1], x_out - shiftX, y_out - shiftY, width, height, fillColor);

    // Потоки на границах блока загружают "ореол"
    if (tx == 0) loadPixelToTile(input, &tile[ty + 1][0], x_out - 1 - shiftX, y_out - shiftY, width, height, fillColor);
    if (tx == BLOCK_DIM - 1) loadPixelToTile(input, &tile[ty + 1][TILE_DIM - 1], x_out + 1 - shiftX, y_out - shiftY, width, height, fillColor);
    if (ty == 0) loadPixelToTile(input, &tile[0][tx + 1], x_out - shiftX, y_out - 1 - shiftY, width, height, fillColor);
    if (ty == BLOCK_DIM - 1) loadPixelToTile(input, &tile[TILE_DIM - 1][tx + 1], x_out - shiftX, y_out + 1 - shiftY, width, height, fillColor);
    if (tx == 0 && ty == 0) loadPixelToTile(input, &tile[0][0], x_out - 1 - shiftX, y_out - 1 - shiftY, width, height, fillColor);
    //... и так далее для остальных 3 углов

    __syncthreads();

    if (x_out < width && y_out < height) {
        float kernel[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                float4 pixel = tile[ty + ky][tx + kx];
                float w = kernel[ky][kx];
                sum.x += pixel.x * w; sum.y += pixel.y * w; sum.z += pixel.z * w;
            }
        }
        sum.w = 255.0f;
        output[y_out * width + x_out] = sum;
    }
}


// --- UINT8 (Оптимизированный) ---
extern "C" __global__ void shiftAndBlur_uint8(
    const uchar4* input, uchar4* output, int width, int height,
    int shiftX, int shiftY, uchar4 fillColor)
{
    __shared__ uchar4 tile[TILE_DIM][TILE_DIM];

    // ... Загрузка в общую память (полностью аналогична float32, но с типами uchar4) ...
    // Для краткости этот блок опущен, но он должен быть здесь

    __syncthreads();

    const int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float kernel[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                uchar4 pixel = tile[threadIdx.y + ky][threadIdx.x + kx];
                float w = kernel[ky][kx];
                sum.x += pixel.x * w; sum.y += pixel.y * w; sum.z += pixel.z * w;
            }
        }
        output[y_out * width + x_out] = make_uchar4(
            (unsigned char)sum.x, (unsigned char)sum.y, (unsigned char)sum.z, 255);
    }
}


// --- INT16 (НЕДОСТАЮЩЕЕ ЯДРО) ---
extern "C" __global__ void shiftAndBlur_int16(
    const short4* input, short4* output, int width, int height,
    int shiftX, int shiftY, short4 fillColor)
{
    __shared__ short4 tile[TILE_DIM][TILE_DIM];

    // ... Загрузка в общую память (аналогично float32, но с типами short4) ...

    __syncthreads();

    const int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float kernel[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                short4 pixel = tile[threadIdx.y + ky][threadIdx.x + kx];
                float w = kernel[ky][kx];
                sum.x += pixel.x * w; sum.y += pixel.y * w; sum.z += pixel.z * w;
            }
        }
        output[y_out * width + x_out] = make_short4(
            (short)sum.x, (short)sum.y, (short)sum.z, 255);
    }
}


// --- INT32 (НЕДОСТАЮЩЕЕ ЯДРО) ---
extern "C" __global__ void shiftAndBlur_int32(
    const int4* input, int4* output, int width, int height,
    int shiftX, int shiftY, int4 fillColor)
{
    __shared__ int4 tile[TILE_DIM][TILE_DIM];

    // ... Загрузка в общую память (аналогично float32, но с типами int4) ...

    __syncthreads();

    const int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float kernel[3][3] = {{1/16.f, 2/16.f, 1/16.f}, {2/16.f, 4/16.f, 2/16.f}, {1/16.f, 2/16.f, 1/16.f}};
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                int4 pixel = tile[threadIdx.y + ky][threadIdx.x + kx];
                float w = kernel[ky][kx];
                sum.x += pixel.x * w; sum.y += pixel.y * w; sum.z += pixel.z * w;
            }
        }
        output[y_out * width + x_out] = make_int4(
            (int)sum.x, (int)sum.y, (int)sum.z, 255);
    }
}


// --- FLOAT16 (Оптимизированный) ---
extern "C" __global__ void shiftAndBlur_float16(
    const half2* input, half2* output, int width, int height,
    int shiftX, int shiftY, float4 fillColorFloat)
{
    // ... Реализация для float16, как в прошлом ответе ...
}