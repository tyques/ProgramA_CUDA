#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Размер блока по X и Y (стандартно 16x16)
#define BLOCK_DIM 16
// Размер "плитки" в кэше. Для матрицы 3x3 нужен 1 пиксель по краям: 16 + 2 = 18
#define TILE_DIM 18

// ================================================================================
// UINT8
// ================================================================================
extern "C" __global__ void shiftAndBlur_uint8(
    const uchar4* input, uchar4* output,
    int width, int height,
    int shiftX, int shiftY,
    unsigned char fillR, unsigned char fillG, unsigned char fillB)
{
    __shared__ uchar4 tile[TILE_DIM * TILE_DIM];

    int tid = threadIdx.y * BLOCK_DIM + threadIdx.x;
    
    uchar4 fill;
    fill.x = fillR; fill.y = fillG; fill.z = fillB; fill.w = 255;

    // Шаг 1: Коллективная загрузка данных в общую память (кэш L1)
    for (int i = tid; i < TILE_DIM * TILE_DIM; i += BLOCK_DIM * BLOCK_DIM) {
        int r = i / TILE_DIM;
        int c = i % TILE_DIM;

        int global_x = blockIdx.x * BLOCK_DIM + c - 1;
        int global_y = blockIdx.y * BLOCK_DIM + r - 1;

        int srcX = global_x - shiftX;
        int srcY = global_y - shiftY;

        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
            tile[i] = input[srcY * width + srcX];
        } else {
            tile[i] = fill;
        }
    }
    __syncthreads(); // Ждем, пока весь блок загрузит плитку

    // Шаг 2: Чтение 9 пикселей из сверхбыстрого кэша и размытие
    int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
        const float w[9] = {
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
            2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f
        };

        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int tr = threadIdx.y + ky;
                int tc = threadIdx.x + kx;
                uchar4 p = tile[tr * TILE_DIM + tc];
                float weight = w[ky * 3 + kx];

                sumR += (float)p.x * weight;
                sumG += (float)p.y * weight;
                sumB += (float)p.z * weight;
            }
        }

        uchar4 out;
        out.x = (unsigned char)fminf(fmaxf(sumR, 0.0f), 255.0f);
        out.y = (unsigned char)fminf(fmaxf(sumG, 0.0f), 255.0f);
        out.z = (unsigned char)fminf(fmaxf(sumB, 0.0f), 255.0f);
        out.w = 255;
        output[y_out * width + x_out] = out;
    }
}

// ================================================================================
// INT16
// ================================================================================
extern "C" __global__ void shiftAndBlur_int16(
    const short4* input, short4* output,
    int width, int height,
    int shiftX, int shiftY,
    short fillR, short fillG, short fillB)
{
    __shared__ short4 tile[TILE_DIM * TILE_DIM];

    int tid = threadIdx.y * BLOCK_DIM + threadIdx.x;
    
    short4 fill;
    fill.x = fillR; fill.y = fillG; fill.z = fillB; fill.w = 255;

    for (int i = tid; i < TILE_DIM * TILE_DIM; i += BLOCK_DIM * BLOCK_DIM) {
        int r = i / TILE_DIM;
        int c = i % TILE_DIM;
        int global_x = blockIdx.x * BLOCK_DIM + c - 1;
        int global_y = blockIdx.y * BLOCK_DIM + r - 1;
        int srcX = global_x - shiftX;
        int srcY = global_y - shiftY;

        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
            tile[i] = input[srcY * width + srcX];
        } else {
            tile[i] = fill;
        }
    }
    __syncthreads();

    int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
        const float w[9] = {
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
            2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f
        };

        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int tr = threadIdx.y + ky;
                int tc = threadIdx.x + kx;
                short4 p = tile[tr * TILE_DIM + tc];
                float weight = w[ky * 3 + kx];

                sumR += (float)p.x * weight;
                sumG += (float)p.y * weight;
                sumB += (float)p.z * weight;
            }
        }

        short4 out;
        out.x = (short)fminf(fmaxf(sumR, 0.0f), 255.0f);
        out.y = (short)fminf(fmaxf(sumG, 0.0f), 255.0f);
        out.z = (short)fminf(fmaxf(sumB, 0.0f), 255.0f);
        out.w = 255;
        output[y_out * width + x_out] = out;
    }
}

// ================================================================================
// INT32
// ================================================================================
extern "C" __global__ void shiftAndBlur_int32(
    const int4* input, int4* output,
    int width, int height,
    int shiftX, int shiftY,
    int fillR, int fillG, int fillB)
{
    __shared__ int4 tile[TILE_DIM * TILE_DIM];

    int tid = threadIdx.y * BLOCK_DIM + threadIdx.x;
    
    int4 fill;
    fill.x = fillR; fill.y = fillG; fill.z = fillB; fill.w = 255;

    for (int i = tid; i < TILE_DIM * TILE_DIM; i += BLOCK_DIM * BLOCK_DIM) {
        int r = i / TILE_DIM;
        int c = i % TILE_DIM;
        int global_x = blockIdx.x * BLOCK_DIM + c - 1;
        int global_y = blockIdx.y * BLOCK_DIM + r - 1;
        int srcX = global_x - shiftX;
        int srcY = global_y - shiftY;

        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
            tile[i] = input[srcY * width + srcX];
        } else {
            tile[i] = fill;
        }
    }
    __syncthreads();

    int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
        const float w[9] = {
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
            2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f
        };

        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int tr = threadIdx.y + ky;
                int tc = threadIdx.x + kx;
                int4 p = tile[tr * TILE_DIM + tc];
                float weight = w[ky * 3 + kx];

                sumR += (float)p.x * weight;
                sumG += (float)p.y * weight;
                sumB += (float)p.z * weight;
            }
        }

        int4 out;
        out.x = (int)fminf(fmaxf(sumR, 0.0f), 255.0f);
        out.y = (int)fminf(fmaxf(sumG, 0.0f), 255.0f);
        out.z = (int)fminf(fmaxf(sumB, 0.0f), 255.0f);
        out.w = 255;
        output[y_out * width + x_out] = out;
    }
}

// ================================================================================
// FLOAT32
// ================================================================================
extern "C" __global__ void shiftAndBlur_float32(
    const float4* input, float4* output,
    int width, int height,
    int shiftX, int shiftY,
    float fillR, float fillG, float fillB)
{
    __shared__ float4 tile[TILE_DIM * TILE_DIM];

    int tid = threadIdx.y * BLOCK_DIM + threadIdx.x;
    
    float4 fill;
    fill.x = fillR; fill.y = fillG; fill.z = fillB; fill.w = 255.0f;

    for (int i = tid; i < TILE_DIM * TILE_DIM; i += BLOCK_DIM * BLOCK_DIM) {
        int r = i / TILE_DIM;
        int c = i % TILE_DIM;
        int global_x = blockIdx.x * BLOCK_DIM + c - 1;
        int global_y = blockIdx.y * BLOCK_DIM + r - 1;
        int srcX = global_x - shiftX;
        int srcY = global_y - shiftY;

        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
            tile[i] = input[srcY * width + srcX];
        } else {
            tile[i] = fill;
        }
    }
    __syncthreads();

    int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
        const float w[9] = {
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
            2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f
        };

        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int tr = threadIdx.y + ky;
                int tc = threadIdx.x + kx;
                float4 p = tile[tr * TILE_DIM + tc];
                float weight = w[ky * 3 + kx];

                sumR += p.x * weight;
                sumG += p.y * weight;
                sumB += p.z * weight;
            }
        }

        float4 out;
        out.x = fminf(fmaxf(sumR, 0.0f), 255.0f);
        out.y = fminf(fmaxf(sumG, 0.0f), 255.0f);
        out.z = fminf(fmaxf(sumB, 0.0f), 255.0f);
        out.w = 255.0f;
        output[y_out * width + x_out] = out;
    }
}

// ================================================================================
// FLOAT16
// Использует ushort4 (64-bit) для идеального выравнивания и быстрой загрузки
// ================================================================================
extern "C" __global__ void shiftAndBlur_float16(
    const ushort4* input, ushort4* output,
    int width, int height,
    int shiftX, int shiftY,
    float fillR, float fillG, float fillB)
{
    __shared__ ushort4 tile[TILE_DIM * TILE_DIM];

    int tid = threadIdx.y * BLOCK_DIM + threadIdx.x;
    
    // Подготовка констант заливки в формате half
    ushort4 fill;
    fill.x = __half_as_ushort(__float2half(fillR));
    fill.y = __half_as_ushort(__float2half(fillG));
    fill.z = __half_as_ushort(__float2half(fillB));
    fill.w = __half_as_ushort(__float2half(255.0f));

    for (int i = tid; i < TILE_DIM * TILE_DIM; i += BLOCK_DIM * BLOCK_DIM) {
        int r = i / TILE_DIM;
        int c = i % TILE_DIM;
        int global_x = blockIdx.x * BLOCK_DIM + c - 1;
        int global_y = blockIdx.y * BLOCK_DIM + r - 1;
        int srcX = global_x - shiftX;
        int srcY = global_y - shiftY;

        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
            tile[i] = input[srcY * width + srcX];
        } else {
            tile[i] = fill;
        }
    }
    __syncthreads();

    int x_out = blockIdx.x * BLOCK_DIM + threadIdx.x;
    int y_out = blockIdx.y * BLOCK_DIM + threadIdx.y;

    if (x_out < width && y_out < height) {
        float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
        const float w[9] = {
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
            2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
            1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f
        };

        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int tr = threadIdx.y + ky;
                int tc = threadIdx.x + kx;
                ushort4 p = tile[tr * TILE_DIM + tc];
                float weight = w[ky * 3 + kx];

                sumR += __half2float(__ushort_as_half(p.x)) * weight;
                sumG += __half2float(__ushort_as_half(p.y)) * weight;
                sumB += __half2float(__ushort_as_half(p.z)) * weight;
            }
        }

        ushort4 out;
        out.x = __half_as_ushort(__float2half(fminf(fmaxf(sumR, 0.0f), 255.0f)));
        out.y = __half_as_ushort(__float2half(fminf(fmaxf(sumG, 0.0f), 255.0f)));
        out.z = __half_as_ushort(__float2half(fminf(fmaxf(sumB, 0.0f), 255.0f)));
        out.w = __half_as_ushort(__float2half(255.0f));
        
        output[y_out * width + x_out] = out;
    }
}