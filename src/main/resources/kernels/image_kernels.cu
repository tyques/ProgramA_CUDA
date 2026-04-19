// ============================================================
// Комбинированные ядра shiftAndBlur для всех типов данных
// Используются когда не хватает памяти на 3 буфера
// ============================================================

// --- UINT8 ---
extern "C" __global__ void shiftAndBlur_uint8(
    const unsigned char* input,
    unsigned char* output,
    int width, int height,
    int shiftX, int shiftY,
    unsigned char fillR, unsigned char fillG, unsigned char fillB)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), width - 1);
            int ny = min(max(y + ky, 0), height - 1);

            int srcX = nx - shiftX;
            int srcY = ny - shiftY;
            float w = kernel[ky + 1][kx + 1];

            if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) {
                sumR += fillR * w;
                sumG += fillG * w;
                sumB += fillB * w;
            } else {
                int idx = (srcY * width + srcX) * 4;
                sumR += input[idx + 0] * w;
                sumG += input[idx + 1] * w;
                sumB += input[idx + 2] * w;
            }
        }
    }

    int outIdx = (y * width + x) * 4;
    output[outIdx + 0] = (unsigned char)fminf(fmaxf(sumR, 0.0f), 255.0f);
    output[outIdx + 1] = (unsigned char)fminf(fmaxf(sumG, 0.0f), 255.0f);
    output[outIdx + 2] = (unsigned char)fminf(fmaxf(sumB, 0.0f), 255.0f);
    output[outIdx + 3] = 255;
}

// --- INT16 ---
extern "C" __global__ void shiftAndBlur_int16(
    const short* input, short* output,
    int width, int height,
    int shiftX, int shiftY,
    short fillR, short fillG, short fillB)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), width - 1);
            int ny = min(max(y + ky, 0), height - 1);
            int srcX = nx - shiftX;
            int srcY = ny - shiftY;
            float w = kernel[ky + 1][kx + 1];

            if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) {
                sumR += fillR * w; sumG += fillG * w; sumB += fillB * w;
            } else {
                int idx = (srcY * width + srcX) * 4;
                sumR += (float)input[idx+0] * w;
                sumG += (float)input[idx+1] * w;
                sumB += (float)input[idx+2] * w;
            }
        }
    }

    int outIdx = (y * width + x) * 4;
    output[outIdx+0] = (short)fminf(fmaxf(sumR, 0.0f), 255.0f);
    output[outIdx+1] = (short)fminf(fmaxf(sumG, 0.0f), 255.0f);
    output[outIdx+2] = (short)fminf(fmaxf(sumB, 0.0f), 255.0f);
    output[outIdx+3] = 255;
}

// --- INT32 ---
extern "C" __global__ void shiftAndBlur_int32(
    const int* input, int* output,
    int width, int height,
    int shiftX, int shiftY,
    int fillR, int fillG, int fillB)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), width - 1);
            int ny = min(max(y + ky, 0), height - 1);
            int srcX = nx - shiftX;
            int srcY = ny - shiftY;
            float w = kernel[ky + 1][kx + 1];

            if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) {
                sumR += fillR * w; sumG += fillG * w; sumB += fillB * w;
            } else {
                int idx = (srcY * width + srcX) * 4;
                sumR += (float)input[idx+0] * w;
                sumG += (float)input[idx+1] * w;
                sumB += (float)input[idx+2] * w;
            }
        }
    }

    int outIdx = (y * width + x) * 4;
    output[outIdx+0] = (int)fminf(fmaxf(sumR, 0.0f), 255.0f);
    output[outIdx+1] = (int)fminf(fmaxf(sumG, 0.0f), 255.0f);
    output[outIdx+2] = (int)fminf(fmaxf(sumB, 0.0f), 255.0f);
    output[outIdx+3] = 255;
}

// --- FLOAT32 ---
extern "C" __global__ void shiftAndBlur_float32(
    const float* input, float* output,
    int width, int height,
    int shiftX, int shiftY,
    float fillR, float fillG, float fillB)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), width - 1);
            int ny = min(max(y + ky, 0), height - 1);
            int srcX = nx - shiftX;
            int srcY = ny - shiftY;
            float w = kernel[ky + 1][kx + 1];

            if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) {
                sumR += fillR * w; sumG += fillG * w; sumB += fillB * w;
            } else {
                int idx = (srcY * width + srcX) * 4;
                sumR += input[idx+0] * w;
                sumG += input[idx+1] * w;
                sumB += input[idx+2] * w;
            }
        }
    }

    int outIdx = (y * width + x) * 4;
    output[outIdx+0] = fminf(fmaxf(sumR, 0.0f), 255.0f);
    output[outIdx+1] = fminf(fmaxf(sumG, 0.0f), 255.0f);
    output[outIdx+2] = fminf(fmaxf(sumB, 0.0f), 255.0f);
    output[outIdx+3] = 255.0f;
}

// --- FLOAT16 ---
extern "C" __global__ void shiftAndBlur_float16(
    const half* input, half* output,
    int width, int height,
    int shiftX, int shiftY,
    float fillR, float fillG, float fillB)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), width - 1);
            int ny = min(max(y + ky, 0), height - 1);
            int srcX = nx - shiftX;
            int srcY = ny - shiftY;
            float w = kernel[ky + 1][kx + 1];

            if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) {
                sumR += fillR * w; sumG += fillG * w; sumB += fillB * w;
            } else {
                int idx = (srcY * width + srcX) * 4;
                sumR += __half2float(input[idx+0]) * w;
                sumG += __half2float(input[idx+1]) * w;
                sumB += __half2float(input[idx+2]) * w;
            }
        }
    }

    int outIdx = (y * width + x) * 4;
    output[outIdx+0] = __float2half(fminf(fmaxf(sumR, 0.0f), 255.0f));
    output[outIdx+1] = __float2half(fminf(fmaxf(sumG, 0.0f), 255.0f));
    output[outIdx+2] = __float2half(fminf(fmaxf(sumB, 0.0f), 255.0f));
    output[outIdx+3] = __float2half(255.0f);
}