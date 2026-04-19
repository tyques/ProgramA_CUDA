// image_kernels.cu
// Компиляция: nvcc -ptx image_kernels.cu -o image_kernels.ptx

#include <cuda_runtime.h>

// ============================================================
// Ядро 1: Сдвиг пикселей по осям X и Y
// Параметры:
//   input  - входное изображение (RGBA, 4 байта на пиксель)
//   output - выходное изображение
//   width  - ширина изображения
//   height - высота изображения
//   shiftX - сдвиг по оси X (может быть отрицательным)
//   shiftY - сдвиг по оси Y (может быть отрицательным)
//   fillR, fillG, fillB - цвет заполнения граничных пикселей
// ============================================================
extern "C" __global__ void shiftPixels(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int shiftX,
    int shiftY,
    unsigned char fillR,
    unsigned char fillG,
    unsigned char fillB)
{
    // Получаем индексы текущего потока
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Проверяем границы
    if (x >= width || y >= height) return;

    int outIdx = (y * width + x) * 4;

    // Вычисляем исходную позицию пикселя
    int srcX = x - shiftX;
    int srcY = y - shiftY;

    // Если исходная позиция за границами - заполняем граничным цветом
    if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) {
        output[outIdx + 0] = fillR;
        output[outIdx + 1] = fillG;
        output[outIdx + 2] = fillB;
        output[outIdx + 3] = 255; // Альфа-канал
    } else {
        int inIdx = (srcY * width + srcX) * 4;
        output[outIdx + 0] = input[inIdx + 0];
        output[outIdx + 1] = input[inIdx + 1];
        output[outIdx + 2] = input[inIdx + 2];
        output[outIdx + 3] = input[inIdx + 3];
    }
}

// ============================================================
// Ядро 2: Свёртка с фильтром Гауссова размытия (3x3)
// Ядро Гаусса:
//   1/16 * [1 2 1]
//           [2 4 2]
//           [1 2 1]
// Обрабатывает каждый канал RGB отдельно
// ============================================================
extern "C" __global__ void gaussianBlur(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Ядро Гаусса 3x3
    float kernel[3][3] = {
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f},
        {2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f},
        {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f}
    };

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

    // Применяем свёртку
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = x + kx;
            int ny = y + ky;

            // Граничные условия: отражение (reflect padding)
            if (nx < 0) nx = -nx;
            if (ny < 0) ny = -ny;
            if (nx >= width)  nx = 2 * width  - nx - 2;
            if (ny >= height) ny = 2 * height - ny - 2;

            int idx = (ny * width + nx) * 4;
            float w = kernel[ky + 1][kx + 1];

            sumR += input[idx + 0] * w;
            sumG += input[idx + 1] * w;
            sumB += input[idx + 2] * w;
        }
    }

    int outIdx = (y * width + x) * 4;

    // Клампирование значений [0, 255]
    output[outIdx + 0] = (unsigned char)fminf(fmaxf(sumR, 0.0f), 255.0f);
    output[outIdx + 1] = (unsigned char)fminf(fmaxf(sumG, 0.0f), 255.0f);
    output[outIdx + 2] = (unsigned char)fminf(fmaxf(sumB, 0.0f), 255.0f);
    output[outIdx + 3] = input[outIdx + 3]; // Сохраняем альфа-канал
}

// ============================================================
// Ядро 3: Комбинированное - сдвиг + размытие за один проход
// Используется как оптимизация для уменьшения передачи данных
// ============================================================
extern "C" __global__ void shiftAndBlur(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int shiftX,
    int shiftY,
    unsigned char fillR,
    unsigned char fillG,
    unsigned char fillB)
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
            int nx = x + kx;
            int ny = y + ky;

            if (nx < 0) nx = 0;
            if (ny < 0) ny = 0;
            if (nx >= width)  nx = width  - 1;
            if (ny >= height) ny = height - 1;

            // Применяем сдвиг к позиции источника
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
