package com.cuda.imageprocessing;

import jcuda.Pointer;
import jcuda.driver.*;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;

import static jcuda.driver.JCudaDriver.*;

/**
 * Процессор изображений на базе CUDA.
 * Реализует:
 * 1. Сдвиг пикселей по осям X и Y с заливкой граничных пикселей
 * 2. Гауссово размытие через свёртку
 * <p>
 * Использует JCuda для взаимодействия с CUDA API из Java.
 */
public class CudaImageProcessor {

    // Константы для блока потоков GPU
    private static final int BLOCK_SIZE_X = 16;
    private static final int BLOCK_SIZE_Y = 16;

    // Цвет заливки граничных пикселей: RGB(187, 38, 73)
    private static final int FILL_R = 187;
    private static final int FILL_G = 38;
    private static final int FILL_B = 73;

    // CUDA объекты
    private CUcontext context;
    private CUmodule module;
    private CUfunction shiftKernel;
    private CUfunction blurKernel;
    private boolean initialized = false;

    /**
     * Инициализация CUDA контекста и загрузка PTX модуля.
     * PTX файл должен быть скомпилирован из .cu файла.
     *
     * @param ptxFilePath путь к скомпилированному PTX файлу
     * @throws Exception если инициализация CUDA не удалась
     */
    public void initialize(String ptxFilePath) throws Exception {
        System.out.println("Инициализация CUDA...");

        // Включаем исключения вместо проверки кодов возврата
        JCudaDriver.setExceptionsEnabled(true);

        // Инициализируем CUDA Driver API
        cuInit(0);

        // Получаем устройство (используем первое доступное GPU)
        CUdevice device = new CUdevice();
        cuDeviceGet(device, 0);

        // Выводим информацию об устройстве
        printDeviceInfo(device);

        // Создаём CUDA контекст
        context = new CUcontext();
        cuCtxCreate(context, 0, device);

        // Загружаем PTX модуль
        module = new CUmodule();

        // Если PTX файл не существует - компилируем из исходников
        if (!new File(ptxFilePath).exists()) {
            System.out.println("PTX файл не найден, компилируем из исходников...");
            compileCudaKernel(ptxFilePath);
        }

        cuModuleLoad(module, ptxFilePath);

        // Получаем ссылки на ядра
        shiftKernel = new CUfunction();
        cuModuleGetFunction(shiftKernel, module, "shiftPixels");

        blurKernel = new CUfunction();
        cuModuleGetFunction(blurKernel, module, "gaussianBlur");

        initialized = true;
        System.out.println("CUDA успешно инициализирован.");
    }

    /**
     * Основной метод обработки изображения:
     * 1. Сдвиг пикселей на (shiftX, shiftY)
     * 2. Гауссово размытие
     *
     * @param image  исходное изображение
     * @param shiftX сдвиг по оси X (положительный - вправо, отрицательный - влево)
     * @param shiftY сдвиг по оси Y (положительный - вниз, отрицательный - вверх)
     * @return обработанное изображение
     * @throws Exception если обработка не удалась
     */
    public BufferedImage processImage(BufferedImage image, int shiftX, int shiftY)
            throws Exception {
        if (!initialized) {
            throw new IllegalStateException("CUDA не инициализирован. Вызовите initialize() сначала.");
        }

        int width = image.getWidth();
        int height = image.getHeight();
        long pixelCount = (long) width * height;
        long bufferSize = pixelCount * 4; // 4 байта на пиксель (RGBA)

        System.out.printf("Обработка изображения %dx%d (%.2f МБ данных)%n",
                width, height, bufferSize / (1024.0 * 1024.0));

        // Конвертируем изображение в байтовый массив
        byte[] hostInput = ImageUtils.imageToRGBABytes(image);
        byte[] hostOutput = new byte[(int) bufferSize];

        // =====================================================================
        // Этап 1: Выделение памяти на GPU
        // =====================================================================
        CUdeviceptr deviceInput = new CUdeviceptr();
        CUdeviceptr deviceTemp = new CUdeviceptr();
        CUdeviceptr deviceOutput = new CUdeviceptr();

        cuMemAlloc(deviceInput, bufferSize);
        cuMemAlloc(deviceTemp, bufferSize);
        cuMemAlloc(deviceOutput, bufferSize);

        try {
            // =====================================================================
            // Этап 2: Копируем данные с хоста на GPU (Host -> Device)
            // =====================================================================
            long copyStart = System.nanoTime();
            cuMemcpyHtoD(deviceInput, Pointer.to(hostInput), bufferSize);
            long copyEnd = System.nanoTime();
            System.out.printf("  Копирование H->D: %.3f мс%n",
                    (copyEnd - copyStart) / 1_000_000.0);

            // =====================================================================
            // Этап 3: Настройка сетки блоков для GPU
            // =====================================================================
            int gridX = (width + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
            int gridY = (height + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;

            System.out.printf("  Конфигурация GPU: грид (%d x %d), блок (%d x %d)%n",
                    gridX, gridY, BLOCK_SIZE_X, BLOCK_SIZE_Y);

            // =====================================================================
            // Этап 4: Запуск ядра сдвига пикселей
            // =====================================================================
            System.out.println("  Запуск ядра сдвига пикселей...");
            long shiftStart = System.nanoTime();

            // Параметры ядра shiftPixels
            Pointer shiftParams = Pointer.to(
                    Pointer.to(deviceInput),        // input
                    Pointer.to(deviceTemp),         // output
                    Pointer.to(new int[]{width}),   // width
                    Pointer.to(new int[]{height}),  // height
                    Pointer.to(new int[]{shiftX}),  // shiftX
                    Pointer.to(new int[]{shiftY}),  // shiftY
                    Pointer.to(new byte[]{(byte) FILL_R}), // fillR
                    Pointer.to(new byte[]{(byte) FILL_G}), // fillG
                    Pointer.to(new byte[]{(byte) FILL_B})  // fillB
            );

            cuLaunchKernel(
                    shiftKernel,
                    gridX, gridY, 1,         // Конфигурация сетки
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1, // Конфигурация блока
                    0, null,                 // Shared memory и поток
                    shiftParams, null        // Параметры и дополнительные опции
            );

            // Синхронизация после ядра сдвига
            cuCtxSynchronize();
            long shiftEnd = System.nanoTime();
            System.out.printf("  Ядро сдвига: %.3f мс%n",
                    (shiftEnd - shiftStart) / 1_000_000.0);

            // =====================================================================
            // Этап 5: Запуск ядра Гауссова размытия
            // =====================================================================
            System.out.println("  Запуск ядра Гауссова размытия...");
            long blurStart = System.nanoTime();

            // Параметры ядра gaussianBlur
            Pointer blurParams = Pointer.to(
                    Pointer.to(deviceTemp),         // input (результат сдвига)
                    Pointer.to(deviceOutput),       // output
                    Pointer.to(new int[]{width}),   // width
                    Pointer.to(new int[]{height})   // height
            );

            cuLaunchKernel(
                    blurKernel,
                    gridX, gridY, 1,
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1,
                    0, null,
                    blurParams, null
            );

            // Синхронизация после ядра размытия
            cuCtxSynchronize();
            long blurEnd = System.nanoTime();
            System.out.printf("  Ядро размытия: %.3f мс%n",
                    (blurEnd - blurStart) / 1_000_000.0);

            // =====================================================================
            // Этап 6: Копируем результат с GPU на хост (Device -> Host)
            // =====================================================================
            long copyBackStart = System.nanoTime();
            cuMemcpyDtoH(Pointer.to(hostOutput), deviceOutput, bufferSize);
            long copyBackEnd = System.nanoTime();
            System.out.printf("  Копирование D->H: %.3f мс%n",
                    (copyBackEnd - copyBackStart) / 1_000_000.0);

        } finally {
            // =====================================================================
            // Этап 7: Освобождение памяти GPU (выполняется всегда)
            // =====================================================================
            cuMemFree(deviceInput);
            cuMemFree(deviceTemp);
            cuMemFree(deviceOutput);
        }

        // Конвертируем результат обратно в BufferedImage
        return ImageUtils.rgbaBytesToImage(hostOutput, width, height);
    }

    /**
     * Вывод информации о CUDA устройстве.
     */
    private void printDeviceInfo(CUdevice device) {
        byte[] deviceName = new byte[256];
        cuDeviceGetName(deviceName, 256, device);
        System.out.println("GPU устройство: " + new String(deviceName).trim());

        int[] major = new int[1], minor = new int[1];
        cuDeviceGetAttribute(major,
                CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
        cuDeviceGetAttribute(minor,
                CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
        System.out.printf("Compute Capability: %d.%d%n", major[0], minor[0]);

        long[] totalMem = new long[1];
        cuDeviceTotalMem(totalMem, device);
        System.out.printf("Общая память GPU: %.2f ГБ%n", totalMem[0] / (1024.0 * 1024.0 * 1024.0));

        int[] multiprocessors = new int[1];
        cuDeviceGetAttribute(multiprocessors,
                CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
        System.out.println("Мультипроцессоры: " + multiprocessors[0]);
    }

    /**
     * Компиляция CUDA ядра из .cu файла в .ptx формат.
     * Требует установленного NVCC компилятора.
     *
     * @param ptxOutputPath путь для сохранения PTX файла
     * @throws Exception если компиляция не удалась
     */
    private void compileCudaKernel(String ptxOutputPath) throws Exception {
        // Создаём временный .cu файл из ресурсов
        String cuSource = loadKernelSource();
        File cuFile = File.createTempFile("image_kernels", ".cu");
        cuFile.deleteOnExit();

        Files.writeString(cuFile.toPath(), cuSource);

        // Запускаем NVCC компилятор
        String nvccCommand = String.format(
                "nvcc -ptx -arch=sm_50 -o %s %s",
                ptxOutputPath,
                cuFile.getAbsolutePath()
        );

        System.out.println("Компиляция: " + nvccCommand);
        Process process = Runtime.getRuntime().exec(nvccCommand);
        int exitCode = process.waitFor();

        if (exitCode != 0) {
            // Читаем ошибки компилятора
            String errors = new String(process.getErrorStream().readAllBytes());
            throw new Exception("Ошибка компиляции CUDA: " + errors);
        }

        System.out.println("PTX файл создан: " + ptxOutputPath);
        cuFile.delete();
    }

    /**
     * Загрузка исходного кода CUDA ядра.
     * В реальном приложении загружается из ресурсов JAR.
     */
    private String loadKernelSource() throws IOException {
        // Пытаемся загрузить из ресурсов
        try(InputStream is = getClass().getResourceAsStream("/kernels/image_kernels.cu")){
            return new String(is.readAllBytes());
        }
    }

    /**
     * Освобождение CUDA ресурсов.
     * Должен быть вызван при завершении работы.
     */
    public void cleanup() {
        if (initialized) {
            try {
                cuModuleUnload(module);
                cuCtxDestroy(context);
                System.out.println("CUDA ресурсы освобождены.");
            } catch (Exception e) {
                System.err.println("Ошибка при освобождении CUDA ресурсов: " + e.getMessage());
            }
            initialized = false;
        }
    }
}