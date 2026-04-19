package com.cuda.imageprocessing;

import jcuda.Pointer;
import jcuda.driver.*;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.ShortBuffer;
import java.nio.IntBuffer;
import java.nio.file.Files;

import static jcuda.driver.JCudaDriver.*;

/**
 * Процессор изображений на базе CUDA с поддержкой разных типов данных.
 *
 * Поддерживаемые типы: uint8, int16, int32, float32, float16.
 * Для каждого типа используются отдельные CUDA-ядра с соответствующим суффиксом.
 */
public class CudaImageProcessor {

    private static final int BLOCK_SIZE_X = 16;
    private static final int BLOCK_SIZE_Y = 16;

    private static final int FILL_R = 187;
    private static final int FILL_G = 38;
    private static final int FILL_B = 73;

    private CUcontext context;
    private CUmodule module;
    private boolean initialized = false;

    /**
     * Инициализация CUDA контекста и загрузка PTX модуля.
     */
    public void initialize(String ptxFilePath) throws Exception {
        System.out.println("Инициализация CUDA...");
        JCudaDriver.setExceptionsEnabled(true);
        cuInit(0);

        CUdevice device = new CUdevice();
        cuDeviceGet(device, 0);
        printDeviceInfo(device);

        context = new CUcontext();
        cuCtxCreate(context, 0, device);

        module = new CUmodule();
        if (!new File(ptxFilePath).exists()) {
            System.out.println("PTX файл не найден, компилируем из исходников...");
            compileCudaKernel(ptxFilePath);
        }
        cuModuleLoad(module, ptxFilePath);

        initialized = true;
        System.out.println("CUDA успешно инициализирован.");
    }

    /**
     * Получение функции CUDA-ядра по имени.
     */
    private CUfunction getKernelFunction(String baseName, DataType dataType) throws Exception {
        String fullName = baseName + "_" + dataType.getKernelSuffix();
        CUfunction function = new CUfunction();
        cuModuleGetFunction(function, module, fullName);
        return function;
    }

    /**
     * Обработка изображения с указанным типом данных.
     *
     * @param image    исходное изображение
     * @param shiftX   сдвиг по X
     * @param shiftY   сдвиг по Y
     * @param dataType тип данных для вычислений на GPU
     * @return обработанное изображение
     */
    public BufferedImage processImage(BufferedImage image, int shiftX, int shiftY,
                                      DataType dataType) throws Exception {
        if (!initialized) {
            throw new IllegalStateException(
                    "CUDA не инициализирован. Вызовите initialize() сначала.");
        }

        int width = image.getWidth();
        int height = image.getHeight();
        long pixelCount = (long) width * height;
        // Размер буфера зависит от типа данных: 4 канала * bytesPerElement
        long bufferSize = pixelCount * dataType.getBytesPerPixel();

        System.out.printf("Обработка изображения %dx%d, тип: %s (%.2f МБ данных)%n",
                width, height, dataType.getName(), bufferSize / (1024.0 * 1024.0));

        // Конвертируем изображение в массив байт нужного типа
        byte[] hostInput = convertImageToBytes(image, dataType);
        byte[] hostOutput = new byte[(int) bufferSize];

        // Получаем ядра для нужного типа
        CUfunction shiftKernel = getKernelFunction("shiftPixels", dataType);
        CUfunction blurKernel = getKernelFunction("gaussianBlur", dataType);

        // Выделяем память на GPU
        CUdeviceptr deviceInput = new CUdeviceptr();
        CUdeviceptr deviceTemp = new CUdeviceptr();
        CUdeviceptr deviceOutput = new CUdeviceptr();

        cuMemAlloc(deviceInput, bufferSize);
        cuMemAlloc(deviceTemp, bufferSize);
        cuMemAlloc(deviceOutput, bufferSize);

        try {
            // Копируем данные Host -> Device
            long copyStart = System.nanoTime();
            cuMemcpyHtoD(deviceInput, Pointer.to(hostInput), bufferSize);
            long copyEnd = System.nanoTime();
            System.out.printf("  Копирование H->D: %.3f мс%n",
                    (copyEnd - copyStart) / 1_000_000.0);

            // Настройка сетки
            int gridX = (width + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
            int gridY = (height + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;
            System.out.printf("  Конфигурация GPU: грид (%d x %d), блок (%d x %d)%n",
                    gridX, gridY, BLOCK_SIZE_X, BLOCK_SIZE_Y);

            // ==================== Ядро сдвига ====================
            System.out.println("  Запуск ядра сдвига пикселей (" + dataType.getName() + ")...");
            long shiftStart = System.nanoTime();

            Pointer shiftParams = createShiftParams(
                    deviceInput, deviceTemp, width, height, shiftX, shiftY, dataType);

            cuLaunchKernel(shiftKernel,
                    gridX, gridY, 1,
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1,
                    0, null,
                    shiftParams, null);
            cuCtxSynchronize();

            long shiftEnd = System.nanoTime();
            System.out.printf("  Ядро сдвига: %.3f мс%n",
                    (shiftEnd - shiftStart) / 1_000_000.0);

            // ==================== Ядро размытия ====================
            System.out.println("  Запуск ядра Гауссова размытия (" + dataType.getName() + ")...");
            long blurStart = System.nanoTime();

            Pointer blurParams = Pointer.to(
                    Pointer.to(deviceTemp),
                    Pointer.to(deviceOutput),
                    Pointer.to(new int[]{width}),
                    Pointer.to(new int[]{height})
            );

            cuLaunchKernel(blurKernel,
                    gridX, gridY, 1,
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1,
                    0, null,
                    blurParams, null);
            cuCtxSynchronize();

            long blurEnd = System.nanoTime();
            System.out.printf("  Ядро размытия: %.3f мс%n",
                    (blurEnd - blurStart) / 1_000_000.0);

            // Копируем результат Device -> Host
            long copyBackStart = System.nanoTime();
            cuMemcpyDtoH(Pointer.to(hostOutput), deviceOutput, bufferSize);
            long copyBackEnd = System.nanoTime();
            System.out.printf("  Копирование D->H: %.3f мс%n",
                    (copyBackEnd - copyBackStart) / 1_000_000.0);

        } finally {
            cuMemFree(deviceInput);
            cuMemFree(deviceTemp);
            cuMemFree(deviceOutput);
        }

        // Конвертируем обратно в BufferedImage
        return convertBytesToImage(hostOutput, width, height, dataType);
    }

    /**
     * Создание параметров для ядра сдвига в зависимости от типа данных.
     */
    private Pointer createShiftParams(CUdeviceptr input, CUdeviceptr output,
                                      int width, int height, int shiftX, int shiftY,
                                      DataType dataType) {
        switch (dataType) {
            case UINT8:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new byte[]{(byte) FILL_R}),
                        Pointer.to(new byte[]{(byte) FILL_G}),
                        Pointer.to(new byte[]{(byte) FILL_B})
                );

            case INT16:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new short[]{(short) FILL_R}),
                        Pointer.to(new short[]{(short) FILL_G}),
                        Pointer.to(new short[]{(short) FILL_B})
                );

            case INT32:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new int[]{FILL_R}),
                        Pointer.to(new int[]{FILL_G}),
                        Pointer.to(new int[]{FILL_B})
                );

            case FLOAT32:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new float[]{(float) FILL_R}),
                        Pointer.to(new float[]{(float) FILL_G}),
                        Pointer.to(new float[]{(float) FILL_B})
                );

            case FLOAT16:
                // float16: передаём fill-значения как float, конвертация в half в ядре
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new float[]{(float) FILL_R}),
                        Pointer.to(new float[]{(float) FILL_G}),
                        Pointer.to(new float[]{(float) FILL_B})
                );

            default:
                throw new IllegalArgumentException("Неподдерживаемый тип данных: " + dataType);
        }
    }

    /**
     * Конвертация BufferedImage в массив байт для указанного типа данных.
     * Формат: [R, G, B, A, R, G, B, A, ...] где каждый канал занимает
     * bytesPerElement байт в зависимости от типа.
     */
    private byte[] convertImageToBytes(BufferedImage image, DataType dataType) {
        int width = image.getWidth();
        int height = image.getHeight();
        int pixelCount = width * height;
        int bufferSize = pixelCount * dataType.getBytesPerPixel();

        ByteBuffer buffer = ByteBuffer.allocate(bufferSize);
        buffer.order(ByteOrder.LITTLE_ENDIAN); // CUDA использует little-endian

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = image.getRGB(x, y);
                int r = (pixel >> 16) & 0xFF;
                int g = (pixel >> 8) & 0xFF;
                int b = pixel & 0xFF;
                int a = (pixel >> 24) & 0xFF;

                switch (dataType) {
                    case UINT8:
                        buffer.put((byte) r);
                        buffer.put((byte) g);
                        buffer.put((byte) b);
                        buffer.put((byte) a);
                        break;

                    case INT16:
                        buffer.putShort((short) r);
                        buffer.putShort((short) g);
                        buffer.putShort((short) b);
                        buffer.putShort((short) a);
                        break;

                    case INT32:
                        buffer.putInt(r);
                        buffer.putInt(g);
                        buffer.putInt(b);
                        buffer.putInt(a);
                        break;

                    case FLOAT32:
                        buffer.putFloat((float) r);
                        buffer.putFloat((float) g);
                        buffer.putFloat((float) b);
                        buffer.putFloat((float) a);
                        break;

                    case FLOAT16:
                        buffer.putShort(floatToHalf((float) r));
                        buffer.putShort(floatToHalf((float) g));
                        buffer.putShort(floatToHalf((float) b));
                        buffer.putShort(floatToHalf((float) a));
                        break;
                }
            }
        }

        return buffer.array();
    }

    /**
     * Конвертация массива байт обратно в BufferedImage.
     */
    private BufferedImage convertBytesToImage(byte[] data, int width, int height,
                                              DataType dataType) {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        ByteBuffer buffer = ByteBuffer.wrap(data);
        buffer.order(ByteOrder.LITTLE_ENDIAN);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int r, g, b, a;

                switch (dataType) {
                    case UINT8:
                        r = buffer.get() & 0xFF;
                        g = buffer.get() & 0xFF;
                        b = buffer.get() & 0xFF;
                        a = buffer.get() & 0xFF;
                        break;

                    case INT16:
                        r = clamp(buffer.getShort(), 0, 255);
                        g = clamp(buffer.getShort(), 0, 255);
                        b = clamp(buffer.getShort(), 0, 255);
                        a = clamp(buffer.getShort(), 0, 255);
                        break;

                    case INT32:
                        r = clamp(buffer.getInt(), 0, 255);
                        g = clamp(buffer.getInt(), 0, 255);
                        b = clamp(buffer.getInt(), 0, 255);
                        a = clamp(buffer.getInt(), 0, 255);
                        break;

                    case FLOAT32:
                        r = clamp(Math.round(buffer.getFloat()), 0, 255);
                        g = clamp(Math.round(buffer.getFloat()), 0, 255);
                        b = clamp(Math.round(buffer.getFloat()), 0, 255);
                        a = clamp(Math.round(buffer.getFloat()), 0, 255);
                        break;

                    case FLOAT16:
                        r = clamp(Math.round(halfToFloat(buffer.getShort())), 0, 255);
                        g = clamp(Math.round(halfToFloat(buffer.getShort())), 0, 255);
                        b = clamp(Math.round(halfToFloat(buffer.getShort())), 0, 255);
                        a = clamp(Math.round(halfToFloat(buffer.getShort())), 0, 255);
                        break;

                    default:
                        throw new IllegalArgumentException("Неподдерживаемый тип: " + dataType);
                }

                int pixel = (a << 24) | (r << 16) | (g << 8) | b;
                image.setRGB(x, y, pixel);
            }
        }

        return image;
    }

    /**
     * Конвертация float в IEEE 754 half-precision (float16).
     */
    private static short floatToHalf(float value) {
        int fbits = Float.floatToIntBits(value);
        int sign = (fbits >>> 16) & 0x8000;
        int val = (fbits & 0x7fffffff) + 0x1000;

        if (val >= 0x47800000) {
            if ((fbits & 0x7fffffff) >= 0x47800000) {
                if (val < 0x7f800000) return (short) (sign | 0x7c00);
                return (short) (sign | 0x7c00 | ((fbits & 0x007fffff) >>> 13));
            }
            return (short) (sign | 0x7bff);
        }
        if (val >= 0x38800000) {
            return (short) (sign | ((val - 0x38000000) >>> 13));
        }
        if (val < 0x33000000) {
            return (short) sign;
        }
        val = (fbits & 0x7fffffff) >>> 23;
        return (short) (sign | (((fbits & 0x7fffff) | 0x800000) + (0x800000 >>> (val - 102)) >>> (126 - val)));
    }

    /**
     * Конвертация IEEE 754 half-precision (float16) в float.
     */
    private static float halfToFloat(short half) {
        int h = half & 0xFFFF;
        int sign = (h & 0x8000) << 16;
        int exponent = (h >> 10) & 0x1F;
        int mantissa = h & 0x3FF;

        if (exponent == 0) {
            if (mantissa == 0) {
                return Float.intBitsToFloat(sign);
            }
            // Денормализованное число
            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            exponent++;
            mantissa &= ~0x400;
            exponent += 127 - 15;
            return Float.intBitsToFloat(sign | (exponent << 23) | (mantissa << 13));
        } else if (exponent == 31) {
            // Inf или NaN
            return Float.intBitsToFloat(sign | 0x7f800000 | (mantissa << 13));
        }

        exponent += 127 - 15;
        return Float.intBitsToFloat(sign | (exponent << 23) | (mantissa << 13));
    }

    /**
     * Ограничение значения в диапазоне [min, max].
     */
    private static int clamp(long value, int min, int max) {
        return (int) Math.max(min, Math.min(max, value));
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    // ==================== Вспомогательные методы ====================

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
        System.out.printf("Общая память GPU: %.2f ГБ%n",
                totalMem[0] / (1024.0 * 1024.0 * 1024.0));

        int[] multiprocessors = new int[1];
        cuDeviceGetAttribute(multiprocessors,
                CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
        System.out.println("Мультипроцессоры: " + multiprocessors[0]);
    }

    private void compileCudaKernel(String ptxOutputPath) throws Exception {
        String cuSource = loadKernelSource();
        File cuFile = File.createTempFile("imagekernels", ".cu");
        cuFile.deleteOnExit();
        Files.writeString(cuFile.toPath(), cuSource);

        // Компилируем с поддержкой FP16 (sm_53 и выше)
        String nvccCommand = String.format(
                "nvcc -ptx -arch=sm_53 -o %s %s",
                ptxOutputPath, cuFile.getAbsolutePath());

        System.out.println("Компиляция: " + nvccCommand);
        Process process = Runtime.getRuntime().exec(nvccCommand);
        int exitCode = process.waitFor();
        if (exitCode != 0) {
            String errors = new String(process.getErrorStream().readAllBytes());
            throw new Exception("Ошибка компиляции CUDA: " + errors);
        }
        System.out.println("PTX файл создан: " + ptxOutputPath);
        cuFile.delete();
    }

    private String loadKernelSource() throws IOException {
        try (InputStream is = getClass().getResourceAsStream("/kernels/image_kernels.cu")) {
            return new String(is.readAllBytes());
        }
    }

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