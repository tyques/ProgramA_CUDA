package com.cuda.imageprocessing;

import jcuda.Pointer;
import jcuda.driver.*;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;

import static jcuda.driver.JCudaDriver.*;

/**
 * Процессор изображений на базе CUDA с поддержкой разных типов данных.
 *
 * Оптимизация памяти: используется 2 буфера вместо 3,
 * либо комбинированное ядро shiftAndBlur за один проход (1 входной + 1 выходной буфер).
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
    private long totalGpuMemory = 0;

    public void initialize(String ptxFilePath) throws Exception {
        System.out.println("Инициализация CUDA...");
        JCudaDriver.setExceptionsEnabled(true);
        cuInit(0);

        CUdevice device = new CUdevice();
        cuDeviceGet(device, 0);
        printDeviceInfo(device);

        // Запоминаем общий объём памяти GPU
        long[] totalMem = new long[1];
        cuDeviceTotalMem(totalMem, device);
        totalGpuMemory = totalMem[0];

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

    private CUfunction getKernelFunction(String baseName, DataType dataType) throws Exception {
        String fullName = baseName + "_" + dataType.getKernelSuffix();
        CUfunction function = new CUfunction();
        cuModuleGetFunction(function, module, fullName);
        return function;
    }

    /**
     * Обработка изображения с выбором стратегии по памяти:
     * - Если хватает памяти на 3 буфера: сдвиг + размытие (2 прохода)
     * - Если хватает на 2 буфера: комбинированное ядро shiftAndBlur (1 проход)
     * - Иначе: ошибка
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
        long bufferSize = pixelCount * dataType.getBytesPerPixel();

        // Проверяем доступную память
        long[] free = new long[1];
        long[] total = new long[1];
        cuMemGetInfo(free, total);

        long availableMemory = free[0];
        long memoryFor3Buffers = bufferSize * 3;
        long memoryFor2Buffers = bufferSize * 2;

        System.out.printf("Обработка: %dx%d, тип: %s, буфер: %.2f МБ%n",
                width, height, dataType.getName(), bufferSize / (1024.0 * 1024.0));
        System.out.printf("  Память GPU: %.2f МБ свободно / %.2f МБ всего%n",
                availableMemory / (1024.0 * 1024.0), total[0] / (1024.0 * 1024.0));

        if (availableMemory >= memoryFor3Buffers) {
            System.out.println("  Стратегия: 3 буфера (сдвиг + размытие, 2 прохода)");
            return processWithThreeBuffers(image, width, height, shiftX, shiftY,
                    dataType, bufferSize);
        } else if (availableMemory >= memoryFor2Buffers) {
            System.out.println("  Стратегия: 2 буфера (комбинированное ядро, 1 проход)");
            return processWithTwoBuffers(image, width, height, shiftX, shiftY,
                    dataType, bufferSize);
        } else {
            throw new OutOfMemoryError(String.format(
                    "Недостаточно памяти GPU! Нужно минимум %.2f МБ (2 буфера), доступно %.2f МБ. "
                            + "Уменьшите размер изображения или используйте тип с меньшим размером.",
                    memoryFor2Buffers / (1024.0 * 1024.0),
                    availableMemory / (1024.0 * 1024.0)));
        }
    }

    /**
     * Обработка с 3 буферами: input -> [сдвиг] -> temp -> [размытие] -> output
     */
    private BufferedImage processWithThreeBuffers(BufferedImage image, int width, int height,
                                                  int shiftX, int shiftY,
                                                  DataType dataType, long bufferSize)
            throws Exception {
        byte[] hostInput = convertImageToBytes(image, dataType);
        byte[] hostOutput = new byte[(int) bufferSize];

        CUfunction shiftKernel = getKernelFunction("shiftPixels", dataType);
        CUfunction blurKernel = getKernelFunction("gaussianBlur", dataType);

        CUdeviceptr deviceInput = new CUdeviceptr();
        CUdeviceptr deviceTemp = new CUdeviceptr();
        CUdeviceptr deviceOutput = new CUdeviceptr();

        cuMemAlloc(deviceInput, bufferSize);
        cuMemAlloc(deviceTemp, bufferSize);
        cuMemAlloc(deviceOutput, bufferSize);

        try {
            long copyStart = System.nanoTime();
            cuMemcpyHtoD(deviceInput, Pointer.to(hostInput), bufferSize);
            long copyEnd = System.nanoTime();
            System.out.printf("  Копирование H->D: %.3f мс%n",
                    (copyEnd - copyStart) / 1_000_000.0);

            int gridX = (width + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
            int gridY = (height + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;

            // Ядро сдвига
            long shiftStart = System.nanoTime();
            Pointer shiftParams = createShiftParams(
                    deviceInput, deviceTemp, width, height, shiftX, shiftY, dataType);
            cuLaunchKernel(shiftKernel, gridX, gridY, 1,
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1, 0, null, shiftParams, null);
            cuCtxSynchronize();
            long shiftEnd = System.nanoTime();
            System.out.printf("  Ядро сдвига: %.3f мс%n",
                    (shiftEnd - shiftStart) / 1_000_000.0);

            // Ядро размытия
            long blurStart = System.nanoTime();
            Pointer blurParams = Pointer.to(
                    Pointer.to(deviceTemp), Pointer.to(deviceOutput),
                    Pointer.to(new int[]{width}), Pointer.to(new int[]{height}));
            cuLaunchKernel(blurKernel, gridX, gridY, 1,
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1, 0, null, blurParams, null);
            cuCtxSynchronize();
            long blurEnd = System.nanoTime();
            System.out.printf("  Ядро размытия: %.3f мс%n",
                    (blurEnd - blurStart) / 1_000_000.0);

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

        return convertBytesToImage(hostOutput, width, height, dataType);
    }

    /**
     * Обработка с 2 буферами: input -> [сдвиг+размытие] -> output
     * Использует комбинированное ядро shiftAndBlur.
     * Экономит 1 буфер памяти GPU.
     */
    private BufferedImage processWithTwoBuffers(BufferedImage image, int width, int height,
                                                int shiftX, int shiftY,
                                                DataType dataType, long bufferSize)
            throws Exception {
        byte[] hostInput = convertImageToBytes(image, dataType);
        byte[] hostOutput = new byte[(int) bufferSize];

        CUfunction combinedKernel = getKernelFunction("shiftAndBlur", dataType);

        CUdeviceptr deviceInput = new CUdeviceptr();
        CUdeviceptr deviceOutput = new CUdeviceptr();

        cuMemAlloc(deviceInput, bufferSize);
        cuMemAlloc(deviceOutput, bufferSize);

        try {
            long copyStart = System.nanoTime();
            cuMemcpyHtoD(deviceInput, Pointer.to(hostInput), bufferSize);
            long copyEnd = System.nanoTime();
            System.out.printf("  Копирование H->D: %.3f мс%n",
                    (copyEnd - copyStart) / 1_000_000.0);

            int gridX = (width + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
            int gridY = (height + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;

            // Комбинированное ядро (сдвиг + размытие за 1 проход)
            long kernelStart = System.nanoTime();
            Pointer params = createShiftParams(
                    deviceInput, deviceOutput, width, height, shiftX, shiftY, dataType);
            cuLaunchKernel(combinedKernel, gridX, gridY, 1,
                    BLOCK_SIZE_X, BLOCK_SIZE_Y, 1, 0, null, params, null);
            cuCtxSynchronize();
            long kernelEnd = System.nanoTime();
            System.out.printf("  Ядро сдвиг+размытие: %.3f мс%n",
                    (kernelEnd - kernelStart) / 1_000_000.0);

            long copyBackStart = System.nanoTime();
            cuMemcpyDtoH(Pointer.to(hostOutput), deviceOutput, bufferSize);
            long copyBackEnd = System.nanoTime();
            System.out.printf("  Копирование D->H: %.3f мс%n",
                    (copyBackEnd - copyBackStart) / 1_000_000.0);

        } finally {
            cuMemFree(deviceInput);
            cuMemFree(deviceOutput);
        }

        return convertBytesToImage(hostOutput, width, height, dataType);
    }

    // ==================== Параметры ядер ====================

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
                        Pointer.to(new byte[]{(byte) FILL_B}));

            case INT16:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new short[]{(short) FILL_R}),
                        Pointer.to(new short[]{(short) FILL_G}),
                        Pointer.to(new short[]{(short) FILL_B}));

            case INT32:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new int[]{FILL_R}),
                        Pointer.to(new int[]{FILL_G}),
                        Pointer.to(new int[]{FILL_B}));

            case FLOAT32:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new float[]{(float) FILL_R}),
                        Pointer.to(new float[]{(float) FILL_G}),
                        Pointer.to(new float[]{(float) FILL_B}));

            case FLOAT16:
                return Pointer.to(
                        Pointer.to(input), Pointer.to(output),
                        Pointer.to(new int[]{width}), Pointer.to(new int[]{height}),
                        Pointer.to(new int[]{shiftX}), Pointer.to(new int[]{shiftY}),
                        Pointer.to(new float[]{(float) FILL_R}),
                        Pointer.to(new float[]{(float) FILL_G}),
                        Pointer.to(new float[]{(float) FILL_B}));

            default:
                throw new IllegalArgumentException("Неподдерживаемый тип: " + dataType);
        }
    }

    // ==================== Конвертация данных ====================

    private byte[] convertImageToBytes(BufferedImage image, DataType dataType) {
        int width = image.getWidth();
        int height = image.getHeight();
        int bufferSize = width * height * dataType.getBytesPerPixel();

        ByteBuffer buffer = ByteBuffer.allocate(bufferSize);
        buffer.order(ByteOrder.LITTLE_ENDIAN);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = image.getRGB(x, y);
                int r = (pixel >> 16) & 0xFF;
                int g = (pixel >> 8) & 0xFF;
                int b = pixel & 0xFF;
                int a = (pixel >> 24) & 0xFF;

                switch (dataType) {
                    case UINT8:
                        buffer.put((byte) r).put((byte) g).put((byte) b).put((byte) a);
                        break;
                    case INT16:
                        buffer.putShort((short) r).putShort((short) g)
                                .putShort((short) b).putShort((short) a);
                        break;
                    case INT32:
                        buffer.putInt(r).putInt(g).putInt(b).putInt(a);
                        break;
                    case FLOAT32:
                        buffer.putFloat(r).putFloat(g).putFloat(b).putFloat(a);
                        break;
                    case FLOAT16:
                        buffer.putShort(floatToHalf(r)).putShort(floatToHalf(g))
                                .putShort(floatToHalf(b)).putShort(floatToHalf(a));
                        break;
                }
            }
        }
        return buffer.array();
    }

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

                image.setRGB(x, y, (a << 24) | (r << 16) | (g << 8) | b);
            }
        }
        return image;
    }

    // ==================== Float16 конвертация ====================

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
        return (short) (sign | (((fbits & 0x7fffff) | 0x800000)
                + (0x800000 >>> (val - 102)) >>> (126 - val)));
    }

    private static float halfToFloat(short half) {
        int h = half & 0xFFFF;
        int sign = (h & 0x8000) << 16;
        int exponent = (h >> 10) & 0x1F;
        int mantissa = h & 0x3FF;

        if (exponent == 0) {
            if (mantissa == 0) return Float.intBitsToFloat(sign);
            while ((mantissa & 0x400) == 0) { mantissa <<= 1; exponent--; }
            exponent++;
            mantissa &= ~0x400;
            exponent += 127 - 15;
            return Float.intBitsToFloat(sign | (exponent << 23) | (mantissa << 13));
        } else if (exponent == 31) {
            return Float.intBitsToFloat(sign | 0x7f800000 | (mantissa << 13));
        }
        exponent += 127 - 15;
        return Float.intBitsToFloat(sign | (exponent << 23) | (mantissa << 13));
    }

    private static int clamp(long value, int min, int max) {
        return (int) Math.max(min, Math.min(max, value));
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    // ==================== Вспомогательные ====================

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
                System.err.println("Ошибка: " + e.getMessage());
            }
            initialized = false;
        }
    }
}