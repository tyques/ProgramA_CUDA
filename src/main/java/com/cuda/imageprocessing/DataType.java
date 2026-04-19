package com.cuda.imageprocessing;

/**
 * Перечисление поддерживаемых типов данных для GPU-вычислений.
 *
 * Каждый тип определяет:
 * - размер одного элемента (канала) в байтах
 * - суффикс для имён CUDA-ядер
 * - название для отображения
 */
public enum DataType {
    UINT8("uint8", 1, "uint8"),
    INT16("int16", 2, "int16"),
    INT32("int32", 4, "int32"),
    FLOAT32("float32", 4, "float32"),
    FLOAT16("float16", 2, "float16");

    private final String name;
    private final int bytesPerElement;  // Размер одного канала
    private final String kernelSuffix;  // Суффикс для имени ядра CUDA

    DataType(String name, int bytesPerElement, String kernelSuffix) {
        this.name = name;
        this.bytesPerElement = bytesPerElement;
        this.kernelSuffix = kernelSuffix;
    }

    public String getName() {
        return name;
    }

    /**
     * Количество байт на один элемент (канал пикселя).
     */
    public int getBytesPerElement() {
        return bytesPerElement;
    }

    /**
     * Количество байт на один пиксель (4 канала: RGBA).
     */
    public int getBytesPerPixel() {
        return bytesPerElement * 4;
    }

    /**
     * Суффикс для имени CUDA-ядра (например, "shiftPixels_float32").
     */
    public String getKernelSuffix() {
        return kernelSuffix;
    }

    @Override
    public String toString() {
        return name + " (" + bytesPerElement + " байт/элемент, "
                + getBytesPerPixel() + " байт/пиксель)";
    }
}