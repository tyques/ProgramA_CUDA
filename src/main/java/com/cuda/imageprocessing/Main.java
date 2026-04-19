package com.cuda.imageprocessing;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Главный класс программы.
 * Тестирование обработки изображений на CUDA с разными типами данных:
 * float32, float16, int32, int16, uint8
 *
 * Для каждого типа данных и каждого размера изображения проводятся замеры времени.
 */
public class Main {

    // Тестовые размеры изображений
    private static final int[][] TEST_SIZES = {
            {10240, 7680},
            {12800, 9600},
            {20480, 15360}
    };

    // Типы данных для тестирования (согласно заданию)
    private static final DataType[] TEST_DATA_TYPES = {
            DataType.FLOAT32,
            DataType.FLOAT16,
            DataType.INT32,
            DataType.INT16,
            DataType.UINT8
    };

    private static final int SHIFT_X = 100;
    private static final int SHIFT_Y = 50;
    private static final int RUNS = 3;
    private static final String OUTPUT_DIR = "output/cuda/";
    private static final String PTX_FILE = "src/main/resources/kernels/image_kernels.ptx";

    public static void main(String[] args) throws Exception {
        System.out.println("=".repeat(80));
        System.out.println("УСКОРЕНИЕ ВЫЧИСЛЕНИЙ НА GPU С ПОМОЩЬЮ ИЗМЕНЕНИЯ ТИПОВ ДАННЫХ");
        System.out.println("=".repeat(80));
        System.out.printf("Параметры сдвига: shiftX=%d, shiftY=%d%n", SHIFT_X, SHIFT_Y);
        System.out.printf("Цвет заполнения границ: RGB(%d, %d, %d)%n", 187, 38, 73);
        System.out.printf("Количество запусков для усреднения: %d%n", RUNS);
        System.out.println("Тестируемые типы данных:");
        for (DataType dt : TEST_DATA_TYPES) {
            System.out.println("  - " + dt);
        }
        System.out.println();

        new File(OUTPUT_DIR).mkdirs();

        CudaImageProcessor processor = new CudaImageProcessor();
        processor.initialize(PTX_FILE);

        // Структура для хранения всех результатов: размер -> тип -> среднее время
        Map<String, Map<String, Double>> allResults = new LinkedHashMap<>();

        try {
            for (int[] size : TEST_SIZES) {
                int width = size[0];
                int height = size[1];
                String sizeKey = width + "x" + height;

                System.out.println("\n" + "=".repeat(80));
                System.out.printf("ТЕСТИРОВАНИЕ РАЗМЕРА: %s (%.0f МПкс)%n",
                        sizeKey, (width * (double) height) / 1_000_000.0);
                System.out.println("=".repeat(80));

                // Генерируем тестовое изображение один раз для всех типов
                System.out.println("Генерация тестового изображения...");
                long genStart = System.nanoTime();
                BufferedImage testImage = ImageUtils.generateTestImage(width, height);
                long genEnd = System.nanoTime();
                System.out.printf("Изображение сгенерировано за %.3f мс%n",
                        (genEnd - genStart) / 1_000_000.0);

                // Сохраняем исходное
                String inputPath = OUTPUT_DIR + String.format("input_%s.png", sizeKey);
                ImageUtils.saveImage(testImage, inputPath, "png");

                Map<String, Double> sizeResults = new LinkedHashMap<>();

                // Тестируем каждый тип данных
                for (DataType dataType : TEST_DATA_TYPES) {
                    double avgTime = runTestForDataType(
                            processor, testImage, width, height, dataType);
                    sizeResults.put(dataType.getName(), avgTime);
                }

                allResults.put(sizeKey, sizeResults);
            }

            // ==================== Итоговая сводная таблица ====================
            printSummaryTable(allResults);

        } finally {
            processor.cleanup();
        }

        System.out.println("\nПрограмма завершена успешно.");
    }

    /**
     * Запуск тестирования для одного типа данных.
     *
     * @return среднее время обработки в мс
     */
    private static double runTestForDataType(CudaImageProcessor processor,
                                             BufferedImage testImage,
                                             int width, int height,
                                             DataType dataType) throws Exception {
        System.out.println("\n" + "-".repeat(70));
        System.out.printf("Тип данных: %s | Размер: %dx%d | Память: ~%.0f МБ%n",
                dataType.getName(), width, height,
                (width * (long) height * dataType.getBytesPerPixel()) / (1024.0 * 1024.0));

        List<Double> times = new ArrayList<>();
        BufferedImage result = null;

        for (int run = 1; run <= RUNS; run++) {
            System.out.printf("%n  Запуск %d/%d:%n", run, RUNS);

            long startTime = System.nanoTime();
            result = processor.processImage(testImage, SHIFT_X, SHIFT_Y, dataType);
            long endTime = System.nanoTime();

            double elapsedMs = (endTime - startTime) / 1_000_000.0;
            times.add(elapsedMs);

            System.out.printf("  Общее время запуска %d: %.3f мс%n", run, elapsedMs);

            Thread.sleep(300);
        }

        double avgTime = times.stream().mapToDouble(Double::doubleValue).average().orElse(0);
        double minTime = times.stream().mapToDouble(Double::doubleValue).min().orElse(0);
        double maxTime = times.stream().mapToDouble(Double::doubleValue).max().orElse(0);

        System.out.printf("%n  Итоги [%s, %dx%d]: мин=%.3f мс, макс=%.3f мс, среднее=%.3f мс%n",
                dataType.getName(), width, height, minTime, maxTime, avgTime);

        // Сохраняем результат
        if (result != null) {
            String outputPath = OUTPUT_DIR + String.format("result_%dx%d_%s.png",
                    width, height, dataType.getName());
            ImageUtils.saveImage(result, outputPath, "png");
        }

        return avgTime;
    }

    /**
     * Вывод итоговой сводной таблицы результатов.
     */
    private static void printSummaryTable(Map<String, Map<String, Double>> allResults) {
        System.out.println("\n\n" + "=".repeat(100));
        System.out.println("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ (среднее время, мс)");
        System.out.println("=".repeat(100));

        // Заголовок таблицы
        System.out.printf("%-20s", "Размер");
        for (DataType dt : TEST_DATA_TYPES) {
            System.out.printf("%-15s", dt.getName());
        }
        System.out.println();
        System.out.println("-".repeat(100));

        // Данные таблицы
        for (Map.Entry<String, Map<String, Double>> entry : allResults.entrySet()) {
            System.out.printf("%-20s", entry.getKey());
            Map<String, Double> typeResults = entry.getValue();

            for (DataType dt : TEST_DATA_TYPES) {
                Double time = typeResults.get(dt.getName());
                if (time != null) {
                    System.out.printf("%-15.3f", time);
                } else {
                    System.out.printf("%-15s", "N/A");
                }
            }
            System.out.println();
        }

        System.out.println("-".repeat(100));

        // Вычисляем ускорение относительно float32
        System.out.println("\nУСКОРЕНИЕ ОТНОСИТЕЛЬНО FLOAT32:");
        System.out.println("-".repeat(100));
        System.out.printf("%-20s", "Размер");
        for (DataType dt : TEST_DATA_TYPES) {
            System.out.printf("%-15s", dt.getName());
        }
        System.out.println();
        System.out.println("-".repeat(100));

        for (Map.Entry<String, Map<String, Double>> entry : allResults.entrySet()) {
            System.out.printf("%-20s", entry.getKey());
            Map<String, Double> typeResults = entry.getValue();
            Double float32Time = typeResults.get("float32");

            for (DataType dt : TEST_DATA_TYPES) {
                Double time = typeResults.get(dt.getName());
                if (time != null && float32Time != null && time > 0) {
                    double speedup = float32Time / time;
                    System.out.printf("%-15s", String.format("x%.2f", speedup));
                } else {
                    System.out.printf("%-15s", "N/A");
                }
            }
            System.out.println();
        }

        System.out.println("=".repeat(100));

        // Размер данных в памяти
        System.out.println("\nРАЗМЕР ДАННЫХ В ПАМЯТИ GPU (байт на пиксель):");
        System.out.println("-".repeat(60));
        for (DataType dt : TEST_DATA_TYPES) {
            System.out.printf("  %-12s: %d байт/пиксель (%d бит/канал)%n",
                    dt.getName(), dt.getBytesPerPixel(), dt.getBytesPerElement() * 8);
        }
    }
}