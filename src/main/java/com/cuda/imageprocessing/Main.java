package com.cuda.imageprocessing;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * Главный класс программы A.
 * Тестирование обработки изображений на CUDA:
 * - Сдвиг пикселей по X и Y
 * - Гауссово размытие
 *
 * Тестовые размеры: 10240x7680, 12800x9600, 20480x15360
 */
public class Main {

    // Тестовые размеры изображений
    private static final int[][] TEST_SIZES = {
            {10240, 7680},
            {12800, 9600},
            {20480, 15360}
    };

    // Параметры сдвига
    private static final int SHIFT_X = 100;
    private static final int SHIFT_Y = 50;

    // Количество повторений для усреднения
    private static final int RUNS = 3;

    // Директория для результатов
    private static final String OUTPUT_DIR = "output/cuda/";

    // Путь к PTX файлу (будет скомпилирован автоматически)
    private static final String PTX_FILE = "src/main/resources/kernels/image_kernels.ptx";

    public static void main(String[] args) throws Exception {
        System.out.println("=".repeat(70));
        System.out.println("ПРОГРАММА A: Обработка изображений с использованием CUDA");
        System.out.println("=".repeat(70));
        System.out.printf("Параметры сдвига: shiftX=%d, shiftY=%d%n", SHIFT_X, SHIFT_Y);
        System.out.printf("Цвет заполнения границ: RGB(%d, %d, %d)%n", 187, 38, 73);
        System.out.printf("Количество запусков для усреднения: %d%n%n", RUNS);

        // Создаём директорию для результатов
        new File(OUTPUT_DIR).mkdirs();

        // Инициализируем CUDA процессор
        CudaImageProcessor processor = new CudaImageProcessor();
        processor.initialize(PTX_FILE);

        // Таблица результатов
        System.out.println("\n" + "=".repeat(70));
        System.out.println("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ");
        System.out.println("=".repeat(70));
        System.out.printf("%-20s %-15s %-15s %-15s %-15s%n",
                "Размер", "Запуск 1 (мс)", "Запуск 2 (мс)", "Запуск 3 (мс)", "Среднее (мс)");
        System.out.println("-".repeat(80));

        try {
            // Тестируем для каждого размера
            for (int[] size : TEST_SIZES) {
                int width = size[0];
                int height = size[1];

                runTest(processor, width, height);
            }
        } finally {
            // Освобождаем CUDA ресурсы
            processor.cleanup();
        }

        System.out.println("\nПрограмма завершена успешно.");
    }

    /**
     * Запуск тестирования для одного размера изображения.
     *
     * @param processor CUDA процессор
     * @param width     ширина тестового изображения
     * @param height    высота тестового изображения
     */
    private static void runTest(CudaImageProcessor processor, int width, int height)
            throws Exception {
        System.out.println("\n" + "-".repeat(70));
        System.out.printf("Тест: %dx%d (%.0f МПкс, ~%.0f МБ RGBA)%n",
                width, height,
                (width * height) / 1_000_000.0,
                (width * height * 4.0) / (1024 * 1024));

        // Генерируем тестовое изображение
        System.out.println("Генерация тестового изображения...");
        long genStart = System.nanoTime();
        BufferedImage testImage = ImageUtils.generateTestImage(width, height);
        long genEnd = System.nanoTime();
        System.out.printf("Изображение сгенерировано за %.3f мс%n",
                (genEnd - genStart) / 1_000_000.0);

        // Сохраняем исходное изображение
        String inputPath = OUTPUT_DIR + String.format("input_%dx%d.png", width, height);
        System.out.printf("Сохранение исходного изображения: %s%n", inputPath);
        ImageUtils.saveImage(testImage, inputPath, "png");

        // Массив для хранения времён выполнения
        List<Double> times = new ArrayList<>();

        // Троекратный запуск
        BufferedImage result = null;
        for (int run = 1; run <= RUNS; run++) {
            System.out.printf("%nЗапуск %d/%d:%n", run, RUNS);

            long startTime = System.nanoTime();

            // Основная обработка
            result = processor.processImage(testImage, SHIFT_X, SHIFT_Y);

            long endTime = System.nanoTime();
            double elapsedMs = (endTime - startTime) / 1_000_000.0;
            times.add(elapsedMs);

            System.out.printf("  Общее время запуска %d: %.3f мс%n", run, elapsedMs);

            // Небольшая пауза между запусками для стабилизации GPU
            Thread.sleep(500);
        }

        // Вычисляем среднее время
        double avgTime = times.stream().mapToDouble(Double::doubleValue).average().orElse(0);
        double minTime = times.stream().mapToDouble(Double::doubleValue).min().orElse(0);
        double maxTime = times.stream().mapToDouble(Double::doubleValue).max().orElse(0);

        // Выводим итоги
        System.out.printf("%nИтоги для %dx%d:%n", width, height);
        System.out.printf("  Минимум: %.3f мс%n", minTime);
        System.out.printf("  Максимум: %.3f мс%n", maxTime);
        System.out.printf("  Среднее: %.3f мс%n", avgTime);

        // Форматированная строка для сводной таблицы
        System.out.printf("%n%-20s %-15.3f %-15.3f %-15.3f %-15.3f%n",
                width + "x" + height,
                times.get(0), times.get(1), times.get(2),
                avgTime);

        // Сохраняем результат последнего запуска
        if (result != null) {
            String outputPath = OUTPUT_DIR + String.format("result_%dx%d.png", width, height);
            System.out.printf("Сохранение результата: %s%n", outputPath);
            ImageUtils.saveImage(result, outputPath, "png");
        }
    }
}