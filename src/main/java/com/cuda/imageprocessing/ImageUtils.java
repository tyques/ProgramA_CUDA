package com.cuda.imageprocessing;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.awt.image.DataBufferInt;
import java.io.File;
import java.io.IOException;
import java.util.Random;

/**
 * Утилитный класс для работы с изображениями.
 * Содержит методы загрузки, сохранения и конвертации изображений.
 */
public class ImageUtils {

    /**
     * Загрузка изображения из файла.
     * Конвертирует в формат ARGB для единообразной обработки.
     *
     * @param filePath путь к файлу изображения
     * @return BufferedImage в формате TYPE_INT_ARGB
     * @throws IOException если файл не найден или не может быть прочитан
     */
    public static BufferedImage loadImage(String filePath) throws IOException {
        File file = new File(filePath);
        if (!file.exists()) {
            throw new IOException("Файл не найден: " + filePath);
        }
        BufferedImage original = ImageIO.read(file);
        if (original == null) {
            throw new IOException("Не удалось прочитать изображение: " + filePath);
        }

        // Конвертируем в ARGB для единообразия
        BufferedImage argbImage = new BufferedImage(
                original.getWidth(),
                original.getHeight(),
                BufferedImage.TYPE_INT_ARGB
        );
        Graphics2D g = argbImage.createGraphics();
        g.drawImage(original, 0, 0, null);
        g.dispose();

        return argbImage;
    }

    /**
     * Сохранение изображения в файл.
     *
     * @param image    изображение для сохранения
     * @param filePath путь к файлу назначения
     * @param format   формат изображения (png, jpg, bmp)
     * @throws IOException если сохранение не удалось
     */
    public static void saveImage(BufferedImage image, String filePath, String format)
            throws IOException {
        File outputFile = new File(filePath);
        // Создаём директории если не существуют
        if (outputFile.getParentFile() != null) {
            outputFile.getParentFile().mkdirs();
        }
        boolean success = ImageIO.write(image, format, outputFile);
        if (!success) {
            throw new IOException("Не удалось сохранить изображение в формате: " + format);
        }
    }

    /**
     * Конвертация BufferedImage в массив байт RGBA.
     * Формат: [R, G, B, A, R, G, B, A, ...]
     *
     * @param image исходное изображение
     * @return массив байт в формате RGBA
     */
    public static byte[] imageToRGBABytes(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        byte[] bytes = new byte[width * height * 4];

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = image.getRGB(x, y);
                int idx = (y * width + x) * 4;
                bytes[idx + 0] = (byte) ((pixel >> 16) & 0xFF); // R
                bytes[idx + 1] = (byte) ((pixel >> 8) & 0xFF);  // G
                bytes[idx + 2] = (byte) (pixel & 0xFF);          // B
                bytes[idx + 3] = (byte) ((pixel >> 24) & 0xFF); // A
            }
        }
        return bytes;
    }

    /**
     * Конвертация массива байт RGBA обратно в BufferedImage.
     *
     * @param bytes  массив байт в формате RGBA
     * @param width  ширина изображения
     * @param height высота изображения
     * @return восстановленное изображение
     */
    public static BufferedImage rgbaBytesToImage(byte[] bytes, int width, int height) {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int idx = (y * width + x) * 4;
                int r = bytes[idx + 0] & 0xFF;
                int g = bytes[idx + 1] & 0xFF;
                int b = bytes[idx + 2] & 0xFF;
                int a = bytes[idx + 3] & 0xFF;
                int pixel = (a << 24) | (r << 16) | (g << 8) | b;
                image.setRGB(x, y, pixel);
            }
        }
        return image;
    }

    /**
     * Генерация тестового изображения заданного размера.
     * Создаёт изображение с случайными цветными блоками для тестирования.
     *
     * @param width  ширина изображения
     * @param height высота изображения
     * @return сгенерированное тестовое изображение
     */
//    public static BufferedImage generateTestImage(int width, int height) {
//        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
//        Graphics2D g = image.createGraphics();
//
//        Random random = new Random(42); // Фиксированный seed для воспроизводимости
//
//        // Заливаем фон
//        g.setColor(new Color(100, 150, 200));
//        g.fillRect(0, 0, width, height);
//
//        // Рисуем случайные прямоугольники для создания тестового контента
//        int blockSize = Math.max(50, width / 100);
//        for (int i = 0; i < 500; i++) {
//            int x = random.nextInt(width);
//            int y = random.nextInt(height);
//            int w = random.nextInt(blockSize) + 10;
//            int h = random.nextInt(blockSize) + 10;
//            Color color = new Color(
//                    random.nextInt(256),
//                    random.nextInt(256),
//                    random.nextInt(256)
//            );
//            g.setColor(color);
//            g.fillRect(x, y, w, h);
//        }
//
//        // Рисуем градиент для наглядности
//        for (int x = 0; x < width; x += width / 10) {
//            g.setColor(new Color(
//                    (x * 255) / width,
//                    128,
//                    255 - (x * 255) / width
//            ));
//            g.fillRect(x, height / 2, width / 10, 50);
//        }
//
//        g.dispose();
//        return image;
//    }

    /**
     * Возвращает строку с информацией об изображении.
     *
     * @param image изображение
     * @param name  название изображения
     * @return строка с информацией
     */
    public static String getImageInfo(BufferedImage image, String name) {
        return String.format(
                "Изображение '%s': %dx%d пикселей, тип: %d, размер: %.2f МБ",
                name,
                image.getWidth(),
                image.getHeight(),
                image.getType(),
                (image.getWidth() * image.getHeight() * 4.0) / (1024 * 1024)
        );
    }


    public static BufferedImage generateTestImage(int width, int height) throws IOException {
        BufferedImage image = createImage(width, height);
        return image;
    }

    private static BufferedImage createImage(int width, int height) {
        BufferedImage image = new BufferedImage(
                width,
                height,
                BufferedImage.TYPE_INT_RGB
        );

        Graphics2D g2d = image.createGraphics();
        try {
            setupRenderingHints(g2d);
            drawBackground(g2d, width, height);
            drawShapes(g2d, width, height);
            drawLabel(g2d, width, height);
        } finally {
            g2d.dispose();
        }

        return image;
    }

    private static void setupRenderingHints(Graphics2D g2d) {
        g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                RenderingHints.VALUE_ANTIALIAS_ON);
        g2d.setRenderingHint(RenderingHints.KEY_RENDERING,
                RenderingHints.VALUE_RENDER_QUALITY);
    }

    private static void drawBackground(Graphics2D g2d, int width, int height) {
        GradientPaint gradient = new GradientPaint(
                0, 0, Color.BLUE,
                width, height, Color.RED
        );
        g2d.setPaint(gradient);
        g2d.fillRect(0, 0, width, height);
    }

    private static void drawShapes(Graphics2D g2d, int width, int height) {
        int w = width;
        int h = height;

        g2d.setColor(Color.YELLOW);
        g2d.fillOval(w / 4, h / 4, w / 2, h / 2);

        g2d.setColor(Color.GREEN);
        g2d.fillRect(w / 3, h / 3, w / 3, h / 3);
    }

    private static void drawLabel(Graphics2D g2d, int width, int height) {
        g2d.setColor(Color.WHITE);
        g2d.setFont(new Font("Arial", Font.BOLD, 48));
        String label = width + "x" + height;
        g2d.drawString(label, 50, 100);
    }
}