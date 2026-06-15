package com.example.notereader.ocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class OcrResult(
    val text: String,
    val lineCount: Int,
    val fragmentCount: Int
)

data class OcrDebugResult(
    val bitmap: Bitmap,
    val lineCount: Int,
    val fragmentCount: Int
)

class OcrEngine(private val context: Context) {
    private val chars: List<String> = loadCharset()
    private val interpreter: Interpreter = Interpreter(loadModel(), Interpreter.Options().setNumThreads(4))

    fun recognize(bitmap: Bitmap): OcrResult {
        val paper = cropToPaperArea(bitmap)
        val page = cropToPrimaryPageArea(paper)
        try {
            val lines = segmentTextLines(page)
            var fragmentCount = 0
            val recognizedLines = lines.mapNotNull { line ->
                try {
                    val recognizedLine = recognizeTextLine(line)
                    fragmentCount += recognizedLine.fragmentCount
                    recognizedLine.text.trim().ifBlank { null }
                } finally {
                    if (line !== page) {
                        line.recycle()
                    }
                }
            }
            val segmentedText = recognizedLines.joinToString("\n")
            val mergedText = if (lines.size <= 3) {
                recognizeMergedTextRegion(page).trim()
            } else {
                ""
            }
            val selectedText = chooseRecognitionText(segmentedText, mergedText, recognizedLines, lines.size)
            return OcrResult(
                text = normalizeMixedCase(selectedText),
                lineCount = lines.size,
                fragmentCount = fragmentCount
            )
        } finally {
            if (page !== bitmap) {
                page.recycle()
            }
            if (paper !== bitmap && paper !== page) {
                paper.recycle()
            }
        }
    }

    private fun recognizeTextLine(bitmap: Bitmap): RecognizedLine {
        val fragments = splitLineIntoWordFragments(bitmap)
        if (fragments.size <= 1) {
            return RecognizedLine(recognizeLine(bitmap), 1)
        }

        val fragmentText = fragments.mapNotNull { fragment ->
            try {
                recognizeLine(fragment).trim().ifBlank { null }
            } finally {
                fragment.recycle()
            }
        }.joinToString(" ")

        val shouldTryWholeLine = bitmap.width <= bitmap.height * 9
        val wholeLineText = if (shouldTryWholeLine) recognizeLine(bitmap).trim() else ""
        val text = if (wholeLineText.isNotBlank() && textScore(wholeLineText) >= textScore(fragmentText)) {
            wholeLineText
        } else {
            fragmentText
        }
        return RecognizedLine(text, fragments.size)
    }

    private fun recognizeLine(bitmap: Bitmap): String {
        val inputShape = interpreter.getInputTensor(0).shape()
        val outputShape = interpreter.getOutputTensor(0).shape()
        val imageHeight = inputShape[1]
        val imageWidth = inputShape[2]
        val timeSteps = outputShape[1]
        val classes = outputShape[2]

        val input = Array(1) {
            Array(imageHeight) {
                Array(imageWidth) {
                    FloatArray(1)
                }
            }
        }
        fillInput(bitmap, input, imageWidth, imageHeight)

        val output = Array(1) {
            Array(timeSteps) {
                FloatArray(classes)
            }
        }
        synchronized(interpreter) {
            interpreter.run(input, output)
        }
        return ctcGreedyDecode(output[0]).trim()
    }

    fun createDebugImage(bitmap: Bitmap): OcrDebugResult {
        val paper = cropToPaperArea(bitmap)
        val page = cropToPrimaryPageArea(paper)
        try {
            val lines = segmentTextLines(page)
            try {
                val sheet = buildDebugSheet(page, lines)
                return OcrDebugResult(
                    bitmap = sheet.bitmap,
                    lineCount = lines.size,
                    fragmentCount = sheet.fragmentCount
                )
            } finally {
                lines.forEach { line ->
                    if (line !== page) {
                        line.recycle()
                    }
                }
            }
        } finally {
            if (page !== bitmap) {
                page.recycle()
            }
            if (paper !== bitmap && paper !== page) {
                paper.recycle()
            }
        }
    }

    fun close() {
        interpreter.close()
    }

    private fun loadModel(): MappedByteBuffer {
        val assetFileDescriptor = context.assets.openFd("model.tflite")
        FileInputStream(assetFileDescriptor.fileDescriptor).use { input ->
            return input.channel.map(
                FileChannel.MapMode.READ_ONLY,
                assetFileDescriptor.startOffset,
                assetFileDescriptor.declaredLength
            )
        }
    }

    private fun loadCharset(): List<String> {
        val json = context.assets.open("charset.json").bufferedReader().use { it.readText() }
        val array = JSONObject(json).getJSONArray("chars")
        return List(array.length()) { index -> array.getString(index) }
    }

    private fun fillInput(
        source: Bitmap,
        input: Array<Array<Array<FloatArray>>>,
        targetWidth: Int,
        targetHeight: Int
    ) {
        val enhanced = enhanceForRecognition(source)
        val prepared = resizeWithPadding(enhanced, targetWidth, targetHeight)
        if (enhanced !== source) {
            enhanced.recycle()
        }
        for (y in 0 until targetHeight) {
            for (x in 0 until targetWidth) {
                val pixel = prepared.getPixel(x, y)
                val gray = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
                input[0][y][x][0] = gray.toFloat() / 255f
            }
        }
        if (targetHeight >= 128) {
            applyAdaptiveThresholdInput(input, targetWidth, targetHeight)
        }
        prepared.recycle()
    }

    private fun resizeWithPadding(source: Bitmap, targetWidth: Int, targetHeight: Int): Bitmap {
        val scaleByHeight = targetHeight.toFloat() / source.height.toFloat()
        var scaledWidth = max(1, (source.width * scaleByHeight).toInt())
        var scaledHeight = targetHeight
        if (scaledWidth > targetWidth) {
            val scaleByWidth = targetWidth.toFloat() / scaledWidth.toFloat()
            scaledWidth = targetWidth
            scaledHeight = max(1, (targetHeight * scaleByWidth).toInt())
        }

        val scaled = Bitmap.createScaledBitmap(source, scaledWidth, scaledHeight, true)
        val output = Bitmap.createBitmap(targetWidth, targetHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(Color.WHITE)
        val left = 0f
        val top = ((targetHeight - scaledHeight) / 2f)
        canvas.drawBitmap(scaled, left, top, Paint(Paint.FILTER_BITMAP_FLAG))
        if (scaled != source) {
            scaled.recycle()
        }
        return output
    }

    private fun enhanceForRecognition(source: Bitmap): Bitmap {
        val width = source.width
        val height = source.height
        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, 0, 0, width, height)
        val histogram = IntArray(256)
        val grays = IntArray(pixels.size)
        for (index in pixels.indices) {
            val pixel = pixels[index]
            val gray = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
            grays[index] = gray
            histogram[gray]++
        }

        val low = percentile(histogram, 0.02f)
        var high = percentile(histogram, 0.92f)
        if (high - low < 35) {
            high = min(255, low + 35)
        }

        val outputPixels = IntArray(pixels.size)
        for (index in grays.indices) {
            val normalized = (((grays[index] - low).toFloat() / (high - low).toFloat()) * 255f)
                .roundToInt()
                .coerceIn(0, 255)
            outputPixels[index] = Color.rgb(normalized, normalized, normalized)
        }
        return Bitmap.createBitmap(outputPixels, width, height, Bitmap.Config.ARGB_8888)
    }

    private fun applyAdaptiveThresholdInput(
        input: Array<Array<Array<FloatArray>>>,
        width: Int,
        height: Int
    ) {
        val integral = IntArray((width + 1) * (height + 1))
        for (y in 0 until height) {
            var rowSum = 0
            for (x in 0 until width) {
                val value = (input[0][y][x][0] * 255f).roundToInt().coerceIn(0, 255)
                rowSum += value
                integral[(y + 1) * (width + 1) + x + 1] = integral[y * (width + 1) + x + 1] + rowSum
            }
        }

        val radius = max(7, min(width, height) / 12)
        val offset = 10
        for (y in 0 until height) {
            val top = max(0, y - radius)
            val bottom = min(height - 1, y + radius)
            for (x in 0 until width) {
                val left = max(0, x - radius)
                val right = min(width - 1, x + radius)
                val area = (right - left + 1) * (bottom - top + 1)
                val sum = integral[(bottom + 1) * (width + 1) + right + 1] -
                    integral[top * (width + 1) + right + 1] -
                    integral[(bottom + 1) * (width + 1) + left] +
                    integral[top * (width + 1) + left]
                val localMean = sum / area
                val value = (input[0][y][x][0] * 255f).roundToInt()
                input[0][y][x][0] = if (value < localMean - offset) 0f else 1f
            }
        }
    }

    private fun segmentTextLines(source: Bitmap): List<Bitmap> {
        val analysis = downscaleForAnalysis(source)
        val width = analysis.width
        val height = analysis.height
        val pixels = IntArray(width * height)
        analysis.getPixels(pixels, 0, width, 0, 0, width, height)
        val grays = IntArray(pixels.size)
        val histogram = IntArray(256)

        for (index in pixels.indices) {
            val pixel = pixels[index]
            val gray = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
            grays[index] = gray
            histogram[gray]++
        }

        val inkThreshold = otsuThreshold(histogram).coerceIn(70, 110)
        val minimumRowInk = max(3, width / 180)
        val mergeGap = max(3, height / 180)
        val minimumLineHeight = max(6, height / 150)
        val rowInk = IntArray(height)
        for (y in 0 until height) {
            var count = 0
            for (x in 0 until width) {
                if (grays[y * width + x] <= inkThreshold) {
                    count++
                }
            }
            rowInk[y] = count
        }

        val rawBands = mutableListOf<IntRange>()
        var start = -1
        var lastInk = -1
        for (y in 0 until height) {
            if (rowInk[y] >= minimumRowInk) {
                if (start < 0) {
                    start = y
                }
                lastInk = y
            } else if (start >= 0 && y - lastInk > mergeGap) {
                if (lastInk - start + 1 >= minimumLineHeight) {
                    rawBands += start..lastInk
                }
                start = -1
                lastInk = -1
            }
        }
        if (start >= 0 && lastInk - start + 1 >= minimumLineHeight) {
            rawBands += start..lastInk
        }
        val bands = mergeNearbyBands(rawBands, height)
        val bandStats = bands.mapNotNull { band ->
            var left = width
            var right = -1
            var inkPixels = 0
            for (y in band) {
                for (x in 0 until width) {
                    if (grays[y * width + x] <= inkThreshold) {
                        left = min(left, x)
                        right = max(right, x)
                        inkPixels++
                    }
                }
            }
            if (right < left) {
                null
            } else {
                TextBand(band, left, right, inkPixels)
            }
        }.filterNot { band ->
            isLikelyNotebookRule(band, width, height) || isLikelyPaperEdgeOrShadow(band, width, height)
        }
        val largestWidth = bandStats.maxOfOrNull(TextBand::width) ?: 0
        val largestHeight = bandStats.maxOfOrNull(TextBand::height) ?: 0
        val largestInkPixels = bandStats.maxOfOrNull(TextBand::inkPixels) ?: 0
        val substantialBands = bandStats.filter { band ->
            band.width >= max(10, largestWidth / 35) &&
                band.height >= max(5, largestHeight / 10) &&
                band.inkPixels >= max(10, largestInkPixels / 80)
        }.ifEmpty {
            listOfNotNull(bandStats.maxByOrNull(TextBand::inkPixels))
        }

        val lineBitmaps = substantialBands.map { band ->
            val horizontalMargin = max(18, band.width / 18)
            val verticalMargin = max(8, band.height / 3)
            val cropLeft = max(0, band.left - horizontalMargin)
            val cropTop = max(0, band.rows.first - verticalMargin)
            val cropRight = min(width, band.right + horizontalMargin + 1)
            val cropBottom = min(height, band.rows.last + verticalMargin + 1)
            val cropped = Bitmap.createBitmap(
                analysis,
                cropLeft,
                cropTop,
                cropRight - cropLeft,
                cropBottom - cropTop
            )
            val independent = cropped.copy(Bitmap.Config.ARGB_8888, false)
            if (cropped !== analysis) {
                cropped.recycle()
            }
            independent
        }

        if (analysis !== source) {
            analysis.recycle()
        }

        if (!shouldTryNotebookPageSegmentation(source)) {
            return lineBitmaps.ifEmpty { listOf(source) }
        }

        val notebookLineBitmaps = segmentNotebookPageTextLines(source)
        if (notebookLineBitmaps.isEmpty()) {
            return lineBitmaps.ifEmpty { listOf(source) }
        }

        val notebookLooksBetter = lineBitmaps.size < 6 || notebookLineBitmaps.size >= lineBitmaps.size + 3
        return if (notebookLooksBetter) {
            lineBitmaps.forEach { line ->
                if (line !== source) {
                    line.recycle()
                }
            }
            notebookLineBitmaps
        } else {
            notebookLineBitmaps.forEach { line -> line.recycle() }
            lineBitmaps.ifEmpty { listOf(source) }
        }
    }

    private fun shouldTryNotebookPageSegmentation(source: Bitmap): Boolean {
        return source.width >= 420 &&
            source.height >= 600 &&
            source.height >= source.width * 3 / 4
    }

    private fun segmentNotebookPageTextLines(source: Bitmap): List<Bitmap> {
        val analysis = downscaleForAnalysis(source)
        val width = analysis.width
        val height = analysis.height
        val pixels = IntArray(width * height)
        analysis.getPixels(pixels, 0, width, 0, 0, width, height)
        val grays = IntArray(pixels.size)
        for (index in pixels.indices) {
            val pixel = pixels[index]
            grays[index] = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
        }

        val inkMask = buildLocalInkMask(
            grays = grays,
            width = width,
            height = height,
            radius = max(12, min(width, height) / 55),
            offset = 22,
            maxInkGray = 195
        )
        val rowInk = IntArray(height)
        for (y in 0 until height) {
            var count = 0
            for (x in 0 until width) {
                if (inkMask[y * width + x]) {
                    count++
                }
            }
            rowInk[y] = count
        }

        val smoothWindow = oddAtLeast(max(7, height / 95), 7)
        val smoothedRows = smoothCounts(rowInk, smoothWindow)
        val threshold = max(
            percentileOfValues(smoothedRows, 0.72f),
            percentileOfValues(smoothedRows, 0.50f) + max(5, width / 180)
        )
        val mergeGap = max(7, height / 135)
        val minimumLineHeight = max(7, height / 170)
        val rawBands = mutableListOf<IntRange>()
        var start = -1
        var lastInk = -1
        for (y in 0 until height) {
            if (smoothedRows[y] >= threshold) {
                if (start < 0) {
                    start = y
                }
                lastInk = y
            } else if (start >= 0 && y - lastInk > mergeGap) {
                if (lastInk - start + 1 >= minimumLineHeight) {
                    rawBands += start..lastInk
                }
                start = -1
                lastInk = -1
            }
        }
        if (start >= 0 && lastInk - start + 1 >= minimumLineHeight) {
            rawBands += start..lastInk
        }

        val lines = rawBands.mapNotNull { band ->
            val verticalMargin = max(7, min(18, height / 95))
            val expandedTop = max(0, band.first - verticalMargin)
            val expandedBottom = min(height - 1, band.last + verticalMargin)
            var left = width
            var right = -1
            var inkPixels = 0
            for (y in expandedTop..expandedBottom) {
                for (x in 0 until width) {
                    if (inkMask[y * width + x]) {
                        left = min(left, x)
                        right = max(right, x)
                        inkPixels++
                    }
                }
            }
            if (right < left) {
                return@mapNotNull null
            }

            val bandWidth = right - left + 1
            val bandHeight = expandedBottom - expandedTop + 1
            val nearTop = expandedTop <= max(8, height / 45)
            val nearBottom = expandedBottom >= height - max(8, height / 45)
            val tooWideEdge = bandWidth >= width * 4 / 5 && (nearTop || nearBottom)
            val tooSmall = bandWidth < max(28, width / 28) || inkPixels < max(20, bandWidth / 4)
            val tooTall = bandHeight > height / 6
            if (tooWideEdge || tooSmall || tooTall) {
                return@mapNotNull null
            }

            val horizontalMargin = max(16, bandWidth / 18)
            val cropLeft = max(0, left - horizontalMargin)
            val cropRight = min(width, right + horizontalMargin + 1)
            val cropped = Bitmap.createBitmap(
                analysis,
                cropLeft,
                expandedTop,
                cropRight - cropLeft,
                bandHeight
            )
            val independent = cropped.copy(Bitmap.Config.ARGB_8888, false)
            if (cropped !== analysis) {
                cropped.recycle()
            }
            independent
        }

        if (analysis !== source) {
            analysis.recycle()
        }
        return lines
    }

    private fun splitLineIntoWordFragments(source: Bitmap): List<Bitmap> {
        val width = source.width
        val height = source.height
        if (width < height * 2) {
            return listOf(source)
        }

        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, 0, 0, width, height)
        val grays = IntArray(pixels.size)
        for (index in pixels.indices) {
            val pixel = pixels[index]
            grays[index] = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
        }

        val inkMask = buildLocalInkMask(
            grays = grays,
            width = width,
            height = height,
            radius = max(8, height / 5),
            offset = 18,
            maxInkGray = 175
        )
        val columnInk = IntArray(width)
        for (x in 0 until width) {
            var count = 0
            for (y in 0 until height) {
                if (inkMask[y * width + x]) {
                    count++
                }
            }
            columnInk[x] = count
        }
        val smoothedColumnInk = smoothCounts(columnInk, oddAtLeast(max(3, height / 8), 3))
        val minimumColumnInk = max(2, height / 12)

        val rawRuns = mutableListOf<IntRange>()
        var start = -1
        var lastInk = -1
        for (x in 0 until width) {
            if (smoothedColumnInk[x] >= minimumColumnInk) {
                if (start < 0) {
                    start = x
                }
                lastInk = x
            } else if (start >= 0 && x - lastInk > max(3, height / 16)) {
                rawRuns += start..lastInk
                start = -1
                lastInk = -1
            }
        }
        if (start >= 0) {
            rawRuns += start..lastInk
        }
        if (rawRuns.size <= 1) {
            return listOf(source)
        }

        val wordGap = max(18, height / 3)
        val wordRuns = mutableListOf<IntRange>()
        for (run in rawRuns) {
            val runWidth = run.last - run.first + 1
            if (runWidth < max(3, height / 28)) {
                continue
            }
            if (wordRuns.isEmpty()) {
                wordRuns += run
                continue
            }
            val previous = wordRuns.last()
            val gap = run.first - previous.last - 1
            if (gap <= wordGap) {
                wordRuns[wordRuns.lastIndex] = previous.first..run.last
            } else {
                wordRuns += run
            }
        }

        val meaningfulRuns = wordRuns.filter { run ->
            run.last - run.first + 1 >= max(8, height / 6)
        }
        if (meaningfulRuns.size <= 1) {
            return listOf(source)
        }

        return meaningfulRuns.map { run ->
            val margin = max(6, height / 8)
            val left = max(0, run.first - margin)
            val right = min(width, run.last + margin + 1)
            val cropped = Bitmap.createBitmap(source, left, 0, right - left, height)
            val independent = cropped.copy(Bitmap.Config.ARGB_8888, false)
            if (cropped !== source) {
                cropped.recycle()
            }
            independent
        }
    }

    private fun buildDebugSheet(page: Bitmap, lines: List<Bitmap>): DebugSheet {
        val entries = lines.map { line ->
            DebugLineEntry(line, splitLineIntoWordFragments(line))
        }
        try {
            val sheetWidth = max(DEBUG_SHEET_MIN_WIDTH, min(DEBUG_SHEET_MAX_WIDTH, page.width))
            val margin = 18
            val gap = 12
            val contentWidth = sheetWidth - margin * 2
            val pageSize = debugBitmapSize(page, contentWidth, DEBUG_PAGE_MAX_HEIGHT)

            var sheetHeight = margin + DEBUG_TEXT_HEIGHT + pageSize.height + gap
            for (entry in entries) {
                val lineSize = debugBitmapSize(entry.line, contentWidth, DEBUG_LINE_MAX_HEIGHT)
                sheetHeight += DEBUG_TEXT_HEIGHT + lineSize.height + gap
                if (entry.fragments.size > 1) {
                    sheetHeight += debugFragmentRowsHeight(entry.fragments, contentWidth, gap) + gap
                }
            }
            sheetHeight = max(sheetHeight + margin, 1)

            val output = Bitmap.createBitmap(sheetWidth, sheetHeight, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(output)
            canvas.drawColor(Color.WHITE)

            val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(25, 25, 25)
                textSize = 26f
            }
            val pagePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(80, 80, 80)
                style = Paint.Style.STROKE
                strokeWidth = 3f
            }
            val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(220, 20, 60)
                style = Paint.Style.STROKE
                strokeWidth = 4f
            }
            val fragmentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(0, 95, 210)
                style = Paint.Style.STROKE
                strokeWidth = 4f
            }

            var y = margin
            canvas.drawText("Страница после обрезки", margin.toFloat(), (y + 24).toFloat(), textPaint)
            y += DEBUG_TEXT_HEIGHT
            val pageRect = drawDebugBitmap(canvas, page, margin, y, pageSize)
            canvas.drawRect(pageRect, pagePaint)
            y += pageSize.height + gap

            for ((index, entry) in entries.withIndex()) {
                val lineSize = debugBitmapSize(entry.line, contentWidth, DEBUG_LINE_MAX_HEIGHT)
                canvas.drawText(
                    "Строка ${index + 1}: фрагментов ${entry.fragments.size}",
                    margin.toFloat(),
                    (y + 24).toFloat(),
                    textPaint
                )
                y += DEBUG_TEXT_HEIGHT
                val lineRect = drawDebugBitmap(canvas, entry.line, margin, y, lineSize)
                canvas.drawRect(lineRect, linePaint)
                y += lineSize.height + gap

                if (entry.fragments.size > 1) {
                    y += drawDebugFragments(canvas, entry.fragments, margin, y, contentWidth, gap, fragmentPaint)
                    y += gap
                }
            }

            val fragmentCount = entries.sumOf { entry -> max(1, entry.fragments.size) }
            return DebugSheet(output, fragmentCount)
        } finally {
            entries.forEach { entry ->
                entry.fragments.forEach { fragment ->
                    if (fragment !== entry.line) {
                        fragment.recycle()
                    }
                }
            }
        }
    }

    private fun debugFragmentRowsHeight(fragments: List<Bitmap>, contentWidth: Int, gap: Int): Int {
        var x = 0
        var rowHeight = 0
        var totalHeight = 0
        for (fragment in fragments) {
            val size = debugBitmapSize(fragment, contentWidth, DEBUG_FRAGMENT_MAX_HEIGHT)
            if (x > 0 && x + size.width > contentWidth) {
                totalHeight += rowHeight + gap
                x = 0
                rowHeight = 0
            }
            x += size.width + gap
            rowHeight = max(rowHeight, size.height)
        }
        return totalHeight + rowHeight
    }

    private fun drawDebugFragments(
        canvas: Canvas,
        fragments: List<Bitmap>,
        margin: Int,
        top: Int,
        contentWidth: Int,
        gap: Int,
        paint: Paint
    ): Int {
        var x = margin
        var y = top
        var rowHeight = 0
        for (fragment in fragments) {
            val size = debugBitmapSize(fragment, contentWidth, DEBUG_FRAGMENT_MAX_HEIGHT)
            if (x > margin && x + size.width > margin + contentWidth) {
                y += rowHeight + gap
                x = margin
                rowHeight = 0
            }
            val rect = drawDebugBitmap(canvas, fragment, x, y, size)
            canvas.drawRect(rect, paint)
            x += size.width + gap
            rowHeight = max(rowHeight, size.height)
        }
        return y + rowHeight - top
    }

    private fun drawDebugBitmap(
        canvas: Canvas,
        bitmap: Bitmap,
        left: Int,
        top: Int,
        size: DebugBitmapSize
    ): RectF {
        val rect = RectF(
            left.toFloat(),
            top.toFloat(),
            (left + size.width).toFloat(),
            (top + size.height).toFloat()
        )
        canvas.drawBitmap(bitmap, null, rect, null)
        return rect
    }

    private fun debugBitmapSize(bitmap: Bitmap, maxWidth: Int, maxHeight: Int): DebugBitmapSize {
        val scale = min(
            maxWidth.toFloat() / max(1, bitmap.width).toFloat(),
            maxHeight.toFloat() / max(1, bitmap.height).toFloat()
        ).coerceAtLeast(0.05f)
        return DebugBitmapSize(
            width = max(1, (bitmap.width * scale).roundToInt()),
            height = max(1, (bitmap.height * scale).roundToInt())
        )
    }

    private fun buildLocalInkMask(
        grays: IntArray,
        width: Int,
        height: Int,
        radius: Int,
        offset: Int,
        maxInkGray: Int
    ): BooleanArray {
        val integral = IntArray((width + 1) * (height + 1))
        for (y in 0 until height) {
            var rowSum = 0
            for (x in 0 until width) {
                rowSum += grays[y * width + x]
                integral[(y + 1) * (width + 1) + x + 1] = integral[y * (width + 1) + x + 1] + rowSum
            }
        }

        val mask = BooleanArray(width * height)
        for (y in 0 until height) {
            val top = max(0, y - radius)
            val bottom = min(height - 1, y + radius)
            for (x in 0 until width) {
                val left = max(0, x - radius)
                val right = min(width - 1, x + radius)
                val area = (right - left + 1) * (bottom - top + 1)
                val sum = integral[(bottom + 1) * (width + 1) + right + 1] -
                    integral[top * (width + 1) + right + 1] -
                    integral[(bottom + 1) * (width + 1) + left] +
                    integral[top * (width + 1) + left]
                val localMean = sum / area
                val value = grays[y * width + x]
                mask[y * width + x] = value < localMean - offset && value <= maxInkGray
            }
        }
        return mask
    }

    private fun isLikelyNotebookRule(band: TextBand, imageWidth: Int, imageHeight: Int): Boolean {
        val veryThin = band.height <= max(2, imageHeight / 450)
        val almostFullWidth = band.width >= imageWidth * 3 / 4
        val tooFewInkPixelsForText = band.inkPixels <= band.width * max(1, band.height)
        return veryThin && almostFullWidth && tooFewInkPixelsForText
    }

    private fun isLikelyPaperEdgeOrShadow(band: TextBand, imageWidth: Int, imageHeight: Int): Boolean {
        val nearTop = band.rows.first <= max(4, imageHeight / 35)
        val nearBottom = band.rows.last >= imageHeight - max(4, imageHeight / 35)
        val wide = band.width >= imageWidth / 2
        val dense = band.density >= 0.12
        return (nearTop || nearBottom) && wide && (dense || band.width >= imageWidth * 3 / 4)
    }

    private fun mergeNearbyBands(bands: List<IntRange>, imageHeight: Int): List<IntRange> {
        if (bands.size <= 1) {
            return bands
        }
        val merged = mutableListOf<IntRange>()
        val minimumGap = max(6, imageHeight / 160)
        for (band in bands) {
            if (merged.isEmpty()) {
                merged += band
                continue
            }
            val previous = merged.last()
            val previousHeight = previous.last - previous.first + 1
            val bandHeight = band.last - band.first + 1
            val gap = band.first - previous.last - 1
            val fragmentGap = max(minimumGap, min(previousHeight, bandHeight) / 2)
            if (gap <= fragmentGap) {
                merged[merged.lastIndex] = previous.first..band.last
            } else {
                merged += band
            }
        }
        return merged
    }

    private fun downscaleForAnalysis(source: Bitmap): Bitmap {
        val maxDimension = max(source.width, source.height)
        if (maxDimension <= ANALYSIS_MAX_DIMENSION) {
            return source
        }
        val scale = ANALYSIS_MAX_DIMENSION.toFloat() / maxDimension.toFloat()
        val width = max(1, (source.width * scale).roundToInt())
        val height = max(1, (source.height * scale).roundToInt())
        return Bitmap.createScaledBitmap(source, width, height, true)
    }

    private fun cropToPaperArea(source: Bitmap): Bitmap {
        val analysis = downscaleForAnalysis(source)
        val width = analysis.width
        val height = analysis.height
        val pixels = IntArray(width * height)
        analysis.getPixels(pixels, 0, width, 0, 0, width, height)
        val histogram = IntArray(256)
        val grays = IntArray(pixels.size)
        for (index in pixels.indices) {
            val pixel = pixels[index]
            val gray = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
            grays[index] = gray
            histogram[gray]++
        }

        val paperThreshold = (percentile(histogram, 0.60f) - 25).coerceIn(115, 175)
        val rowBright = IntArray(height)
        val columnBright = IntArray(width)
        for (y in 0 until height) {
            var count = 0
            for (x in 0 until width) {
                if (grays[y * width + x] >= paperThreshold) {
                    count++
                    columnBright[x]++
                }
            }
            rowBright[y] = count
        }

        val minRowBright = max(8, (width * 0.35f).roundToInt())
        val minColumnBright = max(8, (height * 0.18f).roundToInt())
        val top = firstSustainedIndex(rowBright, minRowBright, max(6, height / 120))
        val bottom = lastSustainedIndex(rowBright, minRowBright, max(6, height / 120))
        val left = firstSustainedIndex(columnBright, minColumnBright, max(6, width / 120))
        val right = lastSustainedIndex(columnBright, minColumnBright, max(6, width / 120))

        if (top == null || bottom == null || left == null || right == null || bottom <= top || right <= left) {
            return analysis
        }

        val cropWidth = right - left + 1
        val cropHeight = bottom - top + 1
        val coversAlmostEverything = cropWidth >= width * 95 / 100 && cropHeight >= height * 95 / 100
        val tooSmall = cropWidth < width / 3 || cropHeight < height / 3
        if (coversAlmostEverything || tooSmall) {
            return analysis
        }

        val margin = max(4, min(width, height) / 120)
        val cropLeft = max(0, left - margin)
        val cropTop = max(0, top - margin)
        val cropRight = min(width, right + margin + 1)
        val cropBottom = min(height, bottom + margin + 1)
        val cropped = Bitmap.createBitmap(analysis, cropLeft, cropTop, cropRight - cropLeft, cropBottom - cropTop)
        val independent = cropped.copy(Bitmap.Config.ARGB_8888, false)
        if (cropped !== analysis) {
            cropped.recycle()
        }
        if (analysis !== source) {
            analysis.recycle()
        }
        return independent
    }

    private fun cropToPrimaryPageArea(source: Bitmap): Bitmap {
        val width = source.width
        val height = source.height
        if (width < 600 || height < 600) {
            return source
        }

        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, 0, 0, width, height)
        val columnGray = IntArray(width)
        for (x in 0 until width) {
            var sum = 0
            for (y in 0 until height) {
                val pixel = pixels[y * width + x]
                sum += ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
            }
            columnGray[x] = sum / height
        }

        val smoothed = smoothCounts(columnGray, oddAtLeast(max(15, width / 40), 15))
        val searchStart = width * 65 / 100
        val searchEnd = width * 93 / 100
        if (searchEnd <= searchStart) {
            return source
        }

        var seamX = searchStart
        var seamValue = smoothed[searchStart]
        for (x in searchStart..searchEnd) {
            if (smoothed[x] < seamValue) {
                seamValue = smoothed[x]
                seamX = x
            }
        }

        val sideWindow = max(20, width / 18)
        val leftMean = averageRange(smoothed, max(0, seamX - sideWindow * 2), max(0, seamX - sideWindow))
        val rightMean = averageRange(smoothed, min(width - 1, seamX + sideWindow), min(width - 1, seamX + sideWindow * 2))
        val rightPartWidth = width - seamX
        val strongDarkSeam = seamValue + 22 < min(leftMean, rightMean)
        val rightPartLooksLikeNeighborPage = rightPartWidth in (width / 12)..(width / 3)
        if (!strongDarkSeam || !rightPartLooksLikeNeighborPage) {
            return source
        }

        val cropRight = max(width / 2, seamX - max(10, width / 45))
        val cropped = Bitmap.createBitmap(source, 0, 0, cropRight, height)
        val independent = cropped.copy(Bitmap.Config.ARGB_8888, false)
        if (cropped !== source) {
            cropped.recycle()
        }
        return independent
    }

    private fun firstSustainedIndex(values: IntArray, minimum: Int, window: Int): Int? {
        if (values.isEmpty() || window > values.size) {
            return null
        }
        for (index in 0..(values.size - window)) {
            var total = 0
            for (offset in 0 until window) {
                if (values[index + offset] >= minimum) {
                    total++
                }
            }
            if (total * 3 >= window * 2) {
                return index
            }
        }
        return null
    }

    private fun lastSustainedIndex(values: IntArray, minimum: Int, window: Int): Int? {
        if (values.isEmpty() || window > values.size) {
            return null
        }
        for (index in values.size - window downTo 0) {
            var total = 0
            for (offset in 0 until window) {
                if (values[index + offset] >= minimum) {
                    total++
                }
            }
            if (total * 3 >= window * 2) {
                return index + window - 1
            }
        }
        return null
    }

    private fun smoothCounts(values: IntArray, window: Int): IntArray {
        if (values.isEmpty()) {
            return values
        }
        val radius = max(0, window / 2)
        val smoothed = IntArray(values.size)
        var sum = 0
        var left = 0
        var right = -1
        for (index in values.indices) {
            val targetRight = min(values.lastIndex, index + radius)
            while (right < targetRight) {
                right++
                sum += values[right]
            }
            val targetLeft = max(0, index - radius)
            while (left < targetLeft) {
                sum -= values[left]
                left++
            }
            smoothed[index] = sum / max(1, right - left + 1)
        }
        return smoothed
    }

    private fun percentileOfValues(values: IntArray, percentile: Float): Int {
        if (values.isEmpty()) {
            return 0
        }
        val sorted = values.copyOf()
        sorted.sort()
        val index = ((sorted.size - 1) * percentile).roundToInt().coerceIn(0, sorted.lastIndex)
        return sorted[index]
    }

    private fun averageRange(values: IntArray, start: Int, end: Int): Int {
        if (values.isEmpty()) {
            return 0
        }
        val safeStart = start.coerceIn(0, values.lastIndex)
        val safeEnd = end.coerceIn(0, values.lastIndex)
        if (safeEnd < safeStart) {
            return values[safeStart]
        }
        var sum = 0
        for (index in safeStart..safeEnd) {
            sum += values[index]
        }
        return sum / max(1, safeEnd - safeStart + 1)
    }

    private fun oddAtLeast(value: Int, minimum: Int): Int {
        val base = max(value, minimum)
        return if (base % 2 == 0) base + 1 else base
    }

    private fun looksFragmented(lines: List<String>): Boolean {
        if (lines.size <= 1) {
            return false
        }
        val shortLines = lines.count { line -> line.count(Char::isLetterOrDigit) <= 3 }
        return shortLines * 2 >= lines.size
    }

    private fun chooseRecognitionText(
        segmentedText: String,
        mergedText: String,
        recognizedLines: List<String>,
        lineCount: Int
    ): String {
        if (mergedText.isBlank()) {
            return segmentedText
        }
        if (segmentedText.isBlank()) {
            return mergedText
        }

        val segmentedScore = textScore(segmentedText)
        val mergedScore = textScore(mergedText)
        val segmentedChars = segmentedText.count(Char::isLetterOrDigit)
        val mergedChars = mergedText.count(Char::isLetterOrDigit)

        if (lineCount <= 2 && mergedScore >= segmentedScore) {
            return mergedText
        }
        if (looksFragmented(recognizedLines) && mergedChars > segmentedChars) {
            return mergedText
        }
        return segmentedText
    }

    private fun recognizeMergedTextRegion(source: Bitmap): String {
        val merged = cropToInkBounds(source) ?: return ""
        val candidates = if (merged.height > merged.width) {
            listOf(rotateCopy(merged, 90f), rotateCopy(merged, 270f))
        } else {
            listOf(merged)
        }
        if (merged !in candidates) {
            merged.recycle()
        }
        return candidates.map { candidate ->
            try {
                recognizeLine(candidate).trim()
            } finally {
                candidate.recycle()
            }
        }.maxByOrNull(::textScore).orEmpty()
    }

    private fun cropToInkBounds(source: Bitmap): Bitmap? {
        val analysis = downscaleForAnalysis(source)
        val width = analysis.width
        val height = analysis.height
        val pixels = IntArray(width * height)
        analysis.getPixels(pixels, 0, width, 0, 0, width, height)
        val histogram = IntArray(256)
        val grays = IntArray(pixels.size)
        for (index in pixels.indices) {
            val pixel = pixels[index]
            val gray = ((Color.red(pixel) * 0.299f) + (Color.green(pixel) * 0.587f) + (Color.blue(pixel) * 0.114f)).toInt()
            grays[index] = gray
            histogram[gray]++
        }
        val inkThreshold = otsuThreshold(histogram).coerceIn(70, 110)
        val bands = textBandsFromInkRows(grays, width, height, inkThreshold)
            .filterNot { band ->
                isLikelyNotebookRule(band, width, height) || isLikelyPaperEdgeOrShadow(band, width, height)
            }
        var left = width
        var right = -1
        var top = height
        var bottom = -1
        for (band in bands) {
            left = min(left, band.left)
            right = max(right, band.right)
            top = min(top, band.rows.first)
            bottom = max(bottom, band.rows.last)
        }
        if (right < left || bottom < top) {
            if (analysis !== source) {
                analysis.recycle()
            }
            return null
        }

        val horizontalMargin = max(12, (right - left + 1) / 20)
        val verticalMargin = max(12, (bottom - top + 1) / 2)
        val cropLeft = max(0, left - horizontalMargin)
        val cropTop = max(0, top - verticalMargin)
        val cropRight = min(width, right + horizontalMargin + 1)
        val cropBottom = min(height, bottom + verticalMargin + 1)
        val cropped = Bitmap.createBitmap(analysis, cropLeft, cropTop, cropRight - cropLeft, cropBottom - cropTop)
        val independent = cropped.copy(Bitmap.Config.ARGB_8888, false)
        if (cropped !== analysis) {
            cropped.recycle()
        }
        if (analysis !== source) {
            analysis.recycle()
        }
        return independent
    }

    private fun textBandsFromInkRows(
        grays: IntArray,
        width: Int,
        height: Int,
        inkThreshold: Int
    ): List<TextBand> {
        val minimumRowInk = max(3, width / 180)
        val mergeGap = max(3, height / 180)
        val minimumLineHeight = max(6, height / 150)
        val rowInk = IntArray(height)
        for (y in 0 until height) {
            var count = 0
            for (x in 0 until width) {
                if (grays[y * width + x] <= inkThreshold) {
                    count++
                }
            }
            rowInk[y] = count
        }

        val rawBands = mutableListOf<IntRange>()
        var start = -1
        var lastInk = -1
        for (y in 0 until height) {
            if (rowInk[y] >= minimumRowInk) {
                if (start < 0) {
                    start = y
                }
                lastInk = y
            } else if (start >= 0 && y - lastInk > mergeGap) {
                if (lastInk - start + 1 >= minimumLineHeight) {
                    rawBands += start..lastInk
                }
                start = -1
                lastInk = -1
            }
        }
        if (start >= 0 && lastInk - start + 1 >= minimumLineHeight) {
            rawBands += start..lastInk
        }

        return mergeNearbyBands(rawBands, height).mapNotNull { band ->
            var left = width
            var right = -1
            var inkPixels = 0
            for (y in band) {
                for (x in 0 until width) {
                    if (grays[y * width + x] <= inkThreshold) {
                        left = min(left, x)
                        right = max(right, x)
                        inkPixels++
                    }
                }
            }
            if (right < left) {
                null
            } else {
                TextBand(band, left, right, inkPixels)
            }
        }
    }

    private fun rotateCopy(source: Bitmap, degrees: Float): Bitmap {
        val matrix = Matrix().apply { postRotate(degrees) }
        val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
        val independent = rotated.copy(Bitmap.Config.ARGB_8888, false)
        if (rotated !== source) {
            rotated.recycle()
        }
        return independent
    }

    private fun textScore(text: String): Double {
        val compact = text.filterNot(Char::isWhitespace)
        if (compact.isEmpty()) {
            return Double.NEGATIVE_INFINITY
        }
        val lettersAndDigits = compact.count(Char::isLetterOrDigit)
        val repeated = compact.zipWithNext().count { (first, second) -> first == second }
        return lettersAndDigits * 2.0 + compact.length - repeated * 0.75
    }

    private fun normalizeMixedCase(text: String): String {
        return LETTER_TOKEN.replace(text) { match ->
            val word = match.value
            if (word.any(Char::isLowerCase) && word.drop(1).any(Char::isUpperCase)) {
                word.lowercase(Locale.ROOT)
            } else {
                word
            }
        }
    }

    private fun otsuThreshold(histogram: IntArray): Int {
        val total = histogram.sum()
        if (total == 0) {
            return 180
        }
        var sum = 0L
        for (value in histogram.indices) {
            sum += value.toLong() * histogram[value].toLong()
        }
        var backgroundWeight = 0
        var backgroundSum = 0L
        var bestVariance = -1.0
        var bestThreshold = 180
        for (threshold in histogram.indices) {
            backgroundWeight += histogram[threshold]
            if (backgroundWeight == 0) {
                continue
            }
            val foregroundWeight = total - backgroundWeight
            if (foregroundWeight == 0) {
                break
            }
            backgroundSum += threshold.toLong() * histogram[threshold].toLong()
            val backgroundMean = backgroundSum.toDouble() / backgroundWeight.toDouble()
            val foregroundMean = (sum - backgroundSum).toDouble() / foregroundWeight.toDouble()
            val variance = backgroundWeight.toDouble() * foregroundWeight.toDouble() *
                (backgroundMean - foregroundMean) * (backgroundMean - foregroundMean)
            if (variance > bestVariance) {
                bestVariance = variance
                bestThreshold = threshold
            }
        }
        return bestThreshold
    }

    private fun percentile(histogram: IntArray, percentile: Float): Int {
        val target = (histogram.sum() * percentile).roundToInt().coerceAtLeast(1)
        var cumulative = 0
        for (value in histogram.indices) {
            cumulative += histogram[value]
            if (cumulative >= target) {
                return value
            }
        }
        return histogram.lastIndex
    }

    private fun ctcGreedyDecode(sequence: Array<FloatArray>): String {
        val blankIndex = chars.size
        val builder = StringBuilder()
        var previous = blankIndex
        for (step in sequence) {
            var bestIndex = 0
            var bestScore = step[0]
            for (index in 1 until step.size) {
                if (step[index] > bestScore) {
                    bestScore = step[index]
                    bestIndex = index
                }
            }
            if (bestIndex != blankIndex && bestIndex != previous && bestIndex < chars.size) {
                builder.append(chars[bestIndex])
            }
            previous = bestIndex
        }
        return builder.toString()
    }

    private companion object {
        const val ANALYSIS_MAX_DIMENSION = 1600
        const val DEBUG_SHEET_MIN_WIDTH = 720
        const val DEBUG_SHEET_MAX_WIDTH = 1080
        const val DEBUG_PAGE_MAX_HEIGHT = 760
        const val DEBUG_LINE_MAX_HEIGHT = 130
        const val DEBUG_FRAGMENT_MAX_HEIGHT = 95
        const val DEBUG_TEXT_HEIGHT = 34
        val LETTER_TOKEN = Regex("\\p{L}+")
    }

    private data class TextBand(
        val rows: IntRange,
        val left: Int,
        val right: Int,
        val inkPixels: Int
    ) {
        val width: Int
            get() = right - left + 1

        val height: Int
            get() = rows.last - rows.first + 1

        val density: Double
            get() = inkPixels.toDouble() / max(1, width * height).toDouble()
    }

    private data class RecognizedLine(
        val text: String,
        val fragmentCount: Int
    )

    private data class DebugLineEntry(
        val line: Bitmap,
        val fragments: List<Bitmap>
    )

    private data class DebugBitmapSize(
        val width: Int,
        val height: Int
    )

    private data class DebugSheet(
        val bitmap: Bitmap,
        val fragmentCount: Int
    )
}
