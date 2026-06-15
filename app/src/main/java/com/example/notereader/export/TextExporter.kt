package com.example.notereader.export

import android.content.Context
import android.graphics.Paint
import android.graphics.pdf.PdfDocument
import android.net.Uri
import java.io.ByteArrayOutputStream

enum class ExportFormat(
    val fileName: String,
    val mimeType: String
) {
    TXT("recognized_text.txt", "text/plain"),
    PDF("recognized_text.pdf", "application/pdf"),
    DOC("recognized_text.doc", "application/msword")
}

object TextExporter {
    fun write(context: Context, uri: Uri, text: String, format: ExportFormat) {
        val bytes = when (format) {
            ExportFormat.TXT -> text.toByteArray(Charsets.UTF_8)
            ExportFormat.PDF -> createPdf(text)
            ExportFormat.DOC -> createDoc(text)
        }
        context.contentResolver.openOutputStream(uri)?.use { output ->
            output.write(bytes)
        } ?: error("Не удалось открыть файл для записи")
    }

    private fun createDoc(text: String): ByteArray {
        val html = """
            <html>
            <head>
                <meta charset="utf-8">
                <title>Recognized text</title>
            </head>
            <body>
                <pre>${escapeHtml(text)}</pre>
            </body>
            </html>
        """.trimIndent()
        return html.toByteArray(Charsets.UTF_8)
    }

    private fun createPdf(text: String): ByteArray {
        val document = PdfDocument()
        val pageWidth = 595
        val pageHeight = 842
        val margin = 48f
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textSize = 14f
            color = android.graphics.Color.BLACK
        }
        val lineHeight = 22f
        var pageNumber = 1
        var page = document.startPage(PdfDocument.PageInfo.Builder(pageWidth, pageHeight, pageNumber).create())
        var canvas = page.canvas
        var y = margin

        fun finishPage() {
            document.finishPage(page)
            pageNumber += 1
            page = document.startPage(PdfDocument.PageInfo.Builder(pageWidth, pageHeight, pageNumber).create())
            canvas = page.canvas
            y = margin
        }

        val paragraphs = text.ifBlank { " " }.lines()
        for (paragraph in paragraphs) {
            val wrapped = wrapText(paragraph.ifBlank { " " }, paint, pageWidth - margin * 2)
            for (line in wrapped) {
                if (y > pageHeight - margin) {
                    finishPage()
                }
                canvas.drawText(line, margin, y, paint)
                y += lineHeight
            }
            y += lineHeight / 2f
        }
        document.finishPage(page)
        val output = ByteArrayOutputStream()
        document.writeTo(output)
        document.close()
        return output.toByteArray()
    }

    private fun wrapText(text: String, paint: Paint, maxWidth: Float): List<String> {
        if (paint.measureText(text) <= maxWidth) return listOf(text)
        val lines = mutableListOf<String>()
        var remaining = text
        while (remaining.isNotEmpty()) {
            val count = paint.breakText(remaining, true, maxWidth, null)
            val rawLine = remaining.take(count)
            val splitAt = rawLine.lastIndexOf(' ').takeIf { it > 0 } ?: count
            lines += remaining.take(splitAt).trim()
            remaining = remaining.drop(splitAt).trimStart()
        }
        return lines
    }

    private fun escapeHtml(text: String): String {
        return buildString {
            for (char in text) {
                when (char) {
                    '<' -> append("&lt;")
                    '>' -> append("&gt;")
                    '&' -> append("&amp;")
                    '"' -> append("&quot;")
                    else -> append(char)
                }
            }
        }
    }
}
