package com.example.notereader.ocr

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class OcrUiState(
    val imageUri: Uri? = null,
    val previewBitmap: Bitmap? = null,
    val debugBitmap: Bitmap? = null,
    val recognizedText: String = "",
    val isRecognizing: Boolean = false,
    val isDebugMode: Boolean = false,
    val statusMessage: String? = null
)

class OcrViewModel(application: Application) : AndroidViewModel(application) {
    private var ocrEngine: OcrEngine? = null
    private var textCorrector: TextCorrector? = null

    var uiState by mutableStateOf(OcrUiState())
        private set

    private fun getOcrEngine(): OcrEngine {
        return ocrEngine ?: OcrEngine(getApplication()).also {
            ocrEngine = it
        }
    }

    private fun getTextCorrector(): TextCorrector {
        return textCorrector ?: TextCorrector(getApplication()).also {
            textCorrector = it
        }
    }

    fun loadImage(uri: Uri) {
        viewModelScope.launch {
            val debugMode = uiState.isDebugMode
            val bitmap = withContext(Dispatchers.IO) {
                BitmapOrientation.decodeUri(getApplication(), uri)
            }
            uiState = if (bitmap != null) {
                OcrUiState(
                    imageUri = uri,
                    previewBitmap = bitmap,
                    isDebugMode = debugMode,
                    statusMessage = "Изображение выбрано"
                )
            } else {
                uiState.copy(statusMessage = "Не удалось открыть изображение")
            }
        }
    }

    fun loadBitmap(bitmap: Bitmap, statusMessage: String) {
        val debugMode = uiState.isDebugMode
        uiState = OcrUiState(
            previewBitmap = bitmap,
            isDebugMode = debugMode,
            statusMessage = statusMessage
        )
    }

    fun recognize() {
        val bitmap = uiState.previewBitmap ?: return
        val debugMode = uiState.isDebugMode
        uiState = uiState.copy(isRecognizing = true, statusMessage = null)
        viewModelScope.launch {
            val recognition = runCatching {
                withContext(Dispatchers.Default) {
                    val result = getOcrEngine().recognize(bitmap)
                    val correction = getTextCorrector().correct(result.text)
                    val debugResult = if (debugMode) {
                        getOcrEngine().createDebugImage(bitmap)
                    } else {
                        null
                    }
                    RecognitionResult(result, correction, debugResult)
                }
            }.getOrElse { error ->
                uiState = uiState.copy(
                    isRecognizing = false,
                    statusMessage = error.message ?: "Не удалось запустить распознавание"
                )
                return@launch
            }
            val result = recognition.ocrResult
            val correction = recognition.correctionResult
            uiState = uiState.copy(
                recognizedText = correction.text,
                debugBitmap = recognition.debugResult?.bitmap ?: uiState.debugBitmap.takeIf { debugMode },
                isRecognizing = false,
                statusMessage = if (correction.text.isBlank()) {
                    "Текст не распознан. Попробуйте снять лист ровнее и ближе."
                } else {
                    buildStatusMessage(result, correction)
                }
            )
        }
    }

    private fun buildStatusMessage(
        result: OcrResult,
        correction: TextCorrectionResult
    ): String {
        val base = "Распознавание завершено. Строк: ${result.lineCount}, фрагментов: ${result.fragmentCount}"
        return if (correction.changedWords > 0) {
            "$base. Исправлено слов: ${correction.changedWords}"
        } else {
            "$base. Словарная коррекция: без замен"
        }
    }

    fun updateText(text: String) {
        uiState = uiState.copy(recognizedText = text)
    }

    fun setDebugMode(enabled: Boolean) {
        uiState = uiState.copy(
            isDebugMode = enabled,
            debugBitmap = if (enabled) uiState.debugBitmap else null,
            statusMessage = if (enabled) {
                "Режим отладки включён. Нажмите «Распознать текст», чтобы построить разметку."
            } else {
                uiState.statusMessage
            }
        )
    }

    fun setStatus(message: String) {
        uiState = uiState.copy(statusMessage = message)
    }

    override fun onCleared() {
        ocrEngine?.close()
        super.onCleared()
    }
}

private data class RecognitionResult(
    val ocrResult: OcrResult,
    val correctionResult: TextCorrectionResult,
    val debugResult: OcrDebugResult?
)
