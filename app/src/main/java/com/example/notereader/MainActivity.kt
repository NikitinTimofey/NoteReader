package com.example.notereader

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.notereader.camera.CameraCaptureView
import com.example.notereader.export.ExportFormat
import com.example.notereader.export.TextExporter
import com.example.notereader.ocr.OcrUiState
import com.example.notereader.ocr.OcrViewModel
import com.example.notereader.ui.theme.NoteReaderTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            NoteReaderTheme {
                NoteReaderApp()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NoteReaderApp(viewModel: OcrViewModel = viewModel()) {
    val context = LocalContext.current
    val state = viewModel.uiState
    var pendingExport by remember { mutableStateOf<ExportFormat?>(null) }
    var showCamera by remember { mutableStateOf(false) }

    val pickImageLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
        onResult = { uri ->
            if (uri != null) {
                viewModel.loadImage(uri)
            }
        }
    )
    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
        onResult = { granted ->
            if (granted) {
                showCamera = true
            } else {
                viewModel.setStatus("Нет разрешения на камеру")
            }
        }
    )
    val createDocumentLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("*/*"),
        onResult = { uri ->
            val format = pendingExport
            pendingExport = null
            if (uri != null && format != null) {
                runCatching {
                    TextExporter.write(context, uri, state.recognizedText, format)
                }.onSuccess {
                    viewModel.setStatus("Файл сохранён")
                }.onFailure { error ->
                    viewModel.setStatus(error.message ?: "Не удалось сохранить файл")
                }
            }
        }
    )

    Scaffold(
        topBar = {
            TopAppBar(title = { Text("NoteReader") })
        }
    ) { innerPadding ->
        if (showCamera) {
            CameraCaptureView(
                onImageCaptured = { bitmap ->
                    viewModel.loadBitmap(bitmap, "Фото сделано")
                    showCamera = false
                },
                onClose = { showCamera = false },
                onStatus = viewModel::setStatus,
                modifier = Modifier.padding(innerPadding)
            )
        } else {
            NoteReaderScreen(
                state = state,
                onTakePhoto = {
                    val granted = ContextCompat.checkSelfPermission(
                        context,
                        Manifest.permission.CAMERA
                    ) == PackageManager.PERMISSION_GRANTED
                    if (granted) {
                        showCamera = true
                    } else {
                        cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                    }
                },
                onPickImage = {
                    pickImageLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                    )
                },
                onRecognize = viewModel::recognize,
                onTextChange = viewModel::updateText,
                onDebugModeChange = viewModel::setDebugMode,
                onExport = { format ->
                    pendingExport = format
                    createDocumentLauncher.launch(format.fileName)
                },
                modifier = Modifier.padding(innerPadding)
            )
        }
    }
}

@Composable
fun NoteReaderScreen(
    state: OcrUiState,
    onTakePhoto: () -> Unit,
    onPickImage: () -> Unit,
    onRecognize: () -> Unit,
    onTextChange: (String) -> Unit,
    onDebugModeChange: (Boolean) -> Unit,
    onExport: (ExportFormat) -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Button(onClick = onTakePhoto) {
                Text("Сделать фото")
            }
            Button(onClick = onPickImage) {
                Text("Выбрать из галереи")
            }
        }

        Button(
            onClick = onRecognize,
            enabled = state.previewBitmap != null && !state.isRecognizing
        ) {
            Text("Распознать текст")
        }

        Row(
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Отладка сегментации")
            Switch(
                checked = state.isDebugMode,
                onCheckedChange = onDebugModeChange
            )
        }

        state.previewBitmap?.let { bitmap ->
            Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = "Выбранное изображение",
                modifier = Modifier
                    .fillMaxWidth()
                    .sizeIn(maxHeight = 320.dp),
                contentScale = ContentScale.Fit
            )
        }

        if (state.isDebugMode && state.debugBitmap != null) {
            Text("Отладочная разметка")
            Image(
                bitmap = state.debugBitmap.asImageBitmap(),
                contentDescription = "Отладочная разметка строк и фрагментов",
                modifier = Modifier
                    .fillMaxWidth()
                    .sizeIn(maxHeight = 620.dp),
                contentScale = ContentScale.Fit
            )
        }

        if (state.isRecognizing) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                CircularProgressIndicator(modifier = Modifier.sizeIn(maxWidth = 28.dp, maxHeight = 28.dp))
                Text("Распознавание...")
            }
        }

        OutlinedTextField(
            value = state.recognizedText,
            onValueChange = onTextChange,
            modifier = Modifier
                .fillMaxWidth()
                .height(220.dp),
            label = { Text("Распознанный текст") },
            minLines = 8
        )

        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            ExportButton("TXT", state.recognizedText, ExportFormat.TXT, onExport)
            ExportButton("PDF", state.recognizedText, ExportFormat.PDF, onExport)
            ExportButton("DOC", state.recognizedText, ExportFormat.DOC, onExport)
        }

        state.statusMessage?.let { message ->
            Text(
                text = message,
                color = MaterialTheme.colorScheme.secondary
            )
        }
    }
}

@Composable
private fun ExportButton(
    label: String,
    text: String,
    format: ExportFormat,
    onExport: (ExportFormat) -> Unit
) {
    Button(
        onClick = { onExport(format) },
        enabled = text.isNotBlank()
    ) {
        Text(label)
    }
}

@Preview(showBackground = true)
@Composable
fun NoteReaderPreview() {
    NoteReaderTheme {
        NoteReaderScreen(
            state = OcrUiState(
                recognizedText = "Пример распознанного текста"
            ),
            onTakePhoto = {},
            onPickImage = {},
            onRecognize = {},
            onTextChange = {},
            onDebugModeChange = {},
            onExport = {}
        )
    }
}
