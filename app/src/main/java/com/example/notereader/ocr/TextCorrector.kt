package com.example.notereader.ocr

import android.content.Context
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class TextCorrectionResult(
    val text: String,
    val checkedWords: Int,
    val changedWords: Int
)

class TextCorrector(context: Context) {
    private val locale = Locale.forLanguageTag("ru-RU")
    private val dictionary: List<String> = loadDictionary(context.applicationContext)
    private val dictionarySet: Set<String> = dictionary.toSet()
    private val dictionaryByLength: Map<Int, List<String>> = dictionary.groupBy { it.length }
    private val correctionCache = mutableMapOf<String, String>()

    fun correct(text: String): TextCorrectionResult {
        if (text.isBlank() || dictionary.isEmpty()) {
            return TextCorrectionResult(text, checkedWords = 0, changedWords = 0)
        }

        val output = StringBuilder(text.length)
        var checkedWords = 0
        var changedWords = 0
        var index = 0

        while (index < text.length) {
            val char = text[index]
            if (!isRussianLetter(char)) {
                output.append(char)
                index++
                continue
            }

            val start = index
            while (index < text.length && isRussianLetter(text[index])) {
                index++
            }

            val word = text.substring(start, index)
            val corrected = correctWord(word)
            checkedWords++
            if (corrected != word) {
                changedWords++
            }
            output.append(corrected)
        }

        return TextCorrectionResult(
            text = removeRepeatedLeadingNoiseToken(output.toString()),
            checkedWords = checkedWords,
            changedWords = changedWords
        )
    }

    private fun correctWord(word: String): String {
        if (word.length < MIN_WORD_LENGTH) {
            return word
        }

        val normalized = normalizeWord(word)
        if (normalized.length < MIN_WORD_LENGTH || dictionarySet.contains(normalized)) {
            return word
        }

        val correction = correctionCache.getOrPut(normalized) {
            findBestCandidate(normalized) ?: normalized
        }

        if (correction == normalized) {
            return word
        }

        return applyOriginalCase(word, correction)
    }

    private fun findBestCandidate(word: String): String? {
        val maxDistance = maxDistanceFor(word.length)
        var bestWord: String? = null
        var bestDistance = maxDistance + 1
        var bestRank = Int.MAX_VALUE

        for (length in (word.length - maxDistance)..(word.length + maxDistance)) {
            val candidates = dictionaryByLength[length] ?: continue
            for (rank in candidates.indices) {
                val candidate = candidates[rank]
                if (abs(candidate.length - word.length) > maxDistance) {
                    continue
                }

                val distance = levenshtein(word, candidate, maxDistance)
                if (distance > maxDistance) {
                    continue
                }

                if (word.length <= 5 && distance == maxDistance && word.first() != candidate.first()) {
                    continue
                }

                if (distance < bestDistance || distance == bestDistance && rank < bestRank) {
                    bestWord = candidate
                    bestDistance = distance
                    bestRank = rank
                }
            }
        }

        return bestWord
    }

    private fun levenshtein(source: String, target: String, maxDistance: Int): Int {
        if (source == target) return 0
        if (abs(source.length - target.length) > maxDistance) return maxDistance + 1

        var previous = IntArray(target.length + 1) { it }
        var current = IntArray(target.length + 1)

        for (i in 1..source.length) {
            current[0] = i
            var rowMinimum = current[0]

            for (j in 1..target.length) {
                val cost = if (source[i - 1] == target[j - 1]) 0 else 1
                current[j] = min(
                    min(current[j - 1] + 1, previous[j] + 1),
                    previous[j - 1] + cost
                )
                rowMinimum = min(rowMinimum, current[j])
            }

            if (rowMinimum > maxDistance) {
                return maxDistance + 1
            }

            val swap = previous
            previous = current
            current = swap
        }

        return previous[target.length]
    }

    private fun maxDistanceFor(length: Int): Int {
        return when {
            length <= 4 -> 1
            length <= 7 -> 2
            else -> 3
        }
    }

    private fun normalizeWord(word: String): String {
        return word.lowercase(locale).replace('ё', 'е')
    }

    private fun applyOriginalCase(source: String, correction: String): String {
        if (source.all { !it.isLetter() || it.isUpperCase() }) {
            return correction.uppercase(locale)
        }

        return if (source.firstOrNull()?.isUpperCase() == true) {
            correction.substring(0, 1).uppercase(locale) + correction.substring(1)
        } else {
            correction
        }
    }

    private fun removeRepeatedLeadingNoiseToken(text: String): String {
        val lines = text.lines()
        val nonBlankLines = lines.count { it.isNotBlank() }
        if (nonBlankLines < 4) {
            return text
        }

        val leadingNoise = lines.mapNotNull { line ->
            LEADING_NOISE_TOKEN.find(line)?.groupValues?.get(1)?.lowercase(locale)
        }
        if (leadingNoise.size < 3) {
            return text
        }

        val repeatedToken = leadingNoise
            .groupingBy { it }
            .eachCount()
            .maxByOrNull { it.value }
            ?: return text
        if (repeatedToken.value * 3 < nonBlankLines * 2) {
            return text
        }

        return lines.joinToString("\n") { line ->
            val match = LEADING_NOISE_TOKEN.find(line)
            if (match != null && match.groupValues[1].lowercase(locale) == repeatedToken.key) {
                line.removeRange(match.range).trimStart()
            } else {
                line
            }
        }
    }

    private fun isRussianLetter(char: Char): Boolean {
        return char in 'а'..'я' || char in 'А'..'Я' || char == 'ё' || char == 'Ё'
    }

    private fun loadDictionary(context: Context): List<String> {
        return runCatching {
            context.assets.open(DICTIONARY_ASSET).bufferedReader(Charsets.UTF_8).useLines { lines ->
                lines.map { normalizeWord(it.trim()) }
                    .filter { word -> word.length >= MIN_WORD_LENGTH && word.all { char -> isRussianLetter(char) } }
                    .distinct()
                    .toList()
            }
        }.getOrDefault(emptyList())
    }

    private companion object {
        const val DICTIONARY_ASSET = "ru_words.txt"
        const val MIN_WORD_LENGTH = 3
        val LEADING_NOISE_TOKEN = Regex("^\\s*([сc])\\s+")
    }
}
