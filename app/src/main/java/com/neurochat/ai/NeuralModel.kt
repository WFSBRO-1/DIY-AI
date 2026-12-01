package com.neurochat.ai

import android.util.Base64
import org.json.JSONObject
import java.nio.ByteBuffer
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

/**
 * Tiny character-level neural model.
 * One learned affine layer maps the previous character to next-character logits.
 * Training uses softmax cross-entropy and SGD. This is a genuine trainable toy model,
 * not a Transformer or a large language model.
 */
class NeuralModel(
    var modelName: String = "Моя первая AI",
    private val vocabSize: Int = 162,
    private var weights: FloatArray = FloatArray(162 * 162) { (Random.nextFloat() - 0.5f) * 0.02f },
    private var bias: FloatArray = FloatArray(162)
) {
    var trainingSteps: Long = 0
        private set
    var lastLoss: Float = 0f
        private set
    var lastValidationLoss: Float = 0f
        private set

    private fun index(c: Char): Int = when (c) {
        in ' '..'~' -> c.code - 32
        in 'А'..'Я' -> 95 + (c.code - 'А'.code)
        in 'а'..'я' -> 127 + (c.code - 'а'.code)
        'Ё' -> 159
        'ё' -> 160
        '\n' -> 161
        else -> 0
    }

    private fun character(i: Int): Char = when (i) {
        in 0..94 -> (i + 32).toChar()
        in 95..126 -> ('А'.code + i - 95).toChar()
        in 127..158 -> ('а'.code + i - 127).toChar()
        159 -> 'Ё'
        160 -> 'ё'
        161 -> '\n'
        else -> ' '
    }

    private fun probabilities(input: Int): FloatArray {
        val logits = FloatArray(vocabSize)
        var maxValue = Float.NEGATIVE_INFINITY
        val offset = input * vocabSize
        for (j in 0 until vocabSize) {
            logits[j] = weights[offset + j] + bias[j]
            if (logits[j] > maxValue) maxValue = logits[j]
        }
        var sum = 0.0
        for (j in 0 until vocabSize) {
            logits[j] = exp((logits[j] - maxValue).toDouble()).toFloat()
            sum += logits[j]
        }
        for (j in 0 until vocabSize) logits[j] = (logits[j] / sum).toFloat()
        return logits
    }

    fun train(
        text: String,
        epochs: Long = 5L,
        learningRate: Float = 0.03f,
        onEpoch: ((epoch: Long, trainLoss: Float, validationLoss: Float) -> Unit)? = null
    ): Float {
        // Conservative CPU cap for this legacy character model.
        val clean = text.take(20_000)
        require(epochs >= 1L) { "Epochs must be at least 1" }
        require(learningRate.isFinite() && learningRate > 0f) { "Learning rate must be a positive finite number" }
        if (clean.length < 20) return 0f
        val split = (clean.length * 0.9f).toInt().coerceIn(2, clean.length - 2)
        val trainEnd = split - 1
        val validationStart = split
        var finalLoss = Float.POSITIVE_INFINITY

        var epoch = 1L
        while (epoch <= epochs) {
            var trainLossSum = 0.0
            var trainCount = 0
            for (i in 0 until trainEnd) {
                val input = index(clean[i])
                val target = index(clean[i + 1])
                val probs = probabilities(input)
                trainLossSum += -ln(probs[target].coerceAtLeast(1e-8f).toDouble())
                trainCount++
                val offset = input * vocabSize
                for (j in 0 until vocabSize) {
                    val grad = probs[j] - if (j == target) 1f else 0f
                    weights[offset + j] -= learningRate * grad
                    bias[j] -= learningRate * grad
                }
                trainingSteps++
            }

            var validationLossSum = 0.0
            var validationCount = 0
            for (i in validationStart until clean.length - 1) {
                val probs = probabilities(index(clean[i]))
                val target = index(clean[i + 1])
                validationLossSum += -ln(probs[target].coerceAtLeast(1e-8f).toDouble())
                validationCount++
            }

            finalLoss = (trainLossSum / trainCount.coerceAtLeast(1)).toFloat()
            lastLoss = finalLoss
            lastValidationLoss = (validationLossSum / validationCount.coerceAtLeast(1)).toFloat()
            onEpoch?.invoke(epoch, lastLoss, lastValidationLoss)
            if (epoch == Long.MAX_VALUE) break
            epoch++
        }
        return finalLoss
    }

    fun generate(prompt: String, maxChars: Int = 140): String {
        val clean = prompt.takeLast(300)
        val out = StringBuilder(clean)
        var current = if (clean.isEmpty()) ' ' else clean.last()
        repeat(maxChars.coerceIn(1, 500)) {
            val p = probabilities(index(current))
            val adjusted = FloatArray(vocabSize) {
                exp(ln(p[it].coerceAtLeast(1e-8f).toDouble()) / 0.85).toFloat()
            }
            val total = adjusted.sum().coerceAtLeast(1e-8f)
            var pick = Random.nextFloat() * total
            var selected = 0
            for (j in adjusted.indices) {
                pick -= adjusted[j]
                if (pick <= 0f) { selected = j; break }
            }
            current = character(selected)
            out.append(current)
        }
        return out.toString()
    }

    fun toJson(): String {
        val bytes = ByteBuffer.allocate(8 + weights.size * 4 + bias.size * 4)
            .putLong(trainingSteps)
            .also { b -> weights.forEach { b.putFloat(it) }; bias.forEach { b.putFloat(it) } }
            .array()
        return JSONObject()
            .put("name", modelName)
            .put("vocab", vocabSize)
            .put("steps", trainingSteps)
            .put("loss", lastLoss.toDouble())
            .put("validation_loss", lastValidationLoss.toDouble())
            .put("weights", Base64.encodeToString(bytes, Base64.NO_WRAP))
            .toString()
    }

    companion object {
        fun fromJson(json: String): NeuralModel {
            val obj = JSONObject(json)
            val vocab = obj.optInt("vocab", 162)
            require(vocab == 162) { "Unsupported vocabulary size" }
            val bytes = Base64.decode(obj.getString("weights"), Base64.NO_WRAP)
            require(bytes.size == 8 + (vocab * vocab + vocab) * 4) { "Invalid model data" }
            val buffer = ByteBuffer.wrap(bytes)
            val steps = buffer.long
            val w = FloatArray(vocab * vocab) { buffer.float }
            val b = FloatArray(vocab) { buffer.float }
            return NeuralModel(obj.optString("name", "Импортированная AI"), vocab, w, b).also {
                it.trainingSteps = steps
                it.lastLoss = obj.optDouble("loss", 0.0).toFloat()
                it.lastValidationLoss = obj.optDouble("validation_loss", 0.0).toFloat()
            }
        }
    }
}
