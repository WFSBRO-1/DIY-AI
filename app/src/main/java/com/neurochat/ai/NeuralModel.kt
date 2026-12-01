package com.neurochat.ai

import android.util.Base64
import org.json.JSONObject
import java.nio.ByteBuffer
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

/**
 * Tiny character-level neural model: a learned affine layer maps the previous
 * character to next-character logits. Trained with softmax cross-entropy + SGD.
 * This is a genuine trainable toy model, not a Transformer or LLM.
 */
class NeuralModel(
    var modelName: String = "My first AI",
    private val vocabSize: Int = 95,
    private var weights: FloatArray = FloatArray(95 * 95) { (Random.nextFloat() - 0.5f) * 0.02f },
    private var bias: FloatArray = FloatArray(95)
) {
    var trainingSteps: Long = 0
        private set
    var lastLoss: Float = 0f
        private set

    private fun index(c: Char) = if (c.code in 32..126) c.code - 32 else '?'.code - 32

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

    fun train(text: String, epochs: Int = 5, learningRate: Float = 0.08f): Float {
        val clean = text.filter { it.code in 32..126 }
        if (clean.length < 2) return 0f
        var totalLoss = 0.0
        var count = 0
        repeat(epochs.coerceIn(1, 20)) {
            for (i in 0 until clean.length - 1) {
                val input = index(clean[i])
                val target = index(clean[i + 1])
                val probs = probabilities(input)
                totalLoss += -ln(probs[target].coerceAtLeast(1e-8f).toDouble())
                count++
                val offset = input * vocabSize
                for (j in 0 until vocabSize) {
                    val grad = probs[j] - if (j == target) 1f else 0f
                    weights[offset + j] -= learningRate * grad
                    bias[j] -= learningRate * grad
                }
                trainingSteps++
            }
        }
        lastLoss = (totalLoss / count).toFloat()
        return lastLoss
    }

    fun generate(prompt: String, maxChars: Int = 140): String {
        val clean = prompt.filter { it.code in 32..126 }.takeLast(300)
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
            current = (selected + 32).toChar()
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
            .put("weights", Base64.encodeToString(bytes, Base64.NO_WRAP))
            .toString()
    }

    companion object {
        fun fromJson(json: String): NeuralModel {
            val obj = JSONObject(json)
            val vocab = obj.optInt("vocab", 95)
            require(vocab == 95) { "Unsupported vocabulary size" }
            val bytes = Base64.decode(obj.getString("weights"), Base64.NO_WRAP)
            require(bytes.size == 8 + (vocab * vocab + vocab) * 4) { "Invalid model data" }
            val buffer = ByteBuffer.wrap(bytes)
            val steps = buffer.long
            val w = FloatArray(vocab * vocab) { buffer.float }
            val b = FloatArray(vocab) { buffer.float }
            return NeuralModel(obj.optString("name", "Imported AI"), vocab, w, b).also {
                it.trainingSteps = steps
                it.lastLoss = obj.optDouble("loss", 0.0).toFloat()
            }
        }
    }
}
