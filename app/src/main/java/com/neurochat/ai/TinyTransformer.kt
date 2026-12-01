package com.neurochat.ai

import android.util.Base64
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * First from-scratch NeuroChat decoder-only Transformer experiment.
 * Byte tokenizer (256 IDs), causal multi-head self-attention, residuals,
 * layer norm, GELU feed-forward, reverse-mode autodiff and AdamW.
 * Tiny profiling configuration: hidden=16, heads=2, context=16, one block.
 */
class TinyTransformer private constructor(
    private val parameters: FloatArray,
    private val adamM: FloatArray,
    private val adamV: FloatArray,
    var trainingSteps: Long = 0L,
    var lastTrainLoss: Float = 0f,
    var lastValidationLoss: Float = 0f
) {
    companion object {
        const val VOCAB_SIZE = 256
        const val HIDDEN = 16
        const val HEADS = 2
        const val HEAD_SIZE = HIDDEN / HEADS
        const val CONTEXT = 16
        const val FF_SIZE = 32
        private const val FORMAT = 1
        private const val BETA1 = 0.9f
        private const val BETA2 = 0.999f
        private const val EPS = 1e-8f
        private const val DECAY = 0.01f

        private val offsets = linkedMapOf<String, Int>().apply {
            var n = 0
            fun add(name: String, size: Int) { put(name, n); n += size }
            add("token", VOCAB_SIZE * HIDDEN)
            add("position", CONTEXT * HIDDEN)
            add("qkvW", HIDDEN * HIDDEN * 3); add("qkvB", HIDDEN * 3)
            add("attnW", HIDDEN * HIDDEN); add("attnB", HIDDEN)
            add("ln1g", HIDDEN); add("ln1b", HIDDEN)
            add("ff1W", HIDDEN * FF_SIZE); add("ff1b", FF_SIZE)
            add("ff2W", FF_SIZE * HIDDEN); add("ff2b", HIDDEN)
            add("ln2g", HIDDEN); add("ln2b", HIDDEN)
            add("outB", VOCAB_SIZE)
        }
        private val parameterCount = offsets.entries.sumOf { (name, start) ->
            when (name) {
                "token" -> VOCAB_SIZE * HIDDEN
                "position" -> CONTEXT * HIDDEN
                "qkvW" -> HIDDEN * HIDDEN * 3
                "qkvB" -> HIDDEN * 3
                "attnW" -> HIDDEN * HIDDEN
                "attnB", "ln1g", "ln1b", "ff2b", "ln2g", "ln2b" -> HIDDEN
                "ff1W" -> HIDDEN * FF_SIZE
                "ff1b" -> FF_SIZE
                "ff2W" -> FF_SIZE * HIDDEN
                "outB" -> VOCAB_SIZE
                else -> 0
            }
        }

        fun create(seed: Int = Random.nextInt()): TinyTransformer {
            val r = Random(seed)
            val p = FloatArray(parameterCount)
            fun fill(name: String, size: Int, fanIn: Int, fanOut: Int) {
                val scale = sqrt(2.0 / (fanIn + fanOut)).toFloat()
                for (i in 0 until size) p[offsets.getValue(name) + i] = (r.nextFloat() * 2f - 1f) * scale
            }
            fill("token", VOCAB_SIZE * HIDDEN, HIDDEN, HIDDEN)
            fill("position", CONTEXT * HIDDEN, HIDDEN, HIDDEN)
            fill("qkvW", HIDDEN * HIDDEN * 3, HIDDEN, HIDDEN * 3)
            fill("attnW", HIDDEN * HIDDEN, HIDDEN, HIDDEN)
            fill("ff1W", HIDDEN * FF_SIZE, HIDDEN, FF_SIZE)
            fill("ff2W", FF_SIZE * HIDDEN, FF_SIZE, HIDDEN)
            for (name in listOf("ln1g", "ln2g")) for (i in 0 until HIDDEN) p[offsets.getValue(name) + i] = 1f
            return TinyTransformer(p, FloatArray(p.size), FloatArray(p.size))
        }

        fun fromJson(json: String): TinyTransformer {
            val o = JSONObject(json)
            require(o.optInt("format") == FORMAT && o.optInt("hidden") == HIDDEN && o.optInt("context") == CONTEXT) { "Unsupported Transformer save" }
            fun read(key: String): FloatArray {
                val bytes = Base64.decode(o.getString(key), Base64.NO_WRAP)
                require(bytes.size == parameterCount * 4) { "Corrupt $key array" }
                val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                return FloatArray(parameterCount) { b.float }
            }
            return TinyTransformer(read("params"), read("adam_m"), read("adam_v"),
                o.optLong("steps"), o.optDouble("train_loss").toFloat(), o.optDouble("val_loss").toFloat())
        }
    }

    val trainableParameters: Int get() = parameters.size

    private data class Node(
        val value: Float, val a: Int = -1, val b: Int = -1,
        val da: Float = 0f, val db: Float = 0f, val parameter: Int = -1
    )

    private inner class Tape {
        val nodes = ArrayList<Node>(150_000)
        val parameterGrad = FloatArray(parameters.size)
        fun c(x: Float): Int { nodes.add(Node(x)); return nodes.lastIndex }
        fun p(i: Int): Int { nodes.add(Node(parameters[i], parameter = i)); return nodes.lastIndex }
        fun v(i: Int) = nodes[i].value
        fun add(a: Int, b: Int): Int { nodes.add(Node(v(a) + v(b), a, b, 1f, 1f)); return nodes.lastIndex }
        fun sub(a: Int, b: Int): Int { nodes.add(Node(v(a) - v(b), a, b, 1f, -1f)); return nodes.lastIndex }
        fun mul(a: Int, b: Int): Int { nodes.add(Node(v(a) * v(b), a, b, v(b), v(a))); return nodes.lastIndex }
        fun scale(a: Int, s: Float): Int { nodes.add(Node(v(a) * s, a, da = s)); return nodes.lastIndex }
        fun reciprocal(a: Int): Int {
            val x = v(a).coerceAtLeast(1e-12f)
            nodes.add(Node(1f / x, a, da = -1f / (x * x))); return nodes.lastIndex
        }
        fun exp(a: Int): Int {
            val y = kotlin.math.exp(v(a).coerceIn(-30f, 30f))
            nodes.add(Node(y, a, da = y)); return nodes.lastIndex
        }
        fun log(a: Int): Int {
            val x = v(a).coerceAtLeast(1e-12f)
            nodes.add(Node(ln(x), a, da = 1f / x)); return nodes.lastIndex
        }
        fun tanh(a: Int): Int {
            val y = kotlin.math.tanh(v(a))
            nodes.add(Node(y, a, da = 1f - y * y)); return nodes.lastIndex
        }
        fun sqrt(a: Int): Int {
            val y = sqrt(v(a).coerceAtLeast(1e-12f))
            nodes.add(Node(y, a, da = 0.5f / y)); return nodes.lastIndex
        }
        fun backward(out: Int) {
            val g = FloatArray(nodes.size); g[out] = 1f
            for (i in nodes.lastIndex downTo 0) {
                val n = nodes[i]; val grad = g[i]
                if (grad == 0f) continue
                if (n.parameter >= 0) parameterGrad[n.parameter] += grad
                if (n.a >= 0) g[n.a] += grad * n.da
                if (n.b >= 0) g[n.b] += grad * n.db
            }
        }
    }

    private fun p(t: Tape, name: String, i: Int = 0) = t.p(offsets.getValue(name) + i)

    private fun norm(t: Tape, x: IntArray, gamma: String, beta: String): IntArray {
        var mean = t.c(0f)
        for (v in x) mean = t.add(mean, v)
        mean = t.scale(mean, 1f / HIDDEN)
        var variance = t.c(0f)
        for (v in x) { val d = t.sub(v, mean); variance = t.add(variance, t.mul(d, d)) }
        variance = t.scale(variance, 1f / HIDDEN)
        val inv = t.reciprocal(t.sqrt(t.add(variance, t.c(1e-5f))))
        return IntArray(HIDDEN) { i ->
            val z = t.mul(t.sub(x[i], mean), inv)
            t.add(t.mul(z, p(t, gamma, i)), p(t, beta, i))
        }
    }

    private fun forward(t: Tape, ids: IntArray): IntArray {
        val len = ids.size.coerceIn(1, CONTEXT)
        val x = Array(len) { pos -> IntArray(HIDDEN) { h ->
            t.add(p(t, "token", ids[pos] * HIDDEN + h), p(t, "position", pos * HIDDEN + h))
        } }
        val q = Array(len) { IntArray(HIDDEN) }; val k = Array(len) { IntArray(HIDDEN) }
        val v = Array(len) { IntArray(HIDDEN) }
        for (pos in 0 until len) {
            val z = IntArray(HIDDEN * 3) { out ->
                var s = p(t, "qkvB", out)
                for (h in 0 until HIDDEN) s = t.add(s, t.mul(x[pos][h], p(t, "qkvW", h * HIDDEN * 3 + out)))
                s
            }
            for (h in 0 until HIDDEN) { q[pos][h] = z[h]; k[pos][h] = z[HIDDEN + h]; v[pos][h] = z[2 * HIDDEN + h] }
        }
        val encoded = Array(len) { IntArray(HIDDEN) }
        for (pos in 0 until len) {
            val attended = IntArray(HIDDEN)
            for (head in 0 until HEADS) {
                val base = head * HEAD_SIZE
                val scores = IntArray(pos + 1) { past ->
                    var s = t.c(0f)
                    for (d in 0 until HEAD_SIZE) s = t.add(s, t.mul(q[pos][base + d], k[past][base + d]))
                    t.scale(s, 1f / sqrt(HEAD_SIZE.toFloat()))
                }
                val max = scores.maxOf { t.v(it) }
                val exps = IntArray(scores.size) { t.exp(t.sub(scores[it], t.c(max))) }
                var denom = t.c(0f)
                for (e in exps) denom = t.add(denom, e)
                val invDenom = t.reciprocal(denom)
                for (d in 0 until HEAD_SIZE) {
                    var s = t.c(0f)
                    for (past in 0..pos) s = t.add(s, t.mul(t.mul(exps[past], invDenom), v[past][base + d]))
                    attended[base + d] = s
                }
            }
            val attn = IntArray(HIDDEN) { out ->
                var s = p(t, "attnB", out)
                for (h in 0 until HIDDEN) s = t.add(s, t.mul(attended[h], p(t, "attnW", h * HIDDEN + out)))
                s
            }
            val n1 = norm(t, IntArray(HIDDEN) { h -> t.add(x[pos][h], attn[h]) }, "ln1g", "ln1b")
            val ff = IntArray(FF_SIZE) { out ->
                var s = p(t, "ff1b", out)
                for (h in 0 until HIDDEN) s = t.add(s, t.mul(n1[h], p(t, "ff1W", h * FF_SIZE + out)))
                val cube = t.mul(t.mul(s, s), s)
                val gate = t.scale(t.add(t.tanh(t.scale(t.add(s, t.scale(cube, 0.044715f)), 0.797885f)), t.c(1f)), 0.5f)
                t.mul(s, gate)
            }
            val ffOut = IntArray(HIDDEN) { out ->
                var s = p(t, "ff2b", out)
                for (h in 0 until FF_SIZE) s = t.add(s, t.mul(ff[h], p(t, "ff2W", h * HIDDEN + out)))
                s
            }
            encoded[pos] = norm(t, IntArray(HIDDEN) { h -> t.add(n1[h], ffOut[h]) }, "ln2g", "ln2b")
        }
        val last = encoded[len - 1]
        return IntArray(VOCAB_SIZE) { token ->
            var s = p(t, "outB", token)
            for (h in 0 until HIDDEN) s = t.add(s, t.mul(last[h], p(t, "token", token * HIDDEN + h)))
            s
        }
    }

    private fun loss(context: IntArray, target: Int, backward: Boolean): Pair<Float, FloatArray?> {
        val tape = Tape()
        val logits = forward(tape, context)
        val max = logits.maxOf { tape.v(it) }
        val exps = IntArray(VOCAB_SIZE) { tape.exp(tape.sub(logits[it], tape.c(max))) }
        var sum = tape.c(0f)
        for (e in exps) sum = tape.add(sum, e)
        val result = tape.sub(tape.add(tape.log(sum), tape.c(max)), logits[target])
        val value = tape.v(result)
        if (!backward) return value to null
        tape.backward(result)
        return value to tape.parameterGrad
    }

    fun train(
        text: String, epochs: Long, learningRate: Float, samplesPerEpoch: Int = 64,
        onEpoch: ((Long, Float, Float) -> Unit)? = null
    ) {
        require(epochs > 0L)
        require(learningRate.isFinite() && learningRate > 0f)
        require(samplesPerEpoch in 1..512)
        val bytes = text.toByteArray(StandardCharsets.UTF_8).map { it.toInt() and 255 }.toIntArray()
        require(bytes.size > CONTEXT + 3) { "Training text is too short" }
        val split = (bytes.size * 0.9).toInt().coerceIn(CONTEXT + 1, bytes.size - 2)
        val random = Random(2026 + trainingSteps.toInt())
        var epoch = 1L
        while (epoch <= epochs) {
            var totalLoss = 0.0; var count = 0
            repeat(samplesPerEpoch) {
                val start = random.nextInt(0, split - 1)
                val end = (start + CONTEXT).coerceAtMost(split - 1)
                val (sampleLoss, gradients) = loss(bytes.copyOfRange(start, end), bytes[end], true)
                totalLoss += sampleLoss
                val g = gradients!!
                val gradNorm = sqrt(g.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-6f)
                val clip = if (gradNorm > 1f) 1f / gradNorm else 1f
                trainingSteps++
                val c1 = (1.0 - BETA1.toDouble().powSafe(trainingSteps)).toFloat()
                val c2 = (1.0 - BETA2.toDouble().powSafe(trainingSteps)).toFloat()
                for (i in parameters.indices) {
                    val grad = g[i] * clip
                    adamM[i] = BETA1 * adamM[i] + (1f - BETA1) * grad
                    adamV[i] = BETA2 * adamV[i] + (1f - BETA2) * grad * grad
                    val mHat = adamM[i] / c1
                    val vHat = adamV[i] / c2
                    parameters[i] -= learningRate * (mHat / (sqrt(vHat) + EPS) + DECAY * parameters[i])
                }
                count++
            }
            lastTrainLoss = (totalLoss / count.coerceAtLeast(1)).toFloat()
            lastValidationLoss = validate(bytes, split, bytes.size - 1, minOf(samplesPerEpoch, 24))
            onEpoch?.invoke(epoch, lastTrainLoss, lastValidationLoss)
            if (epoch == Long.MAX_VALUE) break
            epoch++
        }
    }

    private fun validate(bytes: IntArray, from: Int, until: Int, count: Int): Float {
        var total = 0.0
        repeat(count) { n ->
            val target = from + (n * (until - from - 1) / count.coerceAtLeast(1))
            val start = (target - CONTEXT).coerceAtLeast(0)
            total += loss(bytes.copyOfRange(start, target), bytes[target], false).first
        }
        return (total / count.coerceAtLeast(1)).toFloat()
    }

    /**
     * Return the number of UTF-8 continuation bytes still required by the
     * final code point in output. Sampling is constrained so malformed UTF-8
     * cannot be emitted as replacement characters by Android.
     */
    private fun utf8ContinuationState(bytes: List<Int>): Pair<Int, Int> {
        if (bytes.isEmpty()) return 0 to 0
        var i = bytes.lastIndex
        var continuationCount = 0
        while (i >= 0 && bytes[i] in 0x80..0xBF && continuationCount < 3) {
            continuationCount++
            i--
        }
        if (i < 0) return 0 to 0
        val lead = bytes[i]
        val expected = when (lead) {
            in 0xC2..0xDF -> 1
            in 0xE0..0xEF -> 2
            in 0xF0..0xF4 -> 3
            else -> 0
        }
        val remaining = (expected - continuationCount).coerceAtLeast(0)
        val secondRange = when (lead) {
            0xE0 -> 0xA0..0xBF
            0xED -> 0x80..0x9F
            0xF0 -> 0x90..0xBF
            0xF4 -> 0x80..0x8F
            else -> 0x80..0xBF
        }
        return remaining to if (continuationCount == 0) -1 else secondRange.first
    }

    private fun allowedUtf8Byte(output: List<Int>, candidate: Int): Boolean {
        val (remaining, _) = utf8ContinuationState(output)
        if (remaining > 0) {
            val lastLeadIndex = run {
                var i = output.lastIndex
                while (i >= 0 && output[i] in 0x80..0xBF) i--
                i
            }
            val lead = if (lastLeadIndex >= 0) output[lastLeadIndex] else -1
            val continuationCount = output.size - lastLeadIndex - 1
            val range = if (continuationCount == 0) when (lead) {
                0xE0 -> 0xA0..0xBF
                0xED -> 0x80..0x9F
                0xF0 -> 0x90..0xBF
                0xF4 -> 0x80..0x8F
                else -> 0x80..0xBF
            } else 0x80..0xBF
            return candidate in range
        }
        return candidate in 0x20..0x7E || candidate == 0x09 || candidate == 0x0A || candidate == 0x0D ||
            candidate in 0xC2..0xF4
    }

    fun generate(prompt: String, maxNewBytes: Int = 180, temperature: Float = 0.8f): String {
        require(temperature.isFinite() && temperature > 0f)
        val output = prompt.toByteArray(StandardCharsets.UTF_8).map { it.toInt() and 255 }.toMutableList()
        repeat(maxNewBytes.coerceIn(1, 1024)) {
            val context = output.takeLast(CONTEXT).toIntArray()
            val tape = Tape()
            val logits = forward(tape, context)
            val probs = FloatArray(VOCAB_SIZE)
            var total = 0f
            for (i in probs.indices) {
                if (allowedUtf8Byte(output, i)) {
                    probs[i] = exp((tape.v(logits[i]) / temperature).coerceIn(-30f, 30f))
                    total += probs[i]
                }
            }
            if (total <= 0f || !total.isFinite()) {
                output.add(0x20)
            } else {
                var choice = Random.nextFloat() * total
                var token = 0x20
                for (i in probs.indices) {
                    choice -= probs[i]
                    if (probs[i] > 0f && choice <= 0f) { token = i; break }
                }
                output.add(token)
            }
        }
        // Do not display a partial multi-byte code point at the end of a reply.
        val (remaining, _) = utf8ContinuationState(output)
        repeat(remaining) { if (output.isNotEmpty()) output.removeAt(output.lastIndex) }
        return String(ByteArray(output.size) { output[it].toByte() }, StandardCharsets.UTF_8)
    }

    fun toJson(): String {
        fun encode(values: FloatArray): String {
            val b = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            values.forEach { b.putFloat(it) }
            return Base64.encodeToString(b.array(), Base64.NO_WRAP)
        }
        return JSONObject().put("format", FORMAT).put("hidden", HIDDEN).put("context", CONTEXT)
            .put("steps", trainingSteps).put("train_loss", lastTrainLoss.toDouble())
            .put("val_loss", lastValidationLoss.toDouble()).put("params", encode(parameters))
            .put("adam_m", encode(adamM)).put("adam_v", encode(adamV)).toString()
    }

    private fun Double.powSafe(n: Long): Double = exp(n.toDouble() * ln(this))
}
