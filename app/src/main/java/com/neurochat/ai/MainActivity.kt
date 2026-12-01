package com.neurochat.ai

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

class MainActivity : Activity() {
    private val prefs by lazy { getSharedPreferences("neurochat_local", MODE_PRIVATE) }
    private lateinit var model: NeuralModel
    private lateinit var status: TextView
    private lateinit var nameInput: EditText
    private lateinit var trainingInput: EditText
    private lateinit var promptInput: EditText
    private lateinit var chatOutput: TextView
    private lateinit var stats: TextView

    private val bg = Color.rgb(13, 15, 29)
    private val panel = Color.rgb(25, 29, 51)
    private val accent = Color.rgb(139, 92, 246)
    private val muted = Color.rgb(174, 181, 207)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        model = runCatching { NeuralModel.fromJson(prefs.getString("model", null) ?: "") }
            .getOrElse { NeuralModel() }
        buildUi()
        refreshStats()
    }

    private fun buildUi() {
        val scroll = ScrollView(this).apply { setBackgroundColor(bg) }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(24), dp(20), dp(28))
        }
        scroll.addView(root)
        setContentView(scroll)

        root.addView(text("NEUROCHAT AI", 13, accent, true))
        root.addView(text("Твоя нейросеть. Твои правила.", 25, Color.WHITE, true).apply {
            setPadding(0, dp(7), 0, dp(5))
        })
        root.addView(text("0.1 • Локальная лаборатория", 13, muted))
        root.addView(section("МОЯ НЕЙРОСЕТЬ"))
        nameInput = edit(model.modelName, "Название нейросети")
        root.addView(nameInput)
        root.addView(action("Создать новую нейросеть") {
            model = NeuralModel(nameInput.text.toString().ifBlank { "My first AI" })
            saveModel()
            chatOutput.text = "Новая модель создана. Добавь обучающие данные и нажми «Обучить»."
            refreshStats()
        })
        root.addView(section("ЛАБОРАТОРИЯ ОБУЧЕНИЯ"))
        root.addView(text("Вставь примеры текста. Модель учится предсказывать следующий символ и обновляет свои веса.", 13, muted))
        trainingInput = edit(
            "Hello! I am NeuroChat AI. I learn from text examples.\nI can learn patterns and continue short phrases.",
            "Текст для обучения"
        ).apply { minLines = 5; gravity = Gravity.TOP or Gravity.START }
        root.addView(trainingInput)
        root.addView(action("Обучить нейросеть") {
            val data = trainingInput.text.toString()
            if (data.length < 2) status.text = "Добавь хотя бы два символа для обучения."
            else {
                val loss = model.train(data, epochs = 5)
                saveModel()
                status.text = "Обучение завершено • loss " + "%.4f".format(loss)
                refreshStats()
            }
        })
        root.addView(section("ОБЩЕНИЕ С AI"))
        promptInput = edit("", "Напиши сообщение или начало фразы").apply {
            minLines = 2
            gravity = Gravity.TOP or Gravity.START
        }
        root.addView(promptInput)
        root.addView(action("Сгенерировать ответ") {
            val prompt = promptInput.text.toString()
            if (prompt.isBlank()) status.text = "Сначала напиши начало фразы."
            else {
                chatOutput.text = model.generate(prompt, 140)
                status.text = "Генерация выполнена на устройстве."
            }
        })
        chatOutput = text("Здесь появится продолжение текста от твоей нейросети.", 15, Color.WHITE)
        chatOutput.setPadding(dp(14), dp(14), dp(14), dp(14))
        chatOutput.background = rounded(panel, 14)
        root.addView(chatOutput, params(top = 8))
        root.addView(section("СТАТИСТИКА МОДЕЛИ"))
        stats = text("", 14, Color.WHITE)
        stats.setPadding(dp(14), dp(14), dp(14), dp(14))
        stats.background = rounded(panel, 14)
        root.addView(stats)
        status = text("Все вычисления выполняются локально. Интернет не требуется.", 12, muted)
        status.setPadding(0, dp(16), 0, 0)
        root.addView(status)
    }

    private fun refreshStats() {
        if (!::stats.isInitialized) return
        stats.text = "Модель: " + model.modelName +
            "\nПараметры: " + (95 * 95 + 95) +
            "\nШаги обучения: " + model.trainingSteps +
            "\nПоследний loss: " + "%.4f".format(model.lastLoss) +
            "\nХранение: на этом устройстве"
    }

    private fun saveModel() {
        prefs.edit().putString("model", model.toJson()).apply()
    }

    private fun section(label: String) = text(label, 12, accent, true).apply {
        setPadding(0, dp(24), 0, dp(10))
    }

    private fun text(value: String, size: Int, color: Int, bold: Boolean = false) =
        TextView(this).apply {
            text = value
            textSize = size.toFloat()
            setTextColor(color)
            if (bold) typeface = Typeface.DEFAULT_BOLD
        }

    private fun edit(value: String, hintText: String) = EditText(this).apply {
        setText(value)
        hint = hintText
        textSize = 15f
        setTextColor(Color.WHITE)
        setHintTextColor(muted)
        setPadding(dp(14), dp(12), dp(14), dp(12))
        background = rounded(panel, 12)
    }

    private fun action(label: String, click: () -> Unit) = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 14f
        setTextColor(Color.WHITE)
        background = rounded(accent, 12)
        setOnClickListener { click() }
        layoutParams = params(top = 9)
    }

    private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radius).toFloat()
    }

    private fun params(top: Int = 0) = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.MATCH_PARENT,
        LinearLayout.LayoutParams.WRAP_CONTENT
    ).apply { topMargin = dp(top) }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
}
