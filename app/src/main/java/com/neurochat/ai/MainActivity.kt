package com.neurochat.ai

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.Gravity
import android.view.View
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

    private val bg = Color.rgb(9, 11, 22)
    private val surface = Color.rgb(20, 24, 43)
    private val surface2 = Color.rgb(27, 32, 56)
    private val accent = Color.rgb(151, 92, 255)
    private val accent2 = Color.rgb(105, 75, 235)
    private val white = Color.rgb(246, 247, 255)
    private val muted = Color.rgb(160, 169, 197)
    private val green = Color.rgb(89, 220, 166)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = bg
        window.navigationBarColor = bg
        if (android.os.Build.VERSION.SDK_INT >= 23) {
            window.decorView.systemUiVisibility = 0
        }
        model = runCatching { NeuralModel.fromJson(prefs.getString("model", null) ?: "") }
            .getOrElse { NeuralModel() }
        buildUi()
        refreshStats()
    }

    private fun buildUi() {
        val scroll = ScrollView(this).apply {
            setBackgroundColor(bg)
            clipToPadding = false
            isFillViewport = true
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(18), dp(20), dp(30))
        }
        scroll.addView(root)
        setContentView(scroll)

        val brandRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        brandRow.addView(text("✦  NEUROCHAT", 14, white, true), LinearLayout.LayoutParams(0, -2, 1f))
        brandRow.addView(pill("●  OFFLINE", green))
        root.addView(brandRow)

        root.addView(text("Твоя нейросеть.\nТвои правила.", 31, white, true).apply {
            setPadding(0, dp(22), 0, dp(7))
            letterSpacing = -0.025f
        })
        root.addView(text("Локальная AI-лаборатория  •  версия 0.1", 14, muted))
        root.addView(text("Всё остаётся на этом устройстве.", 12, green).apply {
            setPadding(0, dp(8), 0, dp(4))
        })

        root.addView(section("ТВОЯ МОДЕЛЬ", "Настрой и сохрани свою нейросеть"))
        val modelCard = card()
        nameInput = edit(model.modelName, "Название модели")
        modelCard.addView(label("НАЗВАНИЕ"))
        modelCard.addView(nameInput, params(top = 7))
        modelCard.addView(action("＋  Создать новую модель", false) {
            model = NeuralModel(nameInput.text.toString().ifBlank { "Моя первая AI" })
            nameInput.setText(model.modelName)
            saveModel()
            chatOutput.text = "Модель создана. Добавь обучающие примеры, чтобы начать менять её веса."
            refreshStats()
            status.text = "Создана новая локальная модель."
        }, params(top = 12))
        root.addView(modelCard)

        root.addView(section("ЛАБОРАТОРИЯ ОБУЧЕНИЯ", "Обучай модель на собственных текстах"))
        val trainCard = card()
        trainCard.addView(text("Вставь текст, на котором модель будет учиться предсказывать следующий символ. Чем качественнее и разнообразнее примеры, тем полезнее эксперимент.", 14, muted))
        trainingInput = edit(
            "Привет! Я NeuroChat AI.\nЯ учусь на примерах текста.\nМоя задача — изучать закономерности языка.",
            "Вставь обучающий текст…"
        ).apply {
            minLines = 5
            gravity = Gravity.TOP or Gravity.START
        }
        trainCard.addView(trainingInput, params(top = 14))
        trainCard.addView(action("Обучить модель", true) {
            val data = trainingInput.text.toString()
            if (data.length < 2) {
                status.text = "Добавь хотя бы два символа для обучения."
            } else {
                val loss = model.train(data, epochs = 5)
                saveModel()
                status.text = "Обучение завершено • loss ${"%.4f".format(loss)}"
                refreshStats()
            }
        }, params(top = 12))
        root.addView(trainCard)

        root.addView(section("ОБЩЕНИЕ", "Поговори со своей локальной AI"))
        val chatCard = card()
        chatCard.addView(rowOf(
            text("NEUROCHAT", 12, accent, true),
            text("  •  базовый диалог", 12, muted)
        ))
        chatOutput = text("Привет! Я твоя локальная модель. Напиши мне сообщение 👋", 15, white)
        chatOutput.setPadding(dp(15), dp(14), dp(15), dp(14))
        chatOutput.background = rounded(surface2, 16, Color.rgb(48, 54, 86))
        chatCard.addView(chatOutput, params(top = 12))
        promptInput = edit("", "Напиши сообщение…").apply {
            minLines = 2
            maxLines = 5
            gravity = Gravity.TOP or Gravity.START
        }
        chatCard.addView(promptInput, params(top = 12))
        chatCard.addView(action("Отправить сообщение  →", true) {
            val prompt = promptInput.text.toString()
            if (prompt.isBlank()) {
                status.text = "Сначала напиши сообщение."
            } else {
                chatOutput.text = ChatResponder.reply(prompt, model.modelName)
                promptInput.setText("")
                status.text = "Ответ подготовлен локально. Интернет не используется."
            }
        }, params(top = 10))
        chatCard.addView(text("Важно: диалоговые ответы 0.1 пока базовые. Обучаемая символьная модель ещё не умеет понимать смысл произвольных вопросов.", 12, muted).apply {
            setPadding(0, dp(12), 0, 0)
        })
        root.addView(chatCard)

        root.addView(section("СОСТОЯНИЕ МОДЕЛИ", "Реальные параметры обучения"))
        val statsCard = card()
        stats = text("", 14, white)
        statsCard.addView(stats)
        root.addView(statsCard)

        status = text("●  Готово к работе • полностью офлайн", 12, green).apply {
            setPadding(dp(2), dp(18), dp(2), 0)
        }
        root.addView(status)
        root.addView(text("NEUROCHAT AI  /  EXPERIMENTAL BUILD", 10, muted).apply {
            gravity = Gravity.CENTER
            setPadding(0, dp(24), 0, 0)
            letterSpacing = 0.08f
        })
    }

    private fun refreshStats() {
        if (!::stats.isInitialized) return
        stats.text = "Имя модели     ${model.modelName}\n" +
            "Параметры       ${162 * 162 + 162}\n" +
            "Шаги обучения  ${model.trainingSteps}\n" +
            "Последний loss  ${"%.4f".format(model.lastLoss)}\n" +
            "Память            На устройстве"
    }

    private fun saveModel() {
        prefs.edit().putString("model", model.toJson()).apply()
    }

    private fun section(title: String, subtitle: String) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(0, dp(25), 0, dp(11))
        addView(text(title, 13, accent, true))
        addView(text(subtitle, 12, muted).apply { setPadding(0, dp(4), 0, 0) })
    }

    private fun card() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(16), dp(16), dp(16), dp(16))
        background = rounded(surface, 20, Color.rgb(37, 43, 72))
    }

    private fun label(value: String) = text(value, 10, muted, true).apply {
        letterSpacing = 0.08f
    }

    private fun rowOf(first: View, second: View) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        addView(first)
        addView(second)
    }

    private fun pill(value: String, color: Int) = TextView(this).apply {
        text = value
        textSize = 10f
        setTextColor(color)
        typeface = Typeface.DEFAULT_BOLD
        setPadding(dp(10), dp(7), dp(10), dp(7))
        background = rounded(Color.rgb(25, 45, 45), 30)
    }

    private fun text(value: String, size: Int, color: Int, bold: Boolean = false) =
        TextView(this).apply {
            text = value
            textSize = size.toFloat()
            setTextColor(color)
            if (bold) typeface = Typeface.DEFAULT_BOLD
            setLineSpacing(dp(3).toFloat(), 1f)
        }

    private fun edit(value: String, hintText: String) = EditText(this).apply {
        setText(value)
        hint = hintText
        textSize = 15f
        setTextColor(white)
        setHintTextColor(muted)
        setPadding(dp(14), dp(13), dp(14), dp(13))
        background = rounded(surface2, 14, Color.rgb(47, 54, 87))
        isSingleLine = false
    }

    private fun action(label: String, primary: Boolean, click: () -> Unit, layout: LinearLayout.LayoutParams) =
        Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.WHITE)
            background = if (primary) gradient() else rounded(Color.rgb(48, 40, 78), 14, accent)
            minHeight = dp(52)
            setPadding(dp(14), dp(10), dp(14), dp(10))
            elevation = if (primary) dp(3).toFloat() else 0f
            setOnClickListener { click() }
            layoutParams = layout
        }

    private fun gradient() = GradientDrawable(
        GradientDrawable.Orientation.LEFT_RIGHT,
        intArrayOf(accent2, accent, Color.rgb(177, 104, 255))
    ).apply { cornerRadius = dp(15).toFloat() }

    private fun rounded(color: Int, radius: Int, stroke: Int? = null) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radius).toFloat()
        if (stroke != null) setStroke(dp(1), stroke)
    }

    private fun params(top: Int = 0) = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.MATCH_PARENT,
        LinearLayout.LayoutParams.WRAP_CONTENT
    ).apply { topMargin = dp(top) }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
}