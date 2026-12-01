package com.neurochat.ai

import android.app.Activity
import android.app.AlertDialog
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
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

class MainActivity : Activity() {
    private data class ChatMessage(val fromUser: Boolean, val body: String)
    private data class Bot(
        val id: String,
        var name: String,
        var modelJson: String,
        val messages: MutableList<ChatMessage> = mutableListOf()
    )

    private val prefs by lazy { getSharedPreferences("neurochat_local", MODE_PRIVATE) }
    private val bots = mutableListOf<Bot>()
    private var activeBotId: String? = null
    private lateinit var model: NeuralModel
    private lateinit var root: LinearLayout
    private lateinit var status: TextView
    private lateinit var chatInput: EditText
    private lateinit var trainingInput: EditText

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
        window.decorView.systemUiVisibility = 0
        loadBots()
        showBotList()
    }

    private fun loadBots() {
        bots.clear()
        val raw = prefs.getString("bots_v2", null)
        if (!raw.isNullOrBlank()) {
            runCatching {
                val array = JSONArray(raw)
                for (i in 0 until array.length()) {
                    val obj = array.getJSONObject(i)
                    val messages = mutableListOf<ChatMessage>()
                    val history = obj.optJSONArray("messages") ?: JSONArray()
                    for (j in 0 until history.length()) {
                        val item = history.getJSONObject(j)
                        messages += ChatMessage(item.optBoolean("user"), item.optString("body"))
                    }
                    bots += Bot(
                        obj.getString("id"),
                        obj.optString("name", "Мой AI"),
                        obj.getString("model"),
                        messages
                    )
                }
            }.onFailure { bots.clear() }
        }

        // Import the single-model 0.1 save so an update does not erase the user's model.
        if (bots.isEmpty()) {
            val old = prefs.getString("model", null)
            val imported = runCatching { if (old.isNullOrBlank()) null else NeuralModel.fromJson(old) }.getOrNull()
            val first = imported ?: NeuralModel("Моя первая AI")
            bots += Bot("default", first.modelName, first.toJson())
            persistBots()
        }
    }

    private fun persistBots() {
        val array = JSONArray()
        bots.forEach { bot ->
            val history = JSONArray()
            bot.messages.forEach { message ->
                history.put(JSONObject().put("user", message.fromUser).put("body", message.body))
            }
            array.put(JSONObject()
                .put("id", bot.id)
                .put("name", bot.name)
                .put("model", bot.modelJson)
                .put("messages", history))
        }
        prefs.edit().putString("bots_v2", array.toString()).apply()
    }

    private fun activeBot(): Bot? = bots.firstOrNull { it.id == activeBotId }

    private fun createBot(name: String) {
        val cleanName = name.trim().ifBlank { "Новый AI" }
        val fresh = NeuralModel(cleanName)
        val bot = Bot(UUID.randomUUID().toString(), cleanName, fresh.toJson())
        bots.add(0, bot)
        persistBots()
        openBot(bot.id)
    }

    private fun openBot(id: String) {
        val bot = bots.firstOrNull { it.id == id } ?: return
        activeBotId = id
        model = runCatching { NeuralModel.fromJson(bot.modelJson) }.getOrElse { NeuralModel(bot.name) }
        showChat()
    }

    private fun deleteBot(bot: Bot) {
        AlertDialog.Builder(this)
            .setTitle("Удалить «${bot.name}»?")
            .setMessage("Переписка и локальная модель этого бота будут удалены.")
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Удалить") { _, _ ->
                bots.removeAll { it.id == bot.id }
                if (bots.isEmpty()) {
                    val fresh = NeuralModel("Моя первая AI")
                    bots += Bot(UUID.randomUUID().toString(), fresh.modelName, fresh.toJson())
                }
                persistBots()
                showBotList()
            }.show()
    }

    private fun renameBot(bot: Bot) {
        val field = edit(bot.name, "Имя бота")
        AlertDialog.Builder(this)
            .setTitle("Переименовать бота")
            .setView(field)
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Сохранить") { _, _ ->
                val name = field.text.toString().trim()
                if (name.isNotEmpty()) {
                    bot.name = name
                    runCatching { NeuralModel.fromJson(bot.modelJson).also { it.modelName = name; bot.modelJson = it.toJson() } }
                    persistBots()
                    if (activeBotId == bot.id) model.modelName = name
                    if (activeBotId == bot.id) showChat() else showBotList()
                }
            }.show()
    }

    private fun showBotList() {
        activeBotId = null
        val page = page()
        page.addView(text("ТВОЁ ПРОСТРАНСТВО AI", 12, accent, true))
        page.addView(text("Твои боты. Твои отдельные разговоры.", 29, white, true).apply {
            setPadding(0, dp(12), 0, dp(8))
        })
        page.addView(text("Каждый бот хранит свою модель и историю чата на этом устройстве.", 14, muted))
        page.addView(action("＋  Создать нового бота", true) { showCreateDialog() }, params(20))
        page.addView(section("МОИ БОТЫ", "${bots.size} локальных ${botWord(bots.size)}"), params(25))

        if (bots.isEmpty()) {
            val empty = card()
            empty.addView(text("Пока здесь пусто", 19, white, true))
            empty.addView(text("Создай первого бота — он появится в этом списке.", 14, muted).apply {
                setPadding(0, dp(7), 0, 0)
            })
            page.addView(empty)
        } else {
            bots.forEach { bot ->
                val item = card()
                val line = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                val info = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
                info.addView(text("✦  ${bot.name}", 17, white, true))
                info.addView(text(
                    if (bot.messages.isEmpty()) "Новый чат  •  ещё нет сообщений"
                    else "${bot.messages.size} сообщений  •  локальная модель",
                    12, muted
                ).apply { setPadding(0, dp(5), 0, 0) })
                line.addView(info, LinearLayout.LayoutParams(0, -2, 1f))
                line.addView(smallButton("✎") { renameBot(bot) })
                line.addView(smallButton("×", Color.rgb(80, 43, 61)) { deleteBot(bot) })
                item.addView(line)
                item.setOnClickListener { openBot(bot.id) }
                page.addView(item, params(10))
            }
        }
        page.addView(text("OFFLINE FIRST  •  NEUROCHAT AI 0.1", 10, muted).apply {
            gravity = Gravity.CENTER
            setPadding(0, dp(28), 0, 0)
            letterSpacing = 0.08f
        })
        status = text("●  Все данные хранятся на устройстве", 12, green)
        page.addView(status, params(12))
    }

    private fun showCreateDialog() {
        val field = edit("", "Например, Помощник, Учитель, GTA Bot")
        AlertDialog.Builder(this)
            .setTitle("Новый AI-бот")
            .setMessage("Придумай имя. Для него будет создана отдельная модель и отдельный чат.")
            .setView(field)
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Создать") { _, _ -> createBot(field.text.toString()) }
            .show()
    }

    private fun showChat() {
        val bot = activeBot() ?: return showBotList()
        model = runCatching { NeuralModel.fromJson(bot.modelJson) }.getOrElse { NeuralModel(bot.name) }
        val page = page()
        val top = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        top.addView(smallButton("‹", surface2) { showBotList() })
        val titleBlock = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        titleBlock.addView(text(bot.name, 20, white, true))
        titleBlock.addView(text("ЛОКАЛЬНЫЙ AI-ЧАТ", 10, green, true))
        top.addView(titleBlock, LinearLayout.LayoutParams(0, -2, 1f))
        top.addView(smallButton("⋯") { showBotActions(bot) })
        page.addView(top)
        page.addView(action("Обучение этой модели", false) { showTraining() }, params(14))

        val conversation = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        if (bot.messages.isEmpty()) {
            val welcome = card()
            welcome.addView(text("Привет! Это чат «${bot.name}» 👋", 18, white, true))
            welcome.addView(text("История этого бота хранится отдельно. Пока ответы базовые: модель версии 0.1 ещё не понимает смысл произвольных вопросов.", 13, muted).apply {
                setPadding(0, dp(8), 0, 0)
            })
            conversation.addView(welcome)
        } else {
            bot.messages.forEach { message ->
                val bubble = TextView(this).apply {
                    text = message.body
                    textSize = 15f
                    setTextColor(white)
                    setPadding(dp(14), dp(12), dp(14), dp(12))
                    background = rounded(
                        if (message.fromUser) Color.rgb(66, 48, 112) else surface2,
                        17,
                        if (message.fromUser) accent2 else Color.rgb(47, 54, 87)
                    )
                }
                val wrap = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = if (message.fromUser) Gravity.END else Gravity.START
                    addView(bubble, LinearLayout.LayoutParams(
                        (resources.displayMetrics.widthPixels * 0.78f).toInt(), -2
                    ))
                }
                conversation.addView(wrap, params(9))
            }
        }
        page.addView(conversation, params(16))

        chatInput = edit("", "Напиши сообщение…").apply {
            minLines = 2
            maxLines = 5
            gravity = Gravity.TOP or Gravity.START
        }
        page.addView(chatInput, params(14))
        page.addView(action("Отправить  →", true) { sendMessage() }, params(9))
        page.addView(text("Ответы 0.1 пока ограничены. Настоящее понимание языка — следующая задача разработки.", 12, muted).apply {
            setPadding(0, dp(12), 0, 0)
        }, params(8))
    }

    private fun sendMessage() {
        val bot = activeBot() ?: return
        val prompt = chatInput.text.toString().trim()
        if (prompt.isBlank()) return
        bot.messages += ChatMessage(true, prompt)
        bot.messages += ChatMessage(false, ChatResponder.reply(prompt, bot.name))
        bot.modelJson = model.toJson()
        persistBots()
        showChat()
    }

    private fun showBotActions(bot: Bot) {
        val options = arrayOf("Переименовать", "Удалить бота")
        AlertDialog.Builder(this)
            .setTitle(bot.name)
            .setItems(options) { _, which ->
                if (which == 0) renameBot(bot) else deleteBot(bot)
            }.show()
    }

    private fun showTraining() {
        val bot = activeBot() ?: return showBotList()
        val page = page()
        page.addView(smallButton("‹  Назад в чат", surface2) { showChat() })
        page.addView(text("ОБУЧЕНИЕ", 13, accent, true), params(20))
        page.addView(text(bot.name, 27, white, true), params(6))
        page.addView(text("Добавь примеры текста. Эта версия учится предсказывать следующий символ, а не понимать смысл.", 14, muted), params(7))
        trainingInput = edit(
            "Привет! Я ${bot.name}.\nЯ учусь на примерах текста.\nМоя задача — изучать закономерности языка.",
            "Вставь обучающий текст…"
        ).apply {
            minLines = 8
            gravity = Gravity.TOP or Gravity.START
        }
        page.addView(trainingInput, params(16))
        page.addView(action("Обучить модель", true) {
            val data = trainingInput.text.toString()
            if (data.length < 2) {
                status.text = "Добавь хотя бы два символа."
            } else {
                val loss = model.train(data, epochs = 5)
                bot.modelJson = model.toJson()
                persistBots()
                status.text = "Обучение завершено • loss ${"%.4f".format(loss)}"
            }
        }, params(12))
        page.addView(text("Параметры: ${162 * 162 + 162}\nШаги обучения: ${model.trainingSteps}\nПоследний loss: ${"%.4f".format(model.lastLoss)}", 14, white).apply {
            setPadding(0, dp(18), 0, 0)
        }, params(12))
        status = text("Готово к обучению", 12, green)
        page.addView(status, params(14))
    }

    private fun page(): LinearLayout {
        val scroll = ScrollView(this).apply {
            setBackgroundColor(bg)
            clipToPadding = false
            isFillViewport = true
        }
        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(20), dp(20), dp(30))
        }
        scroll.addView(root)
        setContentView(scroll)
        return root
    }

    private fun section(title: String, subtitle: String) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        addView(text(title, 13, accent, true))
        addView(text(subtitle, 12, muted).apply { setPadding(0, dp(4), 0, 0) })
    }

    private fun card() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(16), dp(16), dp(16), dp(16))
        background = rounded(surface, 19, Color.rgb(37, 43, 72))
        isClickable = true
        isFocusable = true
    }

    private fun smallButton(value: String, color: Int = Color.rgb(48, 40, 78), click: () -> Unit) =
        TextView(this).apply {
            text = value
            textSize = 19f
            gravity = Gravity.CENTER
            setTextColor(white)
            background = rounded(color, 12, Color.rgb(66, 58, 103))
            setOnClickListener { click() }
            layoutParams = LinearLayout.LayoutParams(dp(42), dp(42)).apply {
                marginStart = dp(6)
            }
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

    private fun action(label: String, primary: Boolean, click: () -> Unit) =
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
            layoutParams = params()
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

    private fun botWord(count: Int): String = when {
        count % 10 == 1 && count % 100 != 11 -> "бот"
        count % 10 in 2..4 && count % 100 !in 12..14 -> "бота"
        else -> "ботов"
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
}