package com.neurochat.ai

import android.app.Activity
import android.animation.AnimatorSet
import android.animation.ObjectAnimator
import android.view.animation.DecelerateInterpolator
import android.app.AlertDialog
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import android.graphics.Color
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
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
    private data class Corpus(val id: String, val name: String, val fileName: String, val chars: Long)
    private data class Bot(
        val id: String,
        var name: String,
        var modelJson: String,
        val messages: MutableList<ChatMessage> = mutableListOf(),
        var transformerJson: String? = null
    )

    private val prefs by lazy { getSharedPreferences("neurochat_local", MODE_PRIVATE) }
    private val bots = mutableListOf<Bot>()
    private val corpora = mutableListOf<Corpus>()
    private val corpusDir by lazy { File(filesDir, "corpora").apply { mkdirs() } }
    private val importRequestCode = 4102
    private var activeBotId: String? = null
    private lateinit var model: NeuralModel
    private lateinit var root: LinearLayout
    private lateinit var status: TextView
    private lateinit var chatInput: EditText
    private lateinit var pageScroll: ScrollView
    private lateinit var trainingInput: EditText
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var trainingInProgress = false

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
        loadCorpora()
        seedStarterCorpusIfNeeded()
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
                        messages,
                        obj.optString("transformer").takeIf { it.isNotBlank() && it != "null" }
                    )
                }
            }.onFailure { bots.clear() }
        }

        // Import the single-model 0.1 save so an update does not erase the user's model.
        if (bots.isEmpty() && raw == null) {
            val old = prefs.getString("model", null)
            val imported = runCatching { if (old.isNullOrBlank()) null else NeuralModel.fromJson(old) }.getOrNull()
            val first = imported ?: NeuralModel("Моя первая AI")
            bots += Bot("default", first.modelName, first.toJson())
            persistBots()
        }
    }

    private fun loadCorpora() {
        corpora.clear()
        val raw = prefs.getString("corpora_v1", null) ?: return
        runCatching {
            val array = JSONArray(raw)
            for (i in 0 until array.length()) {
                val item = array.getJSONObject(i)
                val fileName = item.getString("file")
                if (File(corpusDir, fileName).isFile) corpora.add(Corpus(item.getString("id"), item.getString("name"), fileName, item.optLong("chars")))
            }
        }.onFailure { corpora.clear() }
    }

    private fun seedStarterCorpusIfNeeded() {
        if (corpora.isNotEmpty()) return
        runCatching {
            val fileName = "neurochat_ru_starter.txt"
            assets.open("NeuroChat_RU_Starter_Corpus.txt").use { input ->
                File(corpusDir, fileName).outputStream().use { output -> input.copyTo(output) }
            }
            val file = File(corpusDir, fileName)
            corpora.add(Corpus("starter-ru-001", "NeuroChat Russian Starter Corpus", fileName, file.length()))
            persistCorpora()
        }
    }

    private fun persistCorpora() {
        val array = JSONArray()
        corpora.forEach { item -> array.put(JSONObject().put("id", item.id).put("name", item.name).put("file", item.fileName).put("chars", item.chars)) }
        prefs.edit().putString("corpora_v1", array.toString()).apply()
    }

    private fun importCorpora() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "text/plain"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        }
        startActivityForResult(intent, importRequestCode)
    }

    @Deprecated("Deprecated in Android API, retained for compatibility with minSdk 24")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != importRequestCode || resultCode != RESULT_OK || data == null) return
        val uris = mutableListOf<Uri>()
        data.clipData?.let { clip -> for (i in 0 until clip.itemCount) uris.add(clip.getItemAt(i).uri) }
            ?: data.data?.let { uris.add(it) }
        var imported = 0
        var skipped = 0
        uris.distinct().forEach { uri ->
            runCatching {
                val name = queryDisplayName(uri) ?: "corpus_" + System.currentTimeMillis() + ".txt"
                val content = contentResolver.openInputStream(uri)?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: error("Не удалось прочитать файл")
                require(content.isNotBlank()) { "Пустой файл" }
                require(content.length <= 20_000_000) { "Файл больше 20 МБ" }
                val id = UUID.randomUUID().toString()
                val storedName = id + ".txt"
                File(corpusDir, storedName).writeText(content, Charsets.UTF_8)
                corpora.add(Corpus(id, name.substringAfterLast('/').take(100), storedName, content.length.toLong()))
                imported++
            }.onFailure { skipped++ }
        }
        persistCorpora()
        if (activeBotId != null) showTraining() else showBotList()
        status.text = "Импортировано: " + imported + " • пропущено: " + skipped
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) return cursor.getString(0)
        }
        return null
    }

    private fun removeCorpus(corpus: Corpus) {
        AlertDialog.Builder(this).setTitle("Удалить корпус?")
            .setMessage("Файл «" + corpus.name + "» будет удалён из локальной библиотеки.")
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Удалить") { _, _ ->
                File(corpusDir, corpus.fileName).delete()
                corpora.removeAll { it.id == corpus.id }
                persistCorpora()
                showTraining()
            }.show()
    }

    private fun readAllCorpusText(): String = buildString {
        corpora.forEach { item ->
            val file = File(corpusDir, item.fileName)
            if (file.isFile) append(file.readText(Charsets.UTF_8)).append('\n')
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
                .put("transformer", bot.transformerJson ?: JSONObject.NULL)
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
                animateEntrance(item, bots.indexOf(bot) * 55L)
            }
        }
        page.addView(text("OFFLINE FIRST  •  NEUROCHAT AI 0.2", 10, muted).apply {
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
                animateEntrance(wrap, 0L)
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
        page.addView(text("Модель 0.1 учится на уровне символов и пока не умеет полноценно понимать смысл диалога. Контекстный Transformer — следующий этап.", 12, muted).apply {
            setPadding(0, dp(12), 0, 0)
        }, params(8))
        // Recreated chat screens must open at the newest message, not at the top.
        pageScroll.post { pageScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun sendMessage() {
        val bot = activeBot() ?: return
        val prompt = chatInput.text.toString().trim()
        if (prompt.isBlank()) return
        bot.messages += ChatMessage(true, prompt)
        chatInput.setText("")
        // Give the Transformer a role-labelled recent dialogue, not just the last user line.
        val dialoguePrompt = bot.messages.takeLast(6).joinToString("\\n") { message ->
            (if (message.fromUser) "Пользователь: " else "Ассистент: ") + message.body
        } + "\\nАссистент:"
        val continuation = runCatching {
            val transformer = bot.transformerJson?.let { TinyTransformer.fromJson(it) }
            if (transformer != null) transformer.generate(dialoguePrompt, 180)
            else model.generate(prompt, 180)
        }.getOrElse {
            "Ошибка генерации: ${it.message ?: "неизвестная ошибка"}"
        }
        val answer = (if (bot.transformerJson != null) continuation.removePrefix(dialoguePrompt) else continuation.removePrefix(prompt)).trim().ifBlank {
            "Модель пока не смогла продолжить текст. Ей требуется дополнительное обучение."
        }
        bot.messages += ChatMessage(false, answer)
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
        page.addView(text("TRAINING DATASETS", 13, accent, true), params(20))
        page.addView(text("Корпуса обучения", 27, white, true), params(6))
        page.addView(text("Импортируй несколько TXT-файлов. Они сохраняются в приватной памяти приложения и доступны офлайн.", 14, muted), params(7))
        page.addView(action("＋  Импортировать TXT-файлы", true) { importCorpora() }, params(14))
        page.addView(section("МОИ КОРПУСА", corpora.size.toString() + " файлов • " + corpora.sumOf { it.chars } + " символов"), params(20))
        if (corpora.isEmpty()) {
            val empty = card()
            empty.addView(text("Корпусов пока нет", 17, white, true))
            empty.addView(text("Выбери один или несколько TXT-файлов, чтобы собрать свой обучающий набор.", 13, muted).apply { setPadding(0, dp(7), 0, 0) })
            page.addView(empty)
        } else {
            corpora.forEach { item ->
                val cardView = card()
                val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
                val details = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
                details.addView(text(item.name, 14, white, true))
                details.addView(text(item.chars.toString() + " символов · TXT", 11, muted).apply { setPadding(0, dp(4), 0, 0) })
                row.addView(details, LinearLayout.LayoutParams(0, -2, 1f))
                row.addView(smallButton("×", Color.rgb(80, 43, 61)) { removeCorpus(item) })
                cardView.addView(row)
                page.addView(cardView, params(8))
            }
        }
        page.addView(action("🧠  Открыть NeuroChat Transformer 1.0", true) { showTransformerTraining() }, params(16))
        page.addView(section("ОБУЧЕНИЕ СТАРОЙ МОДЕЛИ", "Активная модель: " + bot.name), params(22))
        page.addView(text("Экспериментальный символьный движок 0.1. Количество эпох и Learning Rate больше не ограничены фиксированным диапазоном. Это всё ещё символьная модель, не Transformer.", 13, muted), params(6))
        val settings = card()
        settings.addView(text("ЭПОХИ", 12, accent, true))
        val epochsField = edit("20", "Например: 20 или 1000").apply {
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
        }
        settings.addView(epochsField, params(6))
        settings.addView(text("LEARNING RATE", 12, accent, true).apply { setPadding(0, dp(12), 0, 0) })
        val rateField = edit("0.03", "Любое положительное число, например 0.03").apply {
            inputType = android.text.InputType.TYPE_CLASS_NUMBER or android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL
        }
        settings.addView(rateField, params(6))
        page.addView(settings, params(12))

        val stats = text("Параметров: 26 406\\nШагов обучения: ${model.trainingSteps}\\nTrain loss: ${"%.4f".format(model.lastLoss)}\\nValidation loss: ${"%.4f".format(model.lastValidationLoss)}", 13, white)
        page.addView(stats, params(10))
        val chart = TrainingChartView()
        chart.setPadding(dp(8), dp(8), dp(8), dp(8))
        page.addView(chart, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(190)).apply { topMargin = dp(12) })
        page.addView(text("График обновляется после каждой эпохи. Синий — Train Loss, фиолетовый — Validation Loss.", 11, muted), params(4))
        status = text("Готово к обучению", 12, green)
        page.addView(status, params(8))
        page.addView(action("▶  Начать обучение", true) {
            if (trainingInProgress) return@action
            val dataset = readAllCorpusText()
            if (dataset.length < 20) {
                status.text = "Добавь корпус минимум из 20 символов"
                return@action
            }
            val epochs = epochsField.text.toString().toLongOrNull()
            val rate = rateField.text.toString().toFloatOrNull()
            if (epochs == null || epochs < 1L) {
                status.text = "Укажи количество эпох от 1 и выше"
                return@action
            }
            if (rate == null || !rate.isFinite() || rate <= 0f) {
                status.text = "Learning Rate должен быть положительным числом"
                return@action
            }
            trainingInProgress = true
            chart.clear()
            status.text = "Обучение запущено: 0/$epochs"
            Thread {
                val result = runCatching {
                    model.train(dataset, epochs, rate) { epoch, trainLoss, validationLoss ->
                        mainHandler.post {
                            chart.addPoint(trainLoss, validationLoss)
                            status.text = "Эпоха $epoch/$epochs • train: ${"%.4f".format(trainLoss)} • val: ${"%.4f".format(validationLoss)}"
                            stats.text = "Параметров: 26 406\\nШагов обучения: ${model.trainingSteps}\\nTrain loss: ${"%.4f".format(trainLoss)}\\nValidation loss: ${"%.4f".format(validationLoss)}"
                        }
                    }
                }
                mainHandler.post {
                    trainingInProgress = false
                    result.onSuccess { loss ->
                        bot.modelJson = model.toJson()
                        persistBots()
                        status.text = "Готово • train: ${"%.4f".format(loss)} • val: ${"%.4f".format(model.lastValidationLoss)}"
                    }.onFailure { error ->
                        status.text = "Ошибка обучения: ${error.message ?: "неизвестная ошибка"}"
                    }
                }
            }.start()
        }, params(12))
        page.addView(text("Примечание: текущая модель учится предсказывать следующий символ по предыдущему. Для осмысленного диалога следующим этапом станет собственный Transformer с контекстным attention, backpropagation и AdamW.", 12, muted).apply { setPadding(0, dp(12), 0, 0) }, params(8))
    }

    private fun showTransformerTraining() {
        val bot = activeBot() ?: return showBotList()
        val page = page()
        page.addView(smallButton("‹  Назад к обучению", surface2) { showTraining() })
        page.addView(text("NEUROCHAT ENGINE 1.0", 13, accent, true), params(18))
        page.addView(text("Собственный Decoder-only Transformer", 25, white, true), params(6))
        page.addView(text("Новая модель обучается с нуля и хранится отдельно от старой символьной модели. Используются 256 byte-токенов, а генерация ограничена корректными последовательностями UTF-8.", 13, muted), params(8))
        val architecture = card()
        architecture.addView(text("Архитектура первого эксперимента", 16, white, true))
        architecture.addView(text("1 Transformer block • Hidden 16 • 2 attention heads • Context 16 bytes • FFN 32 • 256 byte tokens • AdamW", 13, muted).apply { setPadding(0, dp(7), 0, 0) })
        architecture.addView(text("Это маленькая проверочная конфигурация для телефона, не финальная модель 4×192.", 12, green).apply { setPadding(0, dp(7), 0, 0) })
        page.addView(architecture, params(12))
        val settings = card()
        settings.addView(text("ЭПОХИ", 12, accent, true))
        val epochs = edit("10", "Например: 10 или 100").apply { inputType = android.text.InputType.TYPE_CLASS_NUMBER }
        settings.addView(epochs, params(6))
        settings.addView(text("LEARNING RATE", 12, accent, true).apply { setPadding(0, dp(10), 0, 0) })
        val rate = edit("0.001", "Например: 0.001").apply { inputType = android.text.InputType.TYPE_CLASS_NUMBER or android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL }
        settings.addView(rate, params(6))
        settings.addView(text("SAMPLES PER EPOCH", 12, accent, true).apply { setPadding(0, dp(10), 0, 0) })
        val samples = edit("8", "От 1 до 32 для телефона").apply { inputType = android.text.InputType.TYPE_CLASS_NUMBER }
        settings.addView(samples, params(6))
        page.addView(settings, params(12))
        val stats = text("Параметров: ${TinyTransformer.create(1).trainableParameters} • Шагов: 0", 12, white)
        page.addView(stats, params(8))
        val chart = TrainingChartView()
        page.addView(chart, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(190)).apply { topMargin = dp(10) })
        status = text("Transformer ещё не обучен", 12, green)
        page.addView(status, params(8))
        page.addView(action("▶  Обучить Transformer", true) {
            if (trainingInProgress) return@action
            val data = readAllCorpusText()
            if (data.toByteArray(Charsets.UTF_8).size <= TinyTransformer.CONTEXT + 3) {
                status.text = "Добавь более длинный TXT-корпус"
                return@action
            }
            val epochCount = epochs.text.toString().toLongOrNull()
            val lr = rate.text.toString().toFloatOrNull()
            val sampleCount = samples.text.toString().toIntOrNull()
            if (epochCount == null || epochCount < 1L || lr == null || !lr.isFinite() || lr <= 0f || sampleCount == null || sampleCount !in 1..32) {
                status.text = "Проверь эпохи, Learning Rate и Samples (1–32)"
                return@action
            }
            trainingInProgress = true
            chart.clear()
            status.text = "Подготовка Transformer…"
            Thread {
                val result = runCatching {
                    val engine = bot.transformerJson?.let { TinyTransformer.fromJson(it) } ?: TinyTransformer.create()
                    engine.train(data, epochCount, lr, sampleCount) { ep, trainLoss, valLoss ->
                        bot.transformerJson = engine.toJson()
                        mainHandler.post {
                            chart.addPoint(trainLoss, valLoss)
                            stats.text = "Параметров: ${engine.trainableParameters} • Шагов: ${engine.trainingSteps}\\nTrain loss: ${"%.4f".format(trainLoss)} • Val loss: ${"%.4f".format(valLoss)}"
                            status.text = "Эпоха $ep/$epochCount • Transformer обучается"
                        }
                    }
                    engine
                }
                mainHandler.post {
                    trainingInProgress = false
                    result.onSuccess { engine ->
                        bot.transformerJson = engine.toJson()
                        persistBots()
                        status.text = "Transformer сохранён • train ${"%.4f".format(engine.lastTrainLoss)} • val ${"%.4f".format(engine.lastValidationLoss)}"
                        stats.text = "Параметров: ${engine.trainableParameters} • Шагов: ${engine.trainingSteps}\\nTrain loss: ${"%.4f".format(engine.lastTrainLoss)} • Val loss: ${"%.4f".format(engine.lastValidationLoss)}"
                    }.onFailure { error ->
                        status.text = "Ошибка: ${error.message ?: "неизвестная"}"
                    }
                }
            }.start()
        }, params(12))
        page.addView(text("Важно: UTF-8 генерация теперь не должна выдавать символы замены «�». Контекст пока всего 16 байтов, поэтому история передаётся, но модель физически видит только её последние 16 байтов. Следующий этап — расширение контекста с миграцией сохранённых весов.", 12, muted), params(10))
    }

    private inner class TrainingChartView : View(this@MainActivity) {
        private val train = mutableListOf<Float>()
        private val validation = mutableListOf<Float>()
        private val trainPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(80, 190, 255); style = Paint.Style.STROKE; strokeWidth = dp(2).toFloat()
        }
        private val validationPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(185, 105, 255); style = Paint.Style.STROKE; strokeWidth = dp(2).toFloat()
        }
        private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(55, 62, 91); style = Paint.Style.STROKE; strokeWidth = dp(1).toFloat()
        }
        fun clear() { train.clear(); validation.clear(); invalidate() }
        fun addPoint(trainLoss: Float, validationLoss: Float) {
            if (trainLoss.isFinite() && validationLoss.isFinite()) {
                train.add(trainLoss); validation.add(validationLoss); invalidate()
            }
        }
        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val left = dp(12).toFloat()
            val right = width - dp(12).toFloat()
            val top = dp(12).toFloat()
            val bottom = height - dp(12).toFloat()
            for (i in 0..3) {
                val y = top + (bottom - top) * i / 3f
                canvas.drawLine(left, y, right, y, gridPaint)
            }
            if (train.size < 2) return
            val all = train + validation
            val min = (all.minOrNull() ?: 0f).coerceAtMost(0f)
            val max = (all.maxOrNull() ?: 1f).coerceAtLeast(min + 0.001f)
            fun draw(values: List<Float>, paint: Paint) {
                val path = Path()
                values.forEachIndexed { index, value ->
                    val x = left + (right - left) * index / (values.size - 1).coerceAtLeast(1)
                    val y = bottom - ((value - min) / (max - min)) * (bottom - top)
                    if (index == 0) path.moveTo(x, y) else path.lineTo(x, y)
                }
                canvas.drawPath(path, paint)
            }
            draw(train, trainPaint)
            draw(validation, validationPaint)
        }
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
        pageScroll = scroll
        scroll.addView(root)
        setContentView(scroll)
        animateEntrance(root, 0L, 260L)
        return root
    }

    /**
     * Subtle entrance motion used for screens, bot cards and chat bubbles.
     * Text generation itself must be streamed from the real model engine;
     * this animation never fabricates or reveals placeholder AI text.
     */
    private fun animateEntrance(view: View, delay: Long = 0L, duration: Long = 220L) {
        view.alpha = 0f
        view.translationY = dp(9).toFloat()
        val fade = ObjectAnimator.ofFloat(view, View.ALPHA, 0f, 1f)
        val slide = ObjectAnimator.ofFloat(view, View.TRANSLATION_Y, dp(9).toFloat(), 0f)
        AnimatorSet().apply {
            playTogether(fade, slide)
            this.duration = duration
            startDelay = delay
            interpolator = DecelerateInterpolator()
            start()
        }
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