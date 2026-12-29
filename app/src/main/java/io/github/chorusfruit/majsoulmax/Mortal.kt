package io.github.chorusfruit.majsoulmax

import android.util.Log
import java.io.InputStream
import java.nio.ByteBuffer
import java.util.zip.ZipFile
import kotlinx.serialization.Serializable

@Serializable
internal data class MortalInput(
    val replay: String,
    val labels: List<String>,
    val reach: List<Boolean>,
    val indicator: String = "",
    val players: Int = 4,
) {
    // The joint sanma model stays loaded as win offers come and go.
    val model get() = if (players == 3) PolicyModel.SANMA else PolicyModel.S42
    private val winIndex get() = model.actions - 3
    val sanmaWinOffer get() = players == 3 && !labels.getOrNull(winIndex).isNullOrEmpty()
    val title get() = if (sanmaWinOffer) "三麻和牌（实验）" else model.title

    // Both win types share a logit. A pass is legal only on another player's
    // turn. Never interpret a missing win in the replay as a decision to pass.
    fun matchesWinOffer(obs: FloatArray, offset: Int): Boolean = when (labels[winIndex]) {
        "" -> true
        "荣和" -> obs[offset + winIndex] == 1f && obs[offset + model.actions - 1] == 1f
        "自摸" -> obs[offset + winIndex] == 1f && obs[offset + model.actions - 1] == 0f
        else -> false
    }

    fun describe(action: Int, discard: Int? = null): String {
        val label = if (action == 37) "立直 · " + labels[checkNotNull(discard)] else labels[action]
        val win = labels[winIndex]
        return when {
            win.isEmpty() || action == winIndex -> label
            action == model.actions - 1 -> "跳过荣和"
            else -> "放弃$win · $label"
        }
    }
}

internal enum class PolicyModel(val title: String, val asset: String, val channels: Int, val actions: Int) {
    S42("Mortal-S42", "mortal/s42.onnx", 1012, 46),
    SANMA("Mortal 三麻", "mortal/sanma.onnx", 780, 44),
}

/** A shared CPU session per process. No model, native code or threads until requested. */
internal object Mortal {
    private const val S42_BYTES = 43_673_425
    private val encoder by lazy { System.loadLibrary("mortal_encoder") }
    private val sanmaEncoder by lazy { System.loadLibrary("sanma_encoder") }
    private val runtime by lazy {
        if (System.getProperty("java.vm.name") == "Dalvik") System.loadLibrary("onnxruntime")
        System.loadLibrary("maxpolicy")
    }
    @JvmStatic private external fun openPolicy(model: ByteBuffer): Boolean
    @JvmStatic private external fun scores(obs: FloatArray, mask: ByteArray): FloatArray?
    @JvmStatic private external fun closePolicy()
    private var loaded: PolicyModel? = null

    @JvmStatic private external fun encode(data: ByteArray, reach: Boolean): FloatArray?
    @JvmStatic private external fun encodeSanma(data: ByteArray, reach: Boolean): FloatArray?

    @Synchronized
    fun release() {
        if (loaded != null) closePolicy()
        loaded = null
    }

    fun fromModule(path: String, input: MortalInput) = recommend(input) {
        ZipFile(path).use { apk ->
            apk.getInputStream(checkNotNull(apk.getEntry("assets/${input.model.asset}"))).use { read(it, input.model) }
        }
    }

    fun read(stream: InputStream, type: PolicyModel): ByteBuffer {
        if (type != PolicyModel.S42) {
            val bytes = stream.readBytes()
            return ByteBuffer.allocateDirect(bytes.size).apply { put(bytes); rewind() }
        }
        val model = ByteBuffer.allocateDirect(S42_BYTES)
        val buffer = ByteArray(65536)
        while (true) {
            val n = stream.read(buffer)
            if (n < 0) break
            model.put(buffer, 0, n)
        }
        check(!model.hasRemaining())
        model.rewind()
        return model
    }

    // Only teardown after stopping the policy worker can wait on this lock.
    @Synchronized
    fun recommend(input: MortalInput, model: () -> ByteBuffer): String? = runCatching {
        val type = input.model
        require(input.players in 3..4 && input.labels.size == type.actions && input.reach.size == 37)
        if (type != PolicyModel.S42) sanmaEncoder else encoder
        val size = type.channels * 34
        val data = input.replay.encodeToByteArray()
        fun select(reach: Boolean): Int? {
            val obs = (if (type != PolicyModel.S42) encodeSanma(data, reach) else encode(data, reach)) ?: return null
            require(obs.size == size + type.actions)
            if (!reach && !input.matchesWinOffer(obs, size)) return null
            val mask = ByteArray(type.actions) { i ->
                val offered = if (reach) i < 37 && input.reach[i] else input.labels[i].isNotBlank()
                if (offered && obs[size + i] == 1f) 1 else 0
            }
            if (mask.none { it == 1.toByte() }) return null
            if (loaded != type) {
                release()
                runtime
                check(openPolicy(model()))
                loaded = type
            }
            val q = checkNotNull(scores(obs, mask))
            val legal = mask.indices.filter { mask[it].toInt() == 1 }
            if (legal.any { !q[it].isFinite() }) return null
            return legal.maxByOrNull { q[it] }
        }
        val action = select(false) ?: return null
        // Riichi and its follow-up discard are separate decisions in mjai.
        val discard = if (action == 37) select(true) ?: return null else null
        input.describe(action, discard)
    }.onFailure {
        // Never log the replay or hand.
        Log.w(TAG, "${input.title} 暂不可用 · ${it.javaClass.simpleName}")
    }.getOrNull()
}
