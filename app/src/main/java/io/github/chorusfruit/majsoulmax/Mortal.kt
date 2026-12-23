package io.github.chorusfruit.majsoulmax

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.FloatBuffer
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
    val model get() = if (players == 3) PolicyModel.SANMA else PolicyModel.S42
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
    private val env by lazy {
        if (System.getProperty("java.vm.name") == "Dalvik") System.loadLibrary("onnxruntime")
        OrtEnvironment.getEnvironment()
    }
    private var session: OrtSession? = null
    private var loaded: PolicyModel? = null

    @JvmStatic private external fun encode(data: ByteArray, reach: Boolean): FloatArray?
    @JvmStatic private external fun encodeSanma(data: ByteArray, reach: Boolean): FloatArray?

    fun fromModule(path: String, input: MortalInput) = recommend(input) {
        ZipFile(path).use { apk ->
            apk.getInputStream(checkNotNull(apk.getEntry("assets/${input.model.asset}"))).use { read(it, input.model) }
        }
    }

    fun read(stream: InputStream, type: PolicyModel): ByteBuffer {
        if (type == PolicyModel.SANMA) {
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

    private fun open(model: ByteBuffer) = OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        options.addConfigEntry("session.intra_op.allow_spinning", "0")
        env.createSession(model, options)
    }

    // Block only the dedicated policy worker. Teardown, draws and the rule
    // engine never acquire this lock or wait on a cold model load.
    @Synchronized
    fun recommend(input: MortalInput, model: () -> ByteBuffer): String? = runCatching {
        val type = input.model
        require(input.players in 3..4 && input.labels.size == type.actions && input.reach.size == 37)
        if (type == PolicyModel.SANMA) sanmaEncoder else encoder
        val size = type.channels * 34
        val data = input.replay.encodeToByteArray()
        fun select(reach: Boolean): Int? {
            val obs = (if (type == PolicyModel.SANMA) encodeSanma(data, reach) else encode(data, reach)) ?: return null
            require(obs.size == size + type.actions)
            val mask = ByteArray(type.actions) { i ->
                val offered = if (reach) i < 37 && input.reach[i] else input.labels[i].isNotBlank()
                if (offered && obs[size + i] == 1f) 1 else 0
            }
            if (mask.none { it == 1.toByte() }) return null
            if (loaded != type) {
                session?.close()
                session = null
            }
            val active = session ?: open(model()).also {
                session = it
                loaded = type
            }
            val shape = longArrayOf(1, type.channels.toLong(), 34)
            return OnnxTensor.createTensor(env, FloatBuffer.wrap(obs, 0, size), shape).use { features ->
                OnnxTensor.createTensor(env, ByteBuffer.wrap(mask), longArrayOf(1, type.actions.toLong()), OnnxJavaType.BOOL).use { legal ->
                    active.run(mapOf("obs" to features, "mask" to legal)).use { result ->
                        val q = (result[0] as OnnxTensor).floatBuffer
                        mask.indices.filter { mask[it].toInt() == 1 && q[it].isFinite() }.maxByOrNull { q[it] }
                    }
                }
            }
        }
        val action = select(false) ?: return null
        // Riichi and its follow-up discard are separate decisions in mjai.
        if (action == 37) {
            val discard = select(true) ?: return null
            "立直 · " + input.labels[discard]
        } else input.labels[action]
    }.onFailure {
        // Never log the replay or hand.
        Log.w(TAG, "${input.model.title} 暂不可用 · ${it.javaClass.simpleName}")
    }.getOrNull()
}
