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
)

/** A shared CPU session per process. No model, native code or threads until requested. */
internal object Mortal {
    const val ASSET = "mortal/s42.onnx"
    private const val FEATURES = 1012 * 34
    private const val ACTIONS = 46
    private const val MODEL_BYTES = 43_673_425
    private val encoder by lazy { System.loadLibrary("mortal_encoder") }
    private val env by lazy {
        if (System.getProperty("java.vm.name") == "Dalvik") System.loadLibrary("onnxruntime")
        OrtEnvironment.getEnvironment()
    }
    private var session: OrtSession? = null

    @JvmStatic private external fun encode(data: ByteArray, reach: Boolean): FloatArray?

    fun fromModule(path: String, input: MortalInput) = recommend(input) {
        ZipFile(path).use { apk ->
            apk.getInputStream(checkNotNull(apk.getEntry("assets/$ASSET"))).use(::read)
        }
    }

    fun read(stream: InputStream): ByteBuffer {
        val model = ByteBuffer.allocateDirect(MODEL_BYTES)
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
        encoder
        require(input.labels.size == ACTIONS && input.reach.size == 37)
        val data = input.replay.encodeToByteArray()
        fun select(reach: Boolean): Int? {
            val obs = encode(data, reach) ?: return null
            require(obs.size == FEATURES + ACTIONS)
            val mask = ByteArray(ACTIONS) { i ->
                val offered = if (reach) i < 37 && input.reach[i] else input.labels[i].isNotBlank()
                if (offered && obs[FEATURES + i] == 1f) 1 else 0
            }
            if (mask.none { it == 1.toByte() }) return null
            val active = session ?: open(model()).also { session = it }
            return OnnxTensor.createTensor(env, FloatBuffer.wrap(obs, 0, FEATURES), longArrayOf(1, 1012, 34)).use { features ->
                OnnxTensor.createTensor(env, ByteBuffer.wrap(mask), longArrayOf(1, 46), OnnxJavaType.BOOL).use { legal ->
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
        Log.w(TAG, "Mortal-S42 暂不可用 · ${it.javaClass.simpleName}")
    }.getOrNull()
}
