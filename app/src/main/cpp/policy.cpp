#include <jni.h>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <memory>
#include <vector>

namespace {
// The Java ORT environment registers an irrevocable JVM shutdown hook that
// pins its defining class loader. Keep the environment and session together
// instead. Mortal serializes open/run/close on the policy worker.
struct Policy {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "MajsoulMax"};
    Ort::Session session{nullptr};
    std::string output;

    Policy(const void* model, size_t length) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2).SetInterOpNumThreads(1);
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        session = Ort::Session(env, model, length, options);
        Ort::AllocatorWithDefaultOptions allocator;
        output = session.GetOutputNameAllocated(0, allocator).get();
    }
};
std::unique_ptr<Policy> policy;
} // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_chorusfruit_majsoulmax_Mortal_openPolicy(JNIEnv* env, jclass, jobject buffer) {
    auto* model = env->GetDirectBufferAddress(buffer);
    const auto length = env->GetDirectBufferCapacity(buffer);
    if (!model || length <= 0) return JNI_FALSE;
    try {
        policy = std::make_unique<Policy>(model, static_cast<size_t>(length));
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_io_github_chorusfruit_majsoulmax_Mortal_closePolicy(JNIEnv*, jclass) {
    policy.reset();
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_io_github_chorusfruit_majsoulmax_Mortal_scores(JNIEnv* env, jclass, jfloatArray obs, jbyteArray mask) {
    const auto actions = env->GetArrayLength(mask);
    const auto size = env->GetArrayLength(obs) - actions;
    if (!policy || !((actions == 46 && size == 1012 * 34) || (actions == 44 && size == 780 * 34))) return nullptr;
    try {
        std::vector<float> input(size);
        std::vector<jbyte> allowed(actions);
        env->GetFloatArrayRegion(obs, 0, size, input.data());
        if (env->ExceptionCheck()) return nullptr;
        env->GetByteArrayRegion(mask, 0, actions, allowed.data());
        if (env->ExceptionCheck()) return nullptr;

        auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t shape[]{1, size / 34, 34}, legal[]{1, actions};
        std::array<Ort::Value, 2> tensors{
            Ort::Value::CreateTensor<float>(cpu, input.data(), input.size(), shape, 3),
            Ort::Value::CreateTensor(cpu, allowed.data(), allowed.size(), legal, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
        };
        const char* names[]{"obs", "mask"};
        const char* output = policy->output.c_str();
        auto values = policy->session.Run(Ort::RunOptions{nullptr}, names, tensors.data(), tensors.size(), &output, 1);
        const auto info = values[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetElementCount() != static_cast<size_t>(actions)) return nullptr;
        auto result = env->NewFloatArray(actions);
        if (result) env->SetFloatArrayRegion(result, 0, actions, values[0].GetTensorData<float>());
        return result;
    } catch (...) {
        return nullptr;
    }
}
