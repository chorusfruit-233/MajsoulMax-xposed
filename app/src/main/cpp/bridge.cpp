#include "runtime.h"

#include <android/log.h>
#include <atomic>
#include <jni.h>
#include <memory>
#include <string>

namespace {
Runtime lua{};
bool resolved = false;
struct Snapshot {
    jint generation;
    std::string json;
};
// The settings thread publishes a whole snapshot. Only update() touches Lua.
std::shared_ptr<const Snapshot> config;
JavaVM* vm = nullptr;
jclass receiver = nullptr;
jmethodID on_event = nullptr;

void report(const char* msg) {
    __android_log_write(ANDROID_LOG_WARN, "MajsoulMax", msg);
}

void dispatch(int kind, const char* text, size_t size, jint generation) {
    if (!text || size > 256 * 1024) return;
    JNIEnv* env = nullptr;
    const auto status = vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
    if (status == JNI_EDETACHED) {
        if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK) return;
    } else if (status != JNI_OK || env->ExceptionCheck()) {
        return;
    }

    // Lua uses UTF-8, including four-byte characters which NewStringUTF cannot accept.
    auto bytes = env->NewByteArray(static_cast<jsize>(size));
    if (bytes) {
        env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(size), reinterpret_cast<const jbyte*>(text));
        if (!env->ExceptionCheck()) env->CallStaticVoidMethod(receiver, on_event, kind, bytes, generation);
        env->DeleteLocalRef(bytes);
    }
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        report("Module callback failed");
    }
    if (status == JNI_EDETACHED) vm->DetachCurrentThread();
}

void visit(void* handle, lua_State* state, Callback emit, int epoch) {
    if (!resolved) {
        resolved = true;
        if (!lua.resolve(handle)) {
            report("Unsupported ToLua ABI");
            lua.gettop = nullptr;
        }
    }
    const auto snapshot = std::atomic_load(&config);
    if (snapshot && lua.gettop &&
        !lua.visit(state, snapshot->json.data(), snapshot->json.size(), emit, snapshot->generation, epoch))
        report("ToLua adapter inactive");
}

void release(JNIEnv* env) {
    if (receiver) env->DeleteGlobalRef(receiver);
    receiver = nullptr;
    on_event = nullptr;
    std::atomic_store(&config, std::shared_ptr<const Snapshot>{});
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_io_github_chorusfruit_majsoulmax_NativeBridge_abort(JNIEnv* env, jclass) {
    release(env);
}

// The port is internal, obtained only from bootstrap() or the preceding
// generation's in-process saved state. Never accept it from service extras.
extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_chorusfruit_majsoulmax_NativeBridge_connect(JNIEnv*, jclass, jlong address) {
    auto* port = reinterpret_cast<const ProcessPort*>(address);
    return port && port->version == 1 && receiver && port->attach(visit, dispatch);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_chorusfruit_majsoulmax_NativeBridge_disconnect(JNIEnv* env, jclass, jlong address) {
    auto* port = reinterpret_cast<const ProcessPort*>(address);
    if (!port || !port->detach(visit)) return JNI_FALSE;
    // detach fences both render calls and Lua events before releasing the class.
    release(env);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_chorusfruit_majsoulmax_NativeBridge_configure(JNIEnv* env, jclass cls, jbyteArray payload, jint generation) {
    if (!payload || generation < 1) return JNI_FALSE;
    const auto length = env->GetArrayLength(payload);
    if (length <= 0 || length > 384 * 1024) return JNI_FALSE;
    auto next = std::make_shared<Snapshot>();
    next->generation = generation;
    next->json.resize(length);
    env->GetByteArrayRegion(payload, 0, length, reinterpret_cast<jbyte*>(next->json.data()));
    if (env->ExceptionCheck()) return JNI_FALSE;
    // Bound before connect, released only after disconnect.
    if (!receiver) {
        if (env->GetJavaVM(&vm) != JNI_OK) return JNI_FALSE;
        on_event = env->GetStaticMethodID(cls, "onEvent", "(I[BI)V");
        if (!on_event) return JNI_FALSE;
        receiver = static_cast<jclass>(env->NewGlobalRef(cls));
        if (!receiver) return JNI_FALSE;
    }
    std::atomic_store(&config, std::shared_ptr<const Snapshot>(std::move(next)));
    return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_chorusfruit_majsoulmax_MahjongEngine_rebind(JNIEnv* env, jclass cls, jlong address) {
    return address && env->RegisterNatives(cls, reinterpret_cast<const JNINativeMethod*>(address), 2) == JNI_OK;
}
