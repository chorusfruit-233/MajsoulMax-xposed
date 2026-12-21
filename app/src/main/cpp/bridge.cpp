#include "runtime.h"

#include <android/log.h>
#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include <jni.h>
#include <memory>
#include <string>

// LSPosed native API: https://github.com/LSPosed/LSPosed/wiki/Native-Hook
using LibraryLoaded = void (*)(const char*, void*);
struct NativeAPIEntries {
    uint32_t version;
    int (*hook)(void*, void*, void**);
    int (*unhook)(void*);
};

namespace {
using Update = int (*)(lua_State*, float, float);
const NativeAPIEntries* api = nullptr;
Runtime lua{};
Update original = nullptr;
std::atomic_flag installed = ATOMIC_FLAG_INIT;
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

int emit(lua_State* state) {
    if (lua.gettop(state) != 3 || lua.type(state, 1) != 3 || lua.type(state, 2) != 4 || lua.type(state, 3) != 3) return 0;
    double kind = lua.tonumber(state, 1);
    if (!(kind >= 1 && kind <= 5)) return 0;
    size_t length = 0;
    const char* data = lua.tolstring(state, 2, &length);
    const double generation = lua.tonumber(state, 3);
    if (generation >= 1 && generation <= INT32_MAX)
        dispatch(static_cast<int>(kind), data, length, static_cast<jint>(generation));
    return 0;
}

int update(lua_State* state, float dt, float unscaled) {
    // Run only on the game's Lua thread. Preserve the stack and always return ToLua's result.
    const auto snapshot = std::atomic_load(&config);
    if (snapshot && !lua.visit(state, snapshot->json.data(), snapshot->json.size(), emit, snapshot->generation)) {
        report("ToLua adapter inactive");
    }
    return original(state, dt, unscaled);
}

void loaded(const char* name, void* handle) {
    if (!name || !handle) return;
    const auto slash = std::strrchr(name, '/');
    if (std::strcmp(slash ? slash + 1 : name, "libtolua.so") != 0 || installed.test_and_set()) return;
    void* target = dlsym(handle, "tolua_update");
    if (!target || !lua.resolve(handle)) {
        report("Unsupported ToLua ABI");
        return;
    }
    if (api->hook(target, reinterpret_cast<void*>(update), reinterpret_cast<void**>(&original)) != 0) {
        report("ToLua callback unavailable");
    }
}
} // namespace

extern "C" [[gnu::visibility("default"), gnu::used]]
LibraryLoaded native_init(const NativeAPIEntries* entries) {
    if (!entries || !entries->hook) return nullptr;
    api = entries;
    return loaded;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_chorusfruit_majsoulmax_NativeBridge_configure(JNIEnv* env, jclass cls, jbyteArray payload, jint generation) {
    if (!api || !payload || generation < 1) return JNI_FALSE;
    const auto length = env->GetArrayLength(payload);
    if (length <= 0 || length > 384 * 1024) return JNI_FALSE;
    auto next = std::make_shared<Snapshot>();
    next->generation = generation;
    next->json.resize(length);
    env->GetByteArrayRegion(payload, 0, length, reinterpret_cast<jbyte*>(next->json.data()));
    if (env->ExceptionCheck()) return JNI_FALSE;
    // configure is serialized by NativeBridge. These JNI references are
    // process-wide and must never be replaced while dispatch is running.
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
