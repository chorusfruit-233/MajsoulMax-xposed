#include "port.h"

#include <chrono>
#include <cstring>
#include <dlfcn.h>
#ifdef __ANDROID__
#include <jni.h>
#endif
#include <mutex>
#include <string>
#include <vector>

// LSPosed keeps the library notification for the lifetime of the process.
// This small, NODELETE shim owns no Java state. The frame hook is removable.
namespace {
using Update = int (*)(lua_State*, float, float);
const NativeAPIEntries* api = nullptr;
void* tolua = nullptr;
Update target = nullptr, original = nullptr;
std::recursive_timed_mutex gate;
Frame frame = nullptr;
Deliver deliver = nullptr;
int epoch = 0;
int (*gettop)(lua_State*);
int (*type)(lua_State*, int);
double (*tonumber)(lua_State*, int);
const char* (*tolstring)(lua_State*, int, size_t*);

// Existing Lua wrappers can still receive messages while the hook is absent.
// Keep only private table events, never requests bound for an old HTTP endpoint.
struct Event { std::string payload; int version; };
std::vector<Event> pending;
size_t queued = 0;
bool overflow = false;

int emit(lua_State* state) {
    std::lock_guard lock(gate);
    if (gettop(state) != 3 || type(state, 1) != 3 || type(state, 2) != 4 || type(state, 3) != 3) return 0;
    const double kind = tonumber(state, 1), version = tonumber(state, 3);
    if (!(kind >= 1 && kind <= 5 && version >= 1 && version <= INT32_MAX)) return 0;
    size_t length = 0;
    const char* data = tolstring(state, 2, &length);
    if (!data || length > 256 * 1024) return 0;
    if (deliver) {
        deliver(static_cast<int>(kind), data, length, static_cast<int>(version));
    } else if (kind == 5 && !overflow) {
        if (pending.size() >= 1024 || queued + length > 1024 * 1024) {
            pending.clear();
            pending.push_back({R"({"name":"sync"})", static_cast<int>(version)});
            overflow = true;
        } else {
            pending.push_back({std::string(data, length), static_cast<int>(version)});
            queued += length;
        }
    }
    return 0;
}

int update(lua_State* state, float dt, float unscaled) {
    // Also fences callers that entered the trampoline just before unhook.
    std::lock_guard lock(gate);
    if (!frame) return target(state, dt, unscaled);
    frame(tolua, state, emit, epoch);
    return original(state, dt, unscaled);
}

bool install() {
    if (!tolua) return true; // Unity has not loaded ToLua yet.
    return target && api->hook(reinterpret_cast<void*>(target), reinterpret_cast<void*>(update),
                               reinterpret_cast<void**>(&original)) == 0;
}

void loaded(const char* name, void* handle) {
    if (!name || !handle) return;
    const auto slash = std::strrchr(name, '/');
    if (std::strcmp(slash ? slash + 1 : name, "libtolua.so") != 0) return;
    std::lock_guard lock(gate);
    if (tolua) return;
    tolua = handle;
#define LOAD(field, symbol) \
    field = reinterpret_cast<decltype(field)>(dlsym(handle, symbol)); \
    if (!field) return
    LOAD(gettop, "lua_gettop");
    LOAD(type, "lua_type");
    LOAD(tonumber, "lua_tonumber");
    LOAD(tolstring, "lua_tolstring");
    LOAD(target, "tolua_update");
#undef LOAD
    if (frame && !install()) target = nullptr;
}

bool attach(Frame next, Deliver send) {
    std::lock_guard lock(gate);
    if (!api || frame || !install()) return false;
    ++epoch;
    frame = next;
    deliver = send;
    for (const auto& event : pending) send(5, event.payload.data(), event.payload.size(), event.version);
    pending.clear();
    queued = 0;
    overflow = false;
    return true;
}

bool detach(Frame current) {
    // A frame may be waiting on Android's UI thread. Refuse this request
    // with the old generation intact rather than blocking that same thread.
    std::unique_lock lock(gate, std::defer_lock);
    if (!lock.try_lock_for(std::chrono::milliseconds(150)) || frame != current) return false;
    if (target && (!api->unhook || api->unhook(reinterpret_cast<void*>(target)) != 0)) return false;
    frame = nullptr;
    deliver = nullptr;
    original = nullptr;
    return true;
}
const ProcessPort port{1, attach, detach};
} // namespace

extern "C" [[gnu::visibility("default"), gnu::used]]
LibraryLoaded native_init(const NativeAPIEntries* entries) {
    if (!entries || !entries->hook || api) return nullptr;
    api = entries;
    return loaded;
}

const ProcessPort* processPort() {
    return api ? &port : nullptr;
}

#ifdef __ANDROID__
extern "C" JNIEXPORT jlong JNICALL
Java_io_github_chorusfruit_majsoulmax_NativeBridge_bootstrap(JNIEnv*, jclass) {
    return reinterpret_cast<jlong>(processPort());
}
#endif
