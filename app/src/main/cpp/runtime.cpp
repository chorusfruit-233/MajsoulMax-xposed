#include "runtime.h"
#include "bundle.h"
#include <dlfcn.h>

namespace {
constexpr int registry = -10000; // LUA_REGISTRYINDEX, Lua 5.1
constexpr char tick[] = "io.github.chorusfruit.majsoulmax.tick";
constexpr int nil = 0, function = 6;
}

bool Runtime::resolve(void* handle) {
    if (!handle) return false;
#define LOAD(field, symbol) \
    field = reinterpret_cast<decltype(field)>(dlsym(handle, symbol)); \
    if (!field) return false
    LOAD(gettop, "lua_gettop");
    LOAD(settop, "lua_settop");
    LOAD(checkstack, "lua_checkstack");
    LOAD(type, "lua_type");
    LOAD(pushlightuserdata, "lua_pushlightuserdata");
    LOAD(pushnumber, "lua_pushnumber");
    LOAD(pushlstring, "lua_pushlstring");
    LOAD(pushcclosure, "lua_pushcclosure");
    LOAD(pushvalue, "lua_pushvalue");
    LOAD(rawget, "lua_rawget");
    LOAD(rawset, "lua_rawset");
    LOAD(tolstring, "lua_tolstring");
    LOAD(tonumber, "lua_tonumber");
    LOAD(pcall, "lua_pcall");
    LOAD(loadbuffer, "luaL_loadbuffer");
#undef LOAD
    return true;
}

bool Runtime::visit(lua_State* state, const char* config, size_t length, Callback emit, int generation, int epoch) {
    if (!state || generation <= 0 || !checkstack(state, 8)) return false;
    const int top = gettop(state);
    // The emit closure belongs to the process shim, unlike this runtime's
    // address. Tag each VM independently, including VMs created after upgrade.
    constexpr double stride = 4294967296.0;
    const double stamp = epoch * stride + generation;
    pushlightuserdata(state, reinterpret_cast<void*>(emit));
    rawget(state, registry);
    const double previous = tonumber(state, -1);
    settop(state, top);
    if (previous == stamp) return true;

    pushlstring(state, tick, sizeof(tick) - 1);
    rawget(state, registry);
    bool ok = true;
    const double last = previous < 0 ? -previous : previous;
    const bool first = type(state, -1) != function || last < epoch * stride;
    if (first) {
        // The preceding Lua closure hands over the in-VM protocol state.
        // No lua_State or module-owned C callback is saved in Java.
        ok = loadbuffer(state, kBundle, sizeof(kBundle) - 1, "@MajsoulMax") == 0;
        if (ok) {
            pushlstring(state, config, length);
            pushcclosure(state, emit, 0);
            pushnumber(state, generation);
            pushvalue(state, top + 1);
            ok = pcall(state, 4, 1, 0) == 0 && type(state, -1) == function;
        }
        if (ok) {
            pushlstring(state, tick, sizeof(tick) - 1);
            pushvalue(state, -2);
            rawset(state, registry);
        }
    }
    if (ok) {
        const bool reload = !first && previous != -stamp;
        if (reload) {
            pushlstring(state, config, length);
            pushnumber(state, generation);
        }
        ok = pcall(state, reload ? 2 : 0, 1, 0) == 0;
    }
    const bool scanning = ok && type(state, -1) != nil;
    if (!scanning || previous != -stamp) {
        pushlightuserdata(state, reinterpret_cast<void*>(emit));
        pushnumber(state, scanning ? -stamp : stamp);
        rawset(state, registry);
    }
    settop(state, top);
    return ok;
}
