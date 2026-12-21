#include "runtime.h"
#include "bundle.h"
#include <dlfcn.h>

namespace {
constexpr int registry = -10000; // LUA_REGISTRYINDEX, Lua 5.1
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

bool Runtime::visit(lua_State* state, const char* config, size_t length, Callback emit, int generation) {
    if (!state || generation <= 0 || !checkstack(state, 8)) return false;
    const int top = gettop(state);
    // Each VM has its own registry, even if Unity reuses a lua_State address.
    // A positive generation is idle. A negative one still scans for classes.
    pushlightuserdata(state, &generationKey);
    rawget(state, registry);
    const double previous = tonumber(state, -1);
    settop(state, top);
    if (previous == generation) return true;

    pushlightuserdata(state, this);
    rawget(state, registry);
    bool ok = true;
    const bool first = type(state, -1) != function;
    if (first) {
        settop(state, top);
        ok = loadbuffer(state, kBundle, sizeof(kBundle) - 1, "@MajsoulMax") == 0;
        if (ok) {
            pushlstring(state, config, length);
            pushcclosure(state, emit, 0);
            pushnumber(state, generation);
            ok = pcall(state, 3, 1, 0) == 0 && type(state, -1) == function;
        }
        if (ok) {
            pushlightuserdata(state, this);
            pushvalue(state, -2);
            rawset(state, registry);
        }
    }
    if (ok) {
        const bool reload = !first && previous != -generation;
        if (reload) {
            pushlstring(state, config, length);
            pushnumber(state, generation);
        }
        ok = pcall(state, reload ? 2 : 0, 1, 0) == 0;
    }
    const bool scanning = ok && type(state, -1) != nil;
    if (!scanning || previous != -generation) {
        pushlightuserdata(state, &generationKey);
        pushnumber(state, scanning ? -generation : generation);
        rawset(state, registry);
    }
    settop(state, top);
    return ok;
}
