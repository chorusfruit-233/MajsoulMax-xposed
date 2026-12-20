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
    LOAD(pushboolean, "lua_pushboolean");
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

bool Runtime::visit(lua_State* state, const char* config, size_t length, Callback emit) {
    if (!state || !checkstack(state, 8)) return false;
    const int top = gettop(state);

    // The registry belongs to this state. Reloading Unity creates a fresh registry,
    // even when the allocator recycles the lua_State pointer.
    pushlightuserdata(state, this);
    rawget(state, registry);
    bool ok = true;
    if (type(state, -1) == nil) {
        settop(state, top);
        ok = loadbuffer(state, kBundle, sizeof(kBundle) - 1, "@MajsoulMax") == 0;
        if (ok) {
            pushlstring(state, config, length);
            pushcclosure(state, emit, 0);
            ok = pcall(state, 2, 1, 0) == 0 && type(state, -1) == function;
        }
        if (ok) {
            pushlightuserdata(state, this);
            pushvalue(state, -2);
            rawset(state, registry);
        }
    }
    if (ok && type(state, -1) == function) {
        ok = pcall(state, 0, 1, 0) == 0;
        if (ok && type(state, -1) == nil) { // Finished installing (or timed out).
            pushlightuserdata(state, this);
            pushboolean(state, 0);
            rawset(state, registry);
        }
    }
    if (!ok) {
        pushlightuserdata(state, this);
        pushboolean(state, 0);
        rawset(state, registry);
    }
    settop(state, top);
    return ok;
}
