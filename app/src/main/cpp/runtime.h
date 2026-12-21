#pragma once

#include <cstddef>

struct lua_State;
using Callback = int (*)(lua_State*);

// Resolve the ToLua LuaJIT 5.1 ABI as a unit. A missing operation disables the adapter.
struct Runtime {
    int (*gettop)(lua_State*);
    void (*settop)(lua_State*, int);
    int (*checkstack)(lua_State*, int);
    int (*type)(lua_State*, int);
    void (*pushlightuserdata)(lua_State*, void*);
    void (*pushnumber)(lua_State*, double);
    void (*pushlstring)(lua_State*, const char*, size_t);
    void (*pushcclosure)(lua_State*, Callback, int);
    void (*pushvalue)(lua_State*, int);
    void (*rawget)(lua_State*, int);
    void (*rawset)(lua_State*, int);
    const char* (*tolstring)(lua_State*, int, size_t*);
    double (*tonumber)(lua_State*, int);
    int (*pcall)(lua_State*, int, int, int);
    int (*loadbuffer)(lua_State*, const char*, size_t, const char*);

    char generationKey; // A second, distinct Lua registry key for this runtime.
    bool resolve(void* handle);
    bool visit(lua_State* state, const char* config, size_t length, Callback emit, int generation = 1);
};
