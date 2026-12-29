#pragma once

#include <cstddef>
#include <cstdint>

struct lua_State;
using Callback = int (*)(lua_State*);

// Only the framework's library notification and the Lua C closure have process
// lifetime. No C++ objects, class references or module callbacks cross this ABI.
using Frame = void (*)(void* handle, lua_State*, Callback, int epoch);
using Deliver = void (*)(int, const char*, size_t, int);
struct ProcessPort {
    uint32_t version;
    bool (*attach)(Frame, Deliver);
    bool (*detach)(Frame);
};

using LibraryLoaded = void (*)(const char*, void*);
struct NativeAPIEntries {
    uint32_t version;
    int (*hook)(void*, void*, void**);
    int (*unhook)(void*);
};

extern "C" LibraryLoaded native_init(const NativeAPIEntries*);
const ProcessPort* processPort();
