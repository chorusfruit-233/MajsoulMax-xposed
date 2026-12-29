#include "port.h"
#include "runtime.h"
#include <cassert>
#include <cstring>
#include <dlfcn.h>
extern "C" {
#include <lua.h>
#include <lualib.h>
#include <lauxlib.h>
}

// Stand in for the framework's hook installer. Use the real Lua 5.1 VM,
// process shim, embedded code and registry across successive runtimes.
using Update = int (*)(lua_State*, float, float);
static Update installed;
static bool refuse;
static int calls, delivered, version;
static Runtime current;

extern "C" [[gnu::visibility("default")]]
int tolua_update(lua_State*, float, float) { return ++calls; }

static int install(void* target, void* replacement, void** backup) {
    assert(target == reinterpret_cast<void*>(tolua_update) && !installed);
    *backup = target;
    installed = reinterpret_cast<Update>(replacement);
    return 0;
}

static int removeHook(void* target) {
    assert(target == reinterpret_cast<void*>(tolua_update) && installed);
    if (refuse) return -1;
    installed = nullptr;
    return 0;
}

static void receive(int kind, const char* data, size_t, int generation) {
    if (kind != 5) return;
    assert(std::strstr(data, "reset"));
    version = generation;
    ++delivered;
}

static void render(void* handle, lua_State* state, Callback emit, int epoch) {
    constexpr char panel[] = R"({"config":{"settings":{"panelSwitch":true}}})";
    assert(current.resolve(handle));
    assert(current.visit(state, panel, sizeof(panel) - 1, emit, epoch, epoch));
}

int main() {
    NativeAPIEntries api{1, install, removeHook};
    assert(!processPort());
    auto load = native_init(&api);
    assert(load && !native_init(&api));
    const auto* port = processPort();
    assert(port && port->version == 1 && port->attach(render, receive));
    void* handle = dlopen(nullptr, RTLD_NOW);
    load("other.so", handle);
    assert(!installed);
    load("game/libtolua.so", handle);
    load("libtolua.so", handle);
    auto L = luaL_newstate();
    luaL_openlibs(L);
    assert(luaL_dostring(L, R"(
        local c = {}
        local m = {type=c,__call=function() end,ParseFromString=function() return 1,nil,3 end}
        package.loaded.game_pb = {ResLogin=setmetatable(c,m)}
        function parse()
            cached = cached or m.ParseFromString
            assert(cached == m.ParseFromString)
            local a,b,c = cached({account_id=77})
            assert(a==1 and b==nil and c==3)
        end
    )") == 0);
    for (int i = 1; i <= 12; ++i) {
        assert(installed && installed(L, 0, 0) == i);
        assert(lua_gettop(L) == 0);
        assert(luaL_dostring(L, "parse()") == 0);
        assert(version == i && delivered == i * 2 - 1);
        refuse = true;
        assert(!port->detach(render) && installed);
        refuse = false;
        assert(port->detach(render) && !installed);
        current = Runtime{};
        assert(luaL_dostring(L, "parse()") == 0);
        assert(delivered == i * 2 - 1); // no call into retired code
        assert(port->attach(render, receive));
        assert(!port->attach(render, receive));
        assert(delivered == i * 2 && version == i); // buffered exactly once
    }
    assert(port->detach(render));
    lua_close(L);
    dlclose(handle);
}
