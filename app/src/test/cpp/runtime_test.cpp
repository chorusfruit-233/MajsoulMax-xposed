#include "runtime.h"
#include <cassert>
#include <cstring>
#include <dlfcn.h>
extern "C" {
#include <lua.h>
#include <lualib.h>
#include <lauxlib.h>
}

static int events;
static int lastGeneration, privateEvents;
static int receive(lua_State* L) {
    assert(lua_gettop(L) == 3);
    lastGeneration = lua_tointeger(L, 3);
    if (lua_tointeger(L, 1) == 5) {
        assert(std::strstr(lua_tostring(L, 2), "reset") != nullptr);
        ++privateEvents;
        return 0;
    }
    assert(lua_tointeger(L, 1) == 4);
    assert(std::strcmp(lua_tostring(L, 2), "已接入游戏数据") == 0);
    ++events;
    return 0;
}

int main() {
    Runtime runtime{};
    assert(!runtime.resolve(nullptr));
    auto handle = dlopen(nullptr, RTLD_NOW);
    assert(runtime.resolve(handle));
    constexpr char config[] = R"json({
      "config":{"settings":{"modSwitch":true,"helperSwitch":false}, "profile":{
        "mainChar":200001,"charSkin":{},"viewsPresets":[[]],"presetIndex":0,
        "nickname":"本机","title":8,"verified":0,"loadingBg":[]}},
      "catalog":{"character":[200001],"skin":[400101]}
    })json";
    for (int i = 1; i <= 2; ++i) {
        auto L = luaL_newstate();
        luaL_openlibs(L);
        assert(luaL_dostring(L, R"lua(
          local login = {}
          local methods = {type=login, __call=function() end}
          function methods.ParseFromString(self)
              self.account_id, self.account = 12, {nickname="original"}
              return "ok",nil,42
          end
          local function empty()
              local class = {}
              return setmetatable(class, {type=class, __call=function() end, ParseFromString=function() end})
          end
          package.loaded.cli_lobby_pb = {ResLogin=setmetatable(login, methods),
              ResFetchInfo=empty(), ResAuthGame=empty()}
        )lua") == 0);
        lua_pushinteger(L, 123);
        for (int n = 0; n < 200; ++n) {
            assert(runtime.visit(L, config, sizeof(config)-1, receive));
            assert(lua_gettop(L) == 1 && lua_tointeger(L, 1) == 123);
        }
        assert(luaL_dostring(L, R"lua(
          local parsed = {}
          local a, b, c = getmetatable(package.loaded.cli_lobby_pb.ResLogin).ParseFromString(parsed)
          assert(a == "ok" and b == nil and c == 42)
          assert(parsed.account.nickname == "本机" and parsed.account.avatar_id == 400101)
        )lua") == 0);
        assert(events == i && lastGeneration == 1);
        constexpr char off[] = R"json({"config":{"settings":{"modSwitch":false}}})json";
        assert(luaL_dostring(L, "parse=getmetatable(package.loaded.cli_lobby_pb.ResLogin).ParseFromString") == 0);
        for (int gen = 2; gen <= 30; ++gen) {
            bool active = gen % 2 != 0;
            assert(runtime.visit(L, active ? config : off, active ? sizeof(config)-1 : sizeof(off)-1, receive, gen));
            // Invalid JSON at the same generation is never parsed a second time.
            assert(runtime.visit(L, "{", 1, receive, gen));
            assert(luaL_dostring(L, R"lua(
              assert(parse == getmetatable(package.loaded.cli_lobby_pb.ResLogin).ParseFromString)
              local data = {}
              local a,b,c = parse(data)
              assert(a == "ok" and b == nil and c == 42)
              nickname = data.account.nickname
            )lua") == 0);
            lua_getglobal(L, "nickname");
            assert(std::strcmp(lua_tostring(L, -1), active ? "本机" : "original") == 0);
            lua_pop(L, 1);
            assert(lua_gettop(L) == 1 && lua_tointeger(L, 1) == 123);
        }
        assert(!runtime.visit(L, "{", 1, receive, 31));
        assert(runtime.visit(L, config, sizeof(config)-1, receive, 32));
        assert(luaL_dostring(L, "local a={}; parse(a); assert(a.account.nickname=='本机')") == 0);
        constexpr char panel[] = R"json({"config":{"settings":{"panelSwitch":true}}})json";
        assert(runtime.visit(L, panel, sizeof(panel)-1, receive, 33));
        assert(luaL_dostring(L, "parse({})") == 0);
        assert(lastGeneration == 33 && privateEvents == i);
        assert(runtime.visit(L, off, sizeof(off)-1, receive, 34));
        assert(luaL_dostring(L, "parse({})") == 0);
        assert(privateEvents == i);
        assert(events == i); // No duplicate installation or connection toasts.
        lua_close(L);
    }
    auto L = luaL_newstate();
    luaL_openlibs(L);
    lua_pushboolean(L, 1);
    assert(!runtime.visit(L, "{", 1, receive));
    assert(lua_gettop(L) == 1 && lua_toboolean(L, 1));
    assert(runtime.visit(L, "{", 1, receive)); // bad state remains inactive
    assert(runtime.visit(L, config, sizeof(config)-1, receive, 2));
    assert(lua_gettop(L) == 1 && lua_toboolean(L, 1));
    lua_close(L);
    dlclose(handle);
}
