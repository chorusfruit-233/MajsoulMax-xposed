-- Invoked by tools/check_tolua.py inside its disposable ToLua build.
local dir = arg[1] .. "/"
local json = dofile(dir .. "vendor/json.lua")
local M = dofile(dir .. "model.lua")
local appearance = dofile(dir .. "appearance.lua")
local events = dofile(dir .. "events.lua")
local adapter = dofile(dir .. "adapter.lua")
local function read(path)
    local f = assert(io.open(path))
    local obj = json.decode(f:read("*a"))
    f:close()
    return obj
end

local config = read("config.json")
local pb = require("protobuf.protobuf")
local descriptors = read("desc.json")
local received, choices, records = {}, {}, {}
local function emit(kind, data)
    if kind == 4 then assert(data == "已接入游戏数据", data) end
    if kind == 1 then received[#received+1] = json.decode(data) end
    if kind == 2 then choices[#choices+1] = json.decode(data) end
    if kind == 3 then records[#records+1] = data end
end
local tick = adapter(config, emit, json, M, appearance, events)
tick()
local classes = {}
for _, d in pairs(descriptors) do
    for _, field in ipairs(d.fields) do
        if field.message_type then field.message_type = assert(descriptors[field.message_type]) end
    end
end
for k, d in pairs(descriptors) do classes[k] = pb.Message(d) end
local function roundtrip(name, setup)
    local new = classes[".lq." .. name]
    local original, result = new(), new()
    setup(original)
    result:ParseFromString(original:SerializeToString())
    return result
end

local login = roundtrip("ResLogin", function(m)
    m.account_id, m.account.nickname, m.account.gold, m.access_token = 123, "orig", 500, "do-not-forward"
end)
assert(login.account.nickname == "local" and login.account.gold == 500 and login.access_token == "do-not-forward")
assert(received[1].account_id == 123 and not received[1].access_token and not received[1].account)
local c = roundtrip("ResCharacterInfo", function(m) m.characters:add().charid = 5 end)
assert(#c.characters == #config.catalog.character and c.characters[1].skin == 400101 and c.characters[1].level == 5)
local info = roundtrip("ResFetchInfo", function(m)
    m.character_info.main_character_id = 1
    m.bag_info.bag.items:add().item_id = 305001
end)
assert(#info.character_info.characters == #config.catalog.character and #info.bag_info.bag.items >= #config.catalog.item)
assert(#info.all_common_views.views == 10 and #info.title_list.title_list > 0)
local auth = roundtrip("ResAuthGame", function(m)
    local player = m.players:add()
    player.account_id, player.character.level, player.nickname = 123, 1, "before"
    m.game_config.mode.detail_rule.bianjietishi = false
    m.game_config.mode.detail_rule.guyi_mode = 1
    m.seat_list:append(123)
    m.ready_id_list:append(123)
    m.game_config.meta.mode_id = 15
end)
assert(auth.players[1].nickname == "[CN]local" and auth.players[1].character.level == 5)
assert(auth.game_config.mode.detail_rule.bianjietishi and auth.game_config.meta.mode_id == 11)
assert(received[2].game_config.meta.mode_id == 15 and received[2].game_config.mode.detail_rule.guyi_mode == 1)
assert(received[2].seat_list[1] == 123 and received[2].ready_id_list[1] == 123)
local req = roundtrip("ReqUseCommonView", function(m) m.index = 2 end)
assert(req.index == 2 and config.config.profile.presetIndex == 2)
local action = roundtrip("ActionDealTile", function(m) m.tile = "3p" end)
assert(action.tile == "3p" and received[3].tile == "3p")
local function samplePlayer(p)
    p.account_id, p.nickname = 123, "before"
end
for _, name in ipairs({"ResCreateRoom", "ResSelfRoom"}) do
    local room = roundtrip(name, function(m) samplePlayer(m.room.persons:add()) end).room
    assert(room.persons[1].nickname == "[CN]local" and room.persons[1].avatar_id == login.account.avatar_id)
end
local change = roundtrip("NotifyRoomPlayerUpdate", function(m) samplePlayer(m.player_list:add()) end)
assert(change.player_list[1].nickname == "[CN]local")
local contest = roundtrip("NotifyCustomContestSystemMsg", function(m) samplePlayer(m.game_start.players:add()) end)
assert(contest.game_start.players[1].nickname == "[CN]local")
local reward = roundtrip("NotifyGameFinishRewardV2", function(m) m.main_character.add = 6 end)
assert(reward.main_character.level == 5 and reward.main_character.add == 0)
local delta = roundtrip("NotifyAccountUpdate", function(m)
    m.update.character.characters:add().charid = 200001
    m.update.main_character.character_id = 0
end)
assert(delta.update.character.characters[1].level == 5)
assert(delta.update.main_character.character_id == config.config.profile.mainChar)
local record = roundtrip("ResGameRecord", function(m)
    m.head.uuid = "0abc-9"
    samplePlayer(m.head.accounts:add())
end)
assert(record.head.accounts[1].nickname == "before" and #records == 1 and records[1]:find("0abc-9_a", 1, true))

local old = #received
local failed = roundtrip("ResLogin", function(m)
    m.error.code, m.account_id, m.account.nickname = 1, 777, "no changes"
end)
assert(#received == old and failed.account.nickname == "no changes")
local outsider = roundtrip("ResAccountInfo", function(m)
    m.account.account_id, m.account.nickname = 321, "other"
end)
assert(outsider.account.nickname == "other")

-- Observe appearance selections only after serializing the original bytes.
local choice = roundtrip("ReqChangeMainCharacter", function(m) m.character_id = 200001 end)
assert(choice.character_id == 200001 and choices[#choices].mainChar == 200001)
roundtrip("ReqSaveCommonViews", function(m)
    m.save_index, m.is_use = 9, 1
    local view = m.views:add()
    view.slot, view.type = 5, 1
    view.item_id_list:append(305001)
end)
local stored = choices[#choices]
assert(stored.presetIndex == 9 and stored.viewsPresets[10][1].item_id_list[1] == 305001)
local views = roundtrip("ResAllcommonViews", function() end)
assert(views.use == 9 and views.views[10].values[1].item_id_list[1] == 305001)
local sync = roundtrip("ResSyncGame", function(m)
    local a = m.game_restore.actions:add()
    a.name, a.data = "ActionDealTile", "opaque"
end)
assert(sync.game_restore.actions[1].data == "opaque" and #received == old)
roundtrip("ActionDealTile", function(m) m.tile = "1s" end)
assert(received[old+1].sync_game_actions[1].data.tile == "1s")
roundtrip("ActionChiPengGang", function(m) m.liqi.seat = 2 end)
assert(received[old+2].liqi.seat == 2 and received[old+3].seat == 2)
local types = 0
for _ in pairs(classes) do types = types + 1 end
print("ToLua protobuf-lua integration OK", types, "types", #c.characters, "characters", #c.skins, "skins")
