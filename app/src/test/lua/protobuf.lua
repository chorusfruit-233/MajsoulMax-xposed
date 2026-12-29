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
local received, choices, records, localFeed = {}, {}, {}, {}
local function emit(kind, data)
    if kind == 5 then localFeed[#localFeed+1] = json.decode(data) end
    if kind == 4 then assert(data == "已接入游戏数据", data) end
    if kind == 1 then received[#received+1] = json.decode(data) end
    if kind == 2 then choices[#choices+1] = json.decode(data) end
    if kind == 3 then records[#records+1] = data end
end
local tick = adapter(config, emit, json, M, appearance, events, dofile(dir .. "panel.lua"))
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

-- Each serialization must produce exactly one local update. Reading the
-- serialized request back should yield the original, unmodified choice.
local function choiceTest(name, setup, check)
    local before = #choices
    local request = roundtrip(name, setup)
    assert(#choices == before + 1, name .. " must save once")
    assert(check(choices[#choices], request), name .. " lost data")
end

local function empty() end
choiceTest("ReqChangeCharacterSkin", function(m)
    m.character_id, m.skin = 200001, 400101
end, function(s, m) return s.charSkin["200001"] == 400101 and m.skin == 400101 end)
choiceTest("ReqSetHiddenCharacter", function(m) m.chara_list:append(200001) end,
    function(s, m) return s.hiddenCharacters[1] == 200001 and m.chara_list[1] == 200001 end)
assert(roundtrip("ResSetHiddenCharacter", empty).hidden_characters[1] == 200001)
choiceTest("ReqUpdateCharacterSort", function(m)
    m.sort:append(200002)
    m.hidden_characters:append(200003)
end, function(s, m)
    return s.starCharacter[1] == 200002 and s.hiddenCharacters[1] == 200003 and m.sort[1] == 200002
end)
choiceTest("ReqUseTitle", function(m) m.title = config.catalog.title[1] end,
    function(s, m) return s.title == config.catalog.title[1] and m.title == s.title end)
choiceTest("ReqSetLoadingImage", function(m) m.images:append(config.catalog.loading_image[1]) end,
    function(s, m) return s.loadingBg[1] == config.catalog.loading_image[1] and m.images[1] == s.loadingBg[1] end)
choiceTest("ReqRandomCharacter", function(m)
    m.enabled = true
    local pair = m.pool:add()
    pair.character_id, pair.skin_id = 200002, 400201
end, function(s, m)
    return s.randomCharSwitch and s.randomCharPool[1][2] == 400201 and m.pool[1].skin_id == 400201
end)
assert(#choices == 9)

local pool = roundtrip("ResRandomCharacter", empty)
assert(pool.enabled and pool.pool[1].character_id == 200002 and pool.pool[1].skin_id == 400201)
assert(#roundtrip("ResTitleList", empty).title_list == #config.catalog.title)
local me = roundtrip("ResAccountInfo", function(m) m.account.account_id = 123 end).account
assert(me.nickname == "local" and me.title == config.catalog.title[1])
assert(me.loading_image[1] == config.catalog.loading_image[1])
local bag = roundtrip("ResBagInfo", function(m) m.bag.items:add().item_id = 1 end)
assert(#bag.bag.items >= #config.catalog.item)
local settings = roundtrip("ResServerSettings", function(m) m.settings.nickname_setting.enable = 1 end)
assert(settings.settings.nickname_setting.enable == 0)
local changed = roundtrip("ResCharacterInfo", empty)
assert(changed.character_sort[1] == 200002 and changed.hidden_characters[1] == 200003)

local function event(name, setup)
    local before = #received
    roundtrip(name, setup or empty)
    assert(#received == before + 1, "unexpected event count for " .. name)
    return received[before + 1]
end
assert(event("ResFriendList", function(m) m.friend_count = 3 end).friend_count == 3)
assert(event("ResGameRecordList", function(m) m.total_count = 8 end).total_count == 8)
assert(event("NotifyPlayerLoadGameReady", function(m) m.ready_id_list:append(123) end).ready_id_list[1] == 123)
for _, name in ipairs(config.config.settings.sendAction) do
    -- ActionLiqi is nested in the ActionChiPengGang fixture above.
    if name ~= "ActionLiqi" then
        local data = event(name)
        if name == "ActionNewRound" then assert(#data.md5 == 32) end
    end
end

-- Real typed fields, including a zero-valued dealer, concealed draws,
-- a player's legal operations, nested riichi and a reconnect batch.
roundtrip("ResAuthGame", function(m)
    for _, id in ipairs({900, 123, 222, 333}) do m.seat_list:append(id) end
end)
local function initial(m)
    for _, score in ipairs({20000,999,25000,35000}) do m.scores:append(score) end
    for _, t in ipairs({"1m","2m","3m","4p","5p","6p","6s","7s","8s","5z","5z","3m","4m"}) do
        m.tiles:append(t)
    end
    m.doras:append("4s")
    m.left_tile_count = 69
end
roundtrip("ActionNewRound", initial)
local start = localFeed[#localFeed]
assert(start.name=="start" and start.self==1 and start.dealer==0 and start.players==4 and #start.tiles==13)
assert(start.lowScore and not start.scores and not start.noRiichi)
assert(start.doras[1]=="4s" and not start.md5 and not start.account_id)
roundtrip("ActionDealTile", function(m) m.seat, m.tile=2, "7z" end)
assert(not localFeed[#localFeed].tile)
roundtrip("ActionDiscardTile", function(m)
    m.seat, m.tile, m.is_liqi = 0, "2m", true
    m.operation.seat = 1
    m.operation.operation_list:add().type = 9
    local chi = m.operation.operation_list:add()
    chi.type = 2
    chi.combination:append("3m|4m")
    chi.combination:append("unrelated")
end)
local discard = localFeed[#localFeed]
assert(discard.name=="discard" and discard.tile=="2m" and discard.self==1 and discard.ron and discard.riichi)
assert(#discard.calls==1 and discard.calls[1]=="3m|4m")
roundtrip("ActionDealTile", function(m)
    m.seat, m.tile, m.liqi.seat=1, "7z", 0
    m.operation.seat = 1
    m.operation.operation_list:add().type = 1
    local riichi = m.operation.operation_list:add()
    riichi.type = 7
    riichi.combination:append("7z")
    riichi.combination:append("0m")
end)
local draw = localFeed[#localFeed]
assert(draw.noRiichi==false and draw.riichiTiles[1]=="7z" and draw.riichiTiles[2]=="0m")
assert(localFeed[#localFeed].tile=="7z" and localFeed[#localFeed].reach==0)
roundtrip("ActionDealTile", function(m)
    m.seat, m.tile, m.operation.seat = 1, "8s", 1
    m.operation.operation_list:add().type = 1
end)
assert(localFeed[#localFeed].noRiichi and not localFeed[#localFeed].riichiTiles)
roundtrip("ResSyncGame", function(m)
    local a = m.game_restore.actions:add()
    a.name, a.data = "ActionNewRound", "opaque"
end)
assert(localFeed[#localFeed].name=="recovering")
roundtrip("ActionNewRound", initial)
assert(localFeed[#localFeed].name=="restore" and localFeed[#localFeed].actions[1].tiles[1]=="1m")
local previous = #localFeed
roundtrip("ResEnterGame", function(m)
    local s = m.game_restore.snapshot
    s.ju, s.index_player, s.left_tile_count, s.zhenting = 2, 0, 10, true
    for _, tile in ipairs({"1m","2m","3m","3m","4m","7m","6p","8p","5s","5s"}) do
        s.hands:append(tile)
    end
    s.doras:append("8p")
    for i=1,4 do
        local p = s.players:add()
        p.score, p.tilenum = 24300, 13
        p.qipais:append("1z")
        if i==2 then
            p.score, p.tilenum = 900, 10
            local pon = p.mings:add()
            pon.type = 1
            for _, from in ipairs({1,0,1}) do
                pon.tile:append("3s")
                pon.from:append(from)
            end
        elseif i==3 then
            p.liqiposition = 0
        end
    end
end)
local reenter = localFeed[#localFeed]
assert(#localFeed==previous+1 and reenter.name=="restore")
local s = reenter.snapshot
assert(s.self==1 and s.dealer==2 and s.left==10 and s.furiten and s.lowScore)
assert(#s.tiles==10 and s.doras[1]=="8p" and #s.table==4)
local pon = s.table[2].melds[1]
assert(pon.tiles[2]=="3s" and pon.froms[2]==0 and s.table[2].river[1]=="1z")
assert(s.table[3].riichi and not s.table[2].riichi and not json.encode(s):find("24300"))
roundtrip("ResSyncGame", function(m) m.step=120 end)
assert(#localFeed==previous+1)
roundtrip("ActionPrototype", function(m) m.step,m.name,m.data=121,"ActionDealTile","private" end)
roundtrip("ActionDealTile", function(m) m.seat,m.tile,m.left_tile_count=1,"7p",9 end)
local turn = localFeed[#localFeed]
assert(turn.name=="draw" and turn.step==121 and turn.left==9 and not turn.data)
-- A transient disconnect re-authenticates the same table, then the
-- client asks for actions from the first missing step.
roundtrip("ResAuthGame", function(m)
    for _,id in ipairs({900,123,222,333}) do m.seat_list:append(id) end
    m.is_game_start=true
end)
assert(localFeed[#localFeed].name=="recovering")
local request = roundtrip("ReqSyncGame", function(m)
    m.round_id, m.step="private-round",122
end)
assert(request.step==122 and request.round_id=="private-round")
roundtrip("ResSyncGame", function(m)
    m.step=123
    local item=m.game_restore.actions:add()
    item.name,item.data="ActionDiscardTile","opaque"
end)
roundtrip("ActionDiscardTile",function(m) m.seat,m.tile=1,"7m" end)
local delta=localFeed[#localFeed]
assert(delta.name=="restore" and delta.since==122 and delta.step==123 and delta.actions[1].step==122)
assert(not json.encode(delta):find("private") and not json.encode(delta):find("opaque"))
roundtrip("ResAuthGame", function(m)
    for _,id in ipairs({900,123,222}) do m.seat_list:append(id) end
end)
roundtrip("ActionDealTile", function(m)
    m.seat,m.tile,m.operation.seat=1,"4z",1
    m.operation.operation_list:add().type=11
end)
assert(localFeed[#localFeed].canNorth and localFeed[#localFeed].tile=="4z")
roundtrip("ActionBaBei",function(m) m.seat=1 end)
assert(localFeed[#localFeed].name=="north" and not localFeed[#localFeed].canNorth)
roundtrip("ActionDealTile",function(m)
    m.seat,m.tile,m.operation.seat=1,"4z",1
    m.operation.operation_list:add().type=10
end)
assert(not localFeed[#localFeed].canNorth)
-- The host may never materialize an EnterGame replay one action at a time.
-- Reproduce that case with real generated classes, followed by the opposite
-- case (a second parse of each action), then a second disconnect.
local here = #localFeed
local panelOnly = {config={settings={panelSwitch=true,neuralMode=true,modSwitch=false,helperSwitch=false}}}
tick(panelOnly)
local function authRequest()
    roundtrip("ReqAuthGame",function(m)
        m.game_uuid,m.account_id,m.token="test-private-table",123,"test-private-token"
    end)
end
authRequest()
roundtrip("ResAuthGame", function(m)
    for _,id in ipairs({900,123,222,333}) do m.seat_list:append(id) end
end)
local function packed(name, init)
    local obj = classes[".lq."..name]()
    init(obj)
    return obj:SerializeToString()
end
local function append(m, index, name, body)
    local a = m.game_restore.actions:add()
    a.name, a.data, a.step = ".lq."..name, body, index
end
local opening = packed("ActionNewRound",initial)
local firstDiscard = packed("ActionDiscardTile",function(m) m.seat,m.tile=0,"9p" end)
local firstDraw = packed("ActionDealTile",function(m)
    m.seat,m.tile,m.left_tile_count,m.operation.seat=1,"7z",68,1
    m.operation.operation_list:add().type=1
end)
local before = #localFeed
local response = roundtrip("ResEnterGame",function(m)
    m.step=4
    append(m,1,"ActionNewRound",opening)
    append(m,2,"ActionDiscardTile",firstDiscard)
    append(m,3,"ActionDealTile",firstDraw)
end)
assert(response.game_restore.actions[1].data==opening and #localFeed==before+1)
local full = localFeed[#localFeed]
assert(full.name=="restore" and #full.actions==3 and full.actions[1].self==1)
assert(full.actions[2].step==2 and full.actions[3].tile=="7z" and full.actions[3].noRiichi)
for _,a in ipairs(response.game_restore.actions) do classes[a.name]():ParseFromString(a.data) end
assert(#localFeed==before+1)
roundtrip("ActionDiscardTile",function(m) m.seat,m.tile,m.moqie=1,"7z",true end)
authRequest()
roundtrip("ResAuthGame",function() end)
assert(localFeed[#localFeed].name=="recovering")
roundtrip("ReqSyncGame",function(m) m.round_id,m.step="test-private-round",5 end)
roundtrip("ResSyncGame",function(m)
    m.step=7
    append(m,5,"ActionDealTile",packed("ActionDealTile",function(d)
        d.seat,d.left_tile_count,d.tile=2,67,"private"
    end))
    append(m,6,"ActionDiscardTile",packed("ActionDiscardTile",function(d) d.seat,d.tile=2,"1z" end))
end)
local tail = localFeed[#localFeed]
assert(tail.name=="restore" and #tail.actions==2 and not tail.actions[1].tile)
authRequest()
roundtrip("ResAuthGame",function() end)
roundtrip("ReqSyncGame",function(m) m.step=7 end)
roundtrip("ResSyncGame",function(m) m.step=7 end)
assert(localFeed[#localFeed].name=="resume")
roundtrip("ActionPrototype",function(m) m.name,m.step="ActionDealTile",7 end)
roundtrip("ActionDealTile",function(m) m.seat,m.left_tile_count=3,66 end)
roundtrip("ActionDiscardTile",function(m) m.seat,m.tile=3,"2z" end)
roundtrip("ActionDealTile",function(m) m.seat,m.left_tile_count=0,65 end)
roundtrip("ActionDiscardTile",function(m) m.seat,m.tile=0,"3z" end)
roundtrip("ActionPrototype",function(m) m.name,m.step="ActionDealTile",11 end)
roundtrip("ActionDealTile",function(m) m.seat,m.left_tile_count,m.tile=1,64,"6z" end)
local trace = {}
for i=here+1,#localFeed do trace[#trace+1] = localFeed[i] end
local encoded = json.encode(trace)
assert(not encoded:find("private") and not encoded:find("account") and not encoded:find("token"))
local output = assert(io.open("panel-reentry.json","w"))
output:write(encoded)
output:close()

-- The same typed classes must pick up new settings, including when other
-- features are disabled. Check for duplicate delivery after repeated edits.
local priorHTTP, priorPanel, priorChoices = #received, #localFeed, #choices
tick({config={settings={modSwitch=false, panelSwitch=false, helperSwitch=false}}})
local unchanged = roundtrip("ResAccountInfo", function(m) samplePlayer(m.account) end)
assert(unchanged.account.nickname == "before")
roundtrip("ActionNewRound", initial)
roundtrip("ReqUseCommonView", function(m) m.index = 1 end)
assert(#localFeed == priorPanel and #received == priorHTTP and #choices == priorChoices)
for i=1,4 do
    local nextConfig = read("config.json")
    nextConfig.config.profile.nickname = "live"..i
    tick(nextConfig)
    local fresh = roundtrip("ResAccountInfo", function(m) samplePlayer(m.account) end)
    assert(fresh.account.nickname == "live"..i)
    roundtrip("ActionNewRound", initial)
    roundtrip("ReqUseCommonView", function(m) m.index = 1 end)
    assert(#localFeed == priorPanel+i and localFeed[#localFeed].self == 1)
    assert(#received == priorHTTP+i and #choices == priorChoices+i)
end
local types = 0
for _ in pairs(classes) do types = types + 1 end
print("ToLua protobuf-lua integration OK", types, "types", #c.characters, "characters", #c.skins, "skins",
      #choices, "choices", #received, "helper events", #records, "replay")
