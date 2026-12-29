-- Run from the repository root with Lua 5.1.
local dir = "app/src/main/lua/"
local json = dofile(dir.."vendor/json.lua")
local M = dofile(dir.."model.lua")
local appearance = dofile(dir.."appearance.lua")
local events = dofile(dir.."events.lua")
local adapter = dofile(dir.."adapter.lua")
local panel = dofile(dir.."panel.lua")
local n = 0
local function test(name, fn)
    fn()
    n = n + 1
    print("ok "..n.." - "..name)
end

local function fixture()
    local function read(file)
        local f = assert(io.open("app/src/main/assets/"..file))
        local value = json.decode(f:read("*a"))
        f:close()
        return value
    end
    local p, s = read("settings.mod.json"), read("settings.json")
    p.mainChar, p.charSkin, p.nickname = 200001, {}, "风"
    p.title, p.loadingBg, p.emojiSwitch = 600001, {260101}, true
    p.viewsPresets[1] = {{slot=5, type=1, item_id=0, item_id_list={305001,305002}}}
    s.showRecords, s.rememberChoices = true, true
    return {config={settings=s, profile=p}, catalog={
        character={200001,20000125}, skin={400101,400102,40012501,40012502},
        title={600001}, item={305001,305002}, loading_image={260101,305002},
        emoji={["200001"]={10,11}}, endings={300001}}}
end

local function sink()
    local data = {{},{},{},{},{}}
    return data, function(kind, text)
        data[kind][#data[kind]+1] = text
    end
end

local function draw(s, emit)
    return appearance(s, M, emit, json, function(size) return size end)
end

test("login is a local projection and does not change another player", function()
    local s = fixture()
    local routes = draw(s)
    local msg = {account_id=4711, account={nickname="orig", gold=99}, access_token="opaque"}
    routes.ResLogin(msg)
    assert(msg.account.nickname=="风" and msg.account.avatar_id==400101 and msg.account.gold==99)
    assert(msg.access_token=="opaque" and msg.account.loading_image[1]==260101)
    local other = {account={account_id=4712,nickname="untouched"}}
    routes.ResAccountInfo(other)
    assert(other.account.nickname=="untouched" and not other.account.avatar_id)
end)

test("combined login restores wardrobe, voices, endings, bag and presets", function()
    local s = fixture()
    local routes = draw(s)
    local info = {character_info={}, bag_info={bag={items={{item_id=305001,stack=4}}}},
        server_setting={settings={nickname_setting={enable=1,nicknames={"sample"}}}}}
    routes.ResFetchInfo(info)
    routes.ResFetchInfo(info)
    local c = info.character_info
    assert(#c.characters==2 and c.characters[1].extra_emoji[2]==11 and c.characters[2].skin==40012501)
    assert(#c.skins==4 and c.characters[2].level==5 and c.characters[1].is_upgraded)
    assert(c.finished_endings[1]==300001 and c.rewarded_endings[1]==300001)
    assert(#info.all_common_views.views==10 and info.title_list.title_list[1]==600001)
    assert(info.server_setting.settings.nickname_setting.enable==0 and #info.server_setting.settings.nickname_setting.nicknames==0)
    assert(#info.bag_info.bag.items==3 and info.bag_info.bag.items[1].stack==4)
end)

test("game rolls keep avatar, character and frame consistent", function()
    local s = fixture()
    local p = s.config.profile
    p.randomCharSwitch, p.randomCharPool = true, {{20000125,40012502}}
    local routes = draw(s)
    routes.ResLogin({account_id=1})
    local me, other = {account_id=1,character={}}, {account_id=58720256, nickname="a",character={level=2}}
    local game = {players={me,other}, game_config={mode={detail_rule={}},meta={mode_id=15}}}
    routes.ResAuthGame(game)
    assert(me.avatar_id==40012502 and me.character.skin==me.avatar_id and me.character.charid==20000125)
    assert(me.avatar_frame==305002 and me.views[1].item_id==me.avatar_frame)
    assert(p.viewsPresets[1][1].item_id==0 and me.nickname=="[CN]风")
    assert(other.nickname=="[JP]a" and other.character.level==2)
    assert(game.game_config.mode.detail_rule.bianjietishi and game.game_config.meta.mode_id==11)
    routes.NotifyRoomPlayerUpdate({player_list={me,other},robots={{account_id=0,nickname="robot"}}})
    assert(other.nickname=="[JP]a")
    assert(M.zone(13*8388608,"a")=="[EN]a" and M.zone(16*8388608,"a")=="[??]a")
end)

test("merge account deltas without dropping unrelated updates", function()
    local routes = draw(fixture())
    local update = {character={characters={{charid=200001,level=1}}},main_character={}, numerical={gold=55}}
    routes.NotifyAccountUpdate({update=update})
    assert(update.character.characters[1].level==5 and update.numerical.gold==55)
    assert(update.main_character.skin_id==400101)
    local result = {main_character={add=5,level=3}}
    routes.NotifyGameFinishRewardV2(result)
    assert(result.main_character.level==5 and result.main_character.add==0)
end)

test("appearance selection validates pairs and preset bounds", function()
    local s = fixture()
    local p, data, emit = s.config.profile, sink()
    local _, choices, observe = draw(s, emit)
    observe("ReqChangeCharacterSkin",{character_id=200001,skin=40012501})
    observe("ReqSaveCommonViews",{save_index=10,views={}})
    observe("ReqUseCommonView",{index=-1})
    assert(#data[2]==0 and p.presetIndex==0 and choices.ReqLogin==nil)
    observe("ReqChangeCharacterSkin",{character_id=200001,skin=400102})
    observe("ReqChangeMainCharacter",{character_id=20000125})
    observe("ReqSetHiddenCharacter",{chara_list={200001}})
    observe("ReqUpdateCharacterSort",{sort={20000125},hidden_characters={200001}})
    observe("ReqUseTitle",{title=0})
    observe("ReqSetLoadingImage",{images={}})
    observe("ReqRandomCharacter",{enabled=true,pool={{character_id=200001,skin_id=400102}}})
    observe("ReqSaveCommonViews",{save_index=9,is_use=1,views={
        {slot=5,type=1,item_id=100,item_id_list={4,5}}, {slot=2,type=0,item_id=6,item_id_list={7}}}})
    local saved = json.decode(data[2][8])
    assert(saved.charSkin["200001"]==400102 and saved.starCharacter[1]==20000125 and saved.mainChar==20000125)
    assert(saved.hiddenCharacters[1]==200001 and saved.randomCharPool[1][2]==400102)
    assert(saved.presetIndex==9 and saved.viewsPresets[10][1].item_id==0 and #saved.viewsPresets[10][2].item_id_list==0)
end)

test("record links are user-visible local output only", function()
    local data, emit = sink()
    local routes = draw(fixture(), emit)
    routes.ResLogin({account_id=1})
    routes.ResGameRecord({head={uuid="0abc-9",accounts={{seat=0,nickname="a",account_id=1}}}})
    assert(#data[1]==0 and #data[3]==1 and data[3][1]:find("（自己）",1,true))
    assert(data[3][1]:find("0abc-9_a",1,true) and data[3][1]:find("_2",1,true))
end)

test("disabled helper emits nothing and active filters discard sensitive fields", function()
    local s, data, emit = fixture(), sink()
    local opts = s.config.settings
    assert(next(events(opts,M,emit,json))==nil)
    opts.helperSwitch = true
    opts.sendAction = {"ActionNewRound","ActionDealTile","ActionLiqi"}
    local handlers = events(opts,M,emit,json)
    handlers.ResLogin({account_id=13,account={email="private"},access_token="secret"})
    assert(data[1][1]=='{"account_id":13}')
    assert(not handlers.ActionDiscardTile and not handlers.ReqLogin)
    local round = {md5="original", token="secret", scores={123}, liqi={seat=1}}
    handlers.ActionNewRound(round)
    assert(round.md5=="original" and not data[1][2]:find("secret") and #json.decode(data[1][2]).md5==32)
    assert(json.decode(data[1][3]).seat==1)
end)

test("sync events stay in order and opaque actions wait for typed callbacks", function()
    local s, data, emit = fixture(), sink()
    s.config.settings.helperSwitch = true
    local handlers = events(s.config.settings,M,emit,json)
    handlers.ResSyncGame({game_restore={actions={
        {name="ActionNewRound",data={scores={25000}}},{name="ActionDealTile",data="opaque"},
        {name="ActionLiqi",data=""},{name="Unrelated",data="ignored"}}}})
    assert(#data[1]==0)
    handlers.ActionDealTile({tile="1p"})
    local a = json.decode(data[1][1]).sync_game_actions
    assert(#a==3 and a[2].data.tile=="1p" and a[3].name=="ActionLiqi")
    assert(data[1][1]:find('"data":{}',1,true))
    handlers.ActionDealTile({tile="2m"})
    assert(json.decode(data[1][2]).tile=="2m")
end)

test("nested riichi is independently selectable in live and restored actions", function()
    local s, data, emit = fixture(), sink()
    local opts = s.config.settings
    opts.helperSwitch, opts.sendAction = true, {"ActionLiqi"}
    local handlers = events(opts,M,emit,json)
    local deal = {tile="9s",liqi={seat=1}}
    handlers.ActionDealTile(deal)
    handlers.ActionDealTile({tile="2m"})
    assert(#data[1]==1 and data[1][1]=='{"seat":1}')
    handlers.ResSyncGame({game_restore={actions={{name="ActionDealTile",data="opaque"}}}})
    handlers.ActionDealTile(deal)
    local batch = json.decode(data[1][2]).sync_game_actions
    assert(#batch==1 and batch[1].name=="ActionLiqi" and batch[1].data.seat==1)
    opts.sendAction = {"ActionDealTile"}
    handlers = events(opts,M,emit,json)
    handlers.ActionDealTile(deal)
    assert(#data[1]==3 and data[1][3]=='{"tile":"9s"}' and deal.liqi.seat==1)
    opts.sendMethod = {".lq.FastTest.authGame"}
    handlers = events(opts,M,emit,json)
    assert(not handlers.ActionDealTile and handlers.ResAuthGame)
    handlers.ResAuthGame({seat_list={1,2,3},ready_id_list={2},game_config={
        category=2, mode={mode=1,detail_rule={guyi_mode=1}},meta={mode_id=16}}})
    local auth = json.decode(data[1][4])
    assert(auth.game_config.mode.detail_rule.guyi_mode==1 and auth.ready_id_list[1]==2)
end)

test("classes loaded after initialization, host exceptions and disabled changes", function()
    local s, data, emit = fixture(), sink()
    s.config.settings.modSwitch=false
    s.config.settings.helperSwitch=true
    local factory = { Message=function()
        local class = {}
        local member = {type=class,__call=function() end,ParseFromString=function(obj, value)
            if value=="error" then error("host") end
            obj.account_id, obj.account = 9,{nickname="original"}
            return true,nil,7
        end}
        return setmetatable(class,member)
    end}
    package.loaded["protobuf.protobuf"]=factory
    local tick = adapter(s, emit, json, M, appearance, events)
    tick()
    local cls = factory.Message({name="ResLogin",full_name="lq.ResLogin"})
    local parse = getmetatable(cls).ParseFromString
    local msg = {}
    local a,b,c = parse(msg,"ok")
    assert(a and b==nil and c==7 and msg.account.nickname=="original" and #data[1]==1)
    assert(not pcall(parse,msg,"error") and #data[1]==1)
    local bad = factory.Message({name="ResLogin",full_name="other.ResLogin"})
    local unrelated = getmetatable(bad).ParseFromString
    unrelated({}, "ok")
    assert(#data[1]==1)
    local info = factory.Message({name="ResAccountInfo",full_name="lq.ResAccountInfo"})
    local old = getmetatable(info).ParseFromString
    tick(fixture())
    assert(getmetatable(info).ParseFromString ~= old)
    assert(getmetatable(bad).ParseFromString == unrelated)
    package.loaded["protobuf.protobuf"]=nil
end)

test("protobuf repeated fields keep typed containers", function()
    local function repeated(add)
        local methods = {remove=function(self,i) table.remove(self,i) end}
        if add then methods.add=function(self) local item={} rawset(self,#self+1,item) return item end
        else methods.append=function(self,n) rawset(self,#self+1,n) end end
        return setmetatable({}, {__index=methods, __newindex=function() error("typed list") end})
    end
    local c = {characters=repeated(true),skins=repeated(false),ClearField=function() error("singular only") end}
    setmetatable(c,{_getter={characters=true,skins=true}})
    local routes = draw(fixture())
    routes.ResCharacterInfo(c)
    routes.ResCharacterInfo(c)
    assert(#c.characters==2 and #c.skins==4 and c.characters[1].skin==400101)
end)

test("private overlay does not enable forwarding or retain identity data", function()
    local s, data, emit = fixture(), sink()
    local settings = s.config.settings
    settings.panelSwitch, settings.modSwitch, settings.helperSwitch = true, false, false
    settings.sendAction, settings.sendMethod = {}, {}
    local msg = {}
    for _,name in ipairs({"ResLogin","ResAuthGame","ActionNewRound","ActionDealTile","ActionDiscardTile"}) do
        local cls = {}
        msg[name] = setmetatable(cls,{type=cls,__call=function() end, ParseFromString=function() return true end})
    end
    package.loaded.lq_private_pb = msg
    local tick = adapter(s, emit, json, M, appearance, events, panel)
    tick()
    local function parse(name, obj)
        assert(getmetatable(msg[name]).ParseFromString(obj))
        return json.decode(data[5][#data[5]])
    end
    parse("ResLogin",{account_id=71234567,access_token="private"})
    parse("ResAuthGame",{seat_list={41234567,71234567,31234567},players={{nickname="private"}}})
    local a = parse("ActionNewRound",{tiles={"3m"},dora="5p",tiles1={"private"},md5="private",ju=1})
    assert(a.name=="start" and a.players==3 and a.self==1 and a.doras[1]=="5p" and not a.tiles1)
    local b = parse("ActionDealTile",{seat=2,tile="private"})
    assert(not b.tile)
    local c = parse("ActionDiscardTile",{seat=0,tile="6s",is_liqi=true,operation={seat=1,
        operation_list={{type=9}}}})
    assert(c.ron and c.riichi and c.tile=="6s")
    local text = table.concat(data[5])
    assert(not text:find("1234567") and not text:find("private") and #data[1]==0 and #data[2]==0)
    package.loaded.lq_private_pb = nil
end)

test("local riichi eligibility excludes balances and respects turn offers", function()
    local data, emit = sink()
    local routes = panel(M, emit, json)
    local tiles = {}
    for i=1,14 do tiles[i] = "1m" end
    routes.ActionNewRound({tiles=tiles,ju=1,scores={900,1000,30000,40000},
        operation={seat=1,operation_list={{type=7,combination={"0m","4z"}},{type=1}}}})
    local a = json.decode(data[5][1])
    assert(a.lowScore==false and not a.scores and a.noRiichi==false and a.riichiTiles[1]=="0m")
    routes.ActionNewRound({tiles=tiles,ju=0,scores={999,20000,30000,40000}})
    local b = json.decode(data[5][2])
    assert(b.lowScore and not b.scores and b.noRiichi==nil)
    routes.ActionDealTile({seat=0,tile="7z",operation={seat=0,operation_list={{type=1}}}})
    assert(json.decode(data[5][3]).noRiichi)
end)

test("Mortal only receives public scores during neural mode", function()
    local data, emit = sink()
    local enabled = true
    local routes = panel(M, emit, json, function() return enabled end)
    local start = {scores={22000,27000,25000,24000}, ben=2, liqibang=2, tiles={}, tiles1={"private"}}
    routes.ActionNewRound(start)
    local a = json.decode(data[5][1])
    assert(a.scores[2]==27000 and a.honba==2 and a.kyotaku==2 and not a.tiles1)
    routes.ActionDiscardTile({seat=2,tile="7s",moqie=true})
    assert(json.decode(data[5][2]).tsumogiri)
    enabled = false
    routes.ActionNewRound(start)
    assert(not json.decode(data[5][3]).scores)
    start.scores = {35000,34000,36000}
    routes.ActionNewRound(start)
    assert(not json.decode(data[5][4]).scores)
    enabled = true
    start.operation = {seat=0,operation_list={{type=11}}}
    routes.ActionNewRound(start)
    local sanma = json.decode(data[5][5])
    assert(sanma.players == 3 and #sanma.scores == 3 and sanma.canNorth and not sanma.tiles1)
end)

test("live settings reuse wrappers, preserve seat and switch off stale routes", function()
    local s, data, emit = fixture(), sink()
    local function class()
        local cls = {}
        local function original() return "ok",nil,10 end
        return setmetatable(cls, {type=cls,__call=function() end,
            ParseFromString=original,SerializeToString=original})
    end
    local pb = {}
    for _, name in ipairs({"ResLogin","ResAuthGame","ResAccountInfo","ReqUseTitle",
            "ActionDealTile","ActionNewRound","ResFetchInfo","ResSyncGame"}) do pb[name] = class() end
    package.loaded.lq_live_pb = pb
    s.config.settings = {modSwitch=false,panelSwitch=false,helperSwitch=false}
    local tick = adapter(s, emit, json, M, appearance, events, panel)
    tick()
    local login = getmetatable(pb.ResLogin).ParseFromString
    local before = {account_id=7001, account={nickname="original"}}
    login(before)
    getmetatable(pb.ResAuthGame).ParseFromString({seat_list={2,7001,4,9}})
    assert(before.account.nickname=="original" and #data[1]==0 and #data[4]==0 and #data[5]==0)
    local function enable(nick)
        local next = fixture()
        next.config.profile.nickname=nick
        local options = next.config.settings
        options.helperSwitch, options.panelSwitch = true, true
        options.sendMethod={".lq.Lobby.login"}
        tick(next)
    end
    enable("new")
    local account = getmetatable(pb.ResAccountInfo).ParseFromString
    local select = getmetatable(pb.ReqUseTitle).SerializeToString
    local draw = getmetatable(pb.ActionDealTile).ParseFromString
    local function profile(expected)
        local a = {account={account_id=7001,nickname="original"}}
        local x,y,z = account(a)
        assert(x=="ok" and not y and z==10 and a.account.nickname==expected)
    end
    profile("new")
    select({title=600001})
    assert(#data[2]==1 and json.decode(data[2][1]).nickname=="new")
    getmetatable(pb.ResSyncGame).ParseFromString({game_restore={actions={{name="ActionNewRound",data="pending"}}}})
    enable("changed")
    getmetatable(pb.ActionNewRound).ParseFromString({tiles={"1m"}})
    local restore = json.decode(data[5][#data[5]])
    assert(restore.name=="restore" and restore.actions[1].self==1)
    for i=1,12 do
        enable("name"..i)
        profile("name"..i)
        draw({seat=1,tile="7z"})
        assert(json.decode(data[5][#data[5]]).tile=="7z")
        select({title=600001})
        assert(json.decode(data[2][#data[2]]).nickname=="name"..i)
    end
    assert(#data[2]==13 and #data[5]==14 and #data[4]==1)
    login(before)
    assert(#data[1]==1 and before.account.nickname=="name12")
    tick(s)
    profile("original")
    select({title=123})
    draw({seat=1,tile="7z"})
    login(before)
    -- A refresh of the same login leaves the in-progress hand alone.
    assert(#data[1]==1 and #data[2]==13 and #data[5]==14)
    assert(getmetatable(pb.ResLogin).ParseFromString==login and getmetatable(pb.ReqUseTitle).SerializeToString==select)
    enable("back")
    profile("back")
    login(before)
    assert(#data[1]==2 and #data[5]==14 and #data[4]==1)
    package.loaded.lq_live_pb=nil
end)

test("private panel distinguishes omitted wall counts from the last draw", function()
    local data, emit = sink()
    local routes = panel(M, emit, json)
    routes.ActionNewRound({left_tile_count=69})
    routes.ActionDealTile({seat=1})
    routes.ActionDealTile({seat=2,left_tile_count=0})
    assert(json.decode(data[5][1]).left==69)
    assert(json.decode(data[5][2]).left==nil)
    assert(json.decode(data[5][3]).left==0)
end)

test("panel restore waits for typed callbacks and supersedes incomplete batches", function()
    local data, emit = sink()
    local routes = panel(M,emit,json)
    routes.ResSyncGame({game_restore={actions={
        {name="ActionNewRound",data={tiles={"2m"}}},
        {name="ActionDiscardTile",data="opaque"},
        {name="ActionDealTile",data={seat=2,tile="5p"}}}}})
    assert(#data[5]==1 and json.decode(data[5][1]).name=="sync")
    routes.ActionDiscardTile({seat=0,tile="5s"})
    local a = json.decode(data[5][2])
    assert(a.name=="restore" and #a.actions==3 and a.actions[2].tile=="5s")
    routes.ResSyncGame({game_restore={actions={{name="ActionDealTile",data="opaque"}}}})
    routes.ActionNewRound({tiles={"3m"}})
    assert(json.decode(data[5][4]).name=="start")
    routes.ResSyncGame({is_end=true})
    assert(json.decode(data[5][5]).name=="end")
end)

test("snapshot survives opaque reconnect and superseded batches", function()
    local data,emit = sink()
    local routes = panel(M,emit,json)
    routes.ResLogin({account_id=1234})
    routes.ResAuthGame({seat_list={1234,2,3,4}})
    routes.ResLogin({account_id=1234})
    routes.ResSyncGame({})
    routes.ResSyncGame({game_restore={actions={}}})
    assert(#data[5]==2)
    local s = {players={{score=5500},{},{},{}},hands={"1s"},left_tile_count=10}
    routes.ResEnterGame({game_restore={snapshot=s,actions={
        {name=".lq.ActionDealTile",step=88,data="do-not-forward"}}}})
    local now = json.decode(data[5][3])
    assert(now.name=="restore" and now.snapshot.tiles[1]=="1s" and now.snapshot.self==0)
    routes.ActionDealTile({seat=0,tile="5m",left_tile_count=9})
    local batch = json.decode(data[5][4])
    assert(batch.name=="restore" and batch.actions[1].step==88 and batch.snapshot.left==10)
    routes.ResSyncGame({game_restore={actions={{name="ActionDealTile",step=88,data="late"}}}})
    routes.ActionPrototype({name="ActionDealTile",step=90})
    routes.ActionDealTile({seat=1,tile="secret"})
    local next = json.decode(data[5][6])
    assert(next.name=="draw" and next.step==90 and not next.tile)
    routes.ResLogin({account_id=2})
    assert(json.decode(data[5][7]).name=="reset")
    local str = table.concat(data[5])
    assert(not str:find("1234") and not str:find("do%-not") and not str:find("5500"))
end)

test("a parse using merge emits one action and keeps host returns and errors", function()
    local s, data, emit = fixture(), sink()
    s.config.settings={panelSwitch=true}
    local cls = {}
    local member = {type=cls,__call=function() end}
    member.MergeFromString = function(obj,value)
        if value=="bad" then error("host") end
        obj.tile=value
        return 7,nil,9
    end
    member.ParseFromString = function(obj,value) return member.MergeFromString(obj,value) end
    package.loaded.test_panel_pb={ActionDealTile=setmetatable(cls,member)}
    local tick = adapter(s,emit,json,M,appearance,events,panel)
    tick()
    local obj={seat=0}
    local a,b,c=member.ParseFromString(obj,"3p")
    assert(a==7 and b==nil and c==9 and #data[5]==1)
    assert(not pcall(member.ParseFromString,obj,"bad"))
    member.MergeFromString(obj,"5p")
    assert(#data[5]==2 and json.decode(data[5][2]).tile=="5p")
    package.loaded.test_panel_pb=nil
end)

test("re-auth keeps only the same seat and buffers a live action ahead of its replay", function()
    local data,emit = sink()
    local routes = panel(M,emit,json)
    local function latest() return json.decode(data[5][#data[5]]) end
    routes.ResLogin({account_id=12345})
    routes.ResAuthGame({seat_list={12345,2,3}})
    routes.ActionNewRound({ju=0,tiles={"4z"},operation={seat=0,operation_list={{type=11}}}})
    assert(latest().canNorth and latest().players==3)
    routes.ResAuthGame({seat_list={12345,2,3},is_game_start=true})
    assert(latest().name=="recovering")
    routes.ReqSyncGame({step=12,round_id="private-round"})
    routes.ResSyncGame({step=12})
    assert(latest().name=="resume" and latest().since==12)
    routes.ResAuthGame({seat_list={12345,2,3},is_game_start=true})
    routes.ReqSyncGame({step=12})
    routes.ResSyncGame({step=14,game_restore={actions={
        {name="ActionBaBei",step=12,data="opaque"},{name="ActionDealTile",step=13,data="opaque"}}}})
    assert(latest().name=="recovering" and latest().step==14)
    routes.ActionPrototype({name="ActionDiscardTile",step=14})
    routes.ActionDiscardTile({seat=0,tile="1m"})
    assert(latest().name=="discard" and latest().step==14)
    routes.ActionPrototype({name="ActionDealTile",step=13})
    routes.ActionDealTile({seat=0,tile="4z",operation={seat=0,operation_list={{type=11}}}})
    routes.ActionPrototype({name="ActionBaBei",step=12})
    routes.ActionBaBei({seat=0})
    local delta=latest()
    assert(delta.name=="restore" and delta.actions[1].name=="north" and delta.actions[2].canNorth)
    routes.ResAuthGame({seat_list={2,12345,3},is_game_start=true})
    assert(latest().name=="sync")
    routes.ActionNewRound({ju=1,tiles={"4z"}})
    routes.NotifyMatchGameStart({game_uuid="private-id"})
    assert(latest().name=="reset")
    assert(not table.concat(data[5]):find("private") and not table.concat(data[5]):find("12345"))
end)

test("a full replay preserves numbered callbacks that raced ahead", function()
    local data,emit=sink()
    local routes=panel(M,emit,json)
    routes.ResEnterGame({step=22,game_restore={actions={
        {name="ActionNewRound",step=20,data="opaque"},
        {name="ActionDiscardTile",step=21,data="opaque"}}}})
    routes.ActionPrototype({name="ActionDealTile",step=22})
    routes.ActionDealTile({seat=1,tile="1s"})
    routes.ActionNewRound({tiles={"3m"}})
    routes.ActionDiscardTile({seat=0,tile="2m"})
    local restored=json.decode(data[5][#data[5]-1])
    local next=json.decode(data[5][#data[5]])
    assert(restored.name=="restore" and restored.actions[2].step==21)
    assert(next.name=="restore" and #next.actions==1 and next.actions[1].step==22)
end)

test("a code upgrade preserves the seat, pending replay and cached parsers exactly once", function()
    local state, s = {}, fixture()
    s.config.settings = {panelSwitch=true}
    local pb = {}
    for _, name in ipairs({"ResLogin","ResAuthGame","ResSyncGame","ActionNewRound","ActionDealTile"}) do
        local cls = {}
        pb[name] = setmetatable(cls, {type=cls,__call=function() end,
            ParseFromString=function() return 1,nil,3 end})
    end
    package.loaded.lq_upgrade_pb = pb
    local function install()
        local data, emit = sink()
        local fresh = dofile(dir.."adapter.lua")
        fresh(s,emit,json,M,appearance,events,dofile(dir.."panel.lua"),state)()
        return data[5]
    end
    local data = install()
    local function parse(name) return getmetatable(pb[name]).ParseFromString end
    local draw = parse("ActionDealTile")
    parse("ResLogin")({account_id=12345})
    parse("ResAuthGame")({seat_list={2,12345,3}})
    parse("ActionNewRound")({ju=1,tiles={"4z"}})
    parse("ResSyncGame")({step=24,game_restore={actions={
        {name="ActionNewRound",step=22,data="opaque"},
        {name="ActionDealTile",step=23,data="opaque"}}}})
    parse("ActionNewRound")({ju=1,tiles={"4z"}})
    for i=1,6 do
        local old, count = data, #data
        data = install()
        assert(draw == parse("ActionDealTile"))
        local x,y,z = draw({seat=1,tile="5p"})
        assert(x==1 and not y and z==3 and #old==count and #data==1)
        local row = json.decode(data[1])
        if i==1 then
            assert(row.name=="restore" and row.actions[2].step==23)
            assert(row.actions[1].self==1 and row.actions[1].players==3)
        else
            assert(row.name=="draw" and row.seat==1 and row.tile=="5p")
        end
    end
    package.loaded.lq_upgrade_pb = nil
end)

test("same UUID survives incomplete authentication and other tables always reset", function()
    local data,emit = sink()
    local routes = panel(M,emit,json)
    local function latest() return json.decode(data[5][#data[5]]) end
    local function request(key)
        routes.ReqAuthGame({account_id=5731,game_uuid=key,token="private"})
    end
    request("private-one")
    routes.ResAuthGame({seat_list={8,5731,43}})
    routes.ActionPrototype({name="ActionNewRound", step=0})
    routes.ActionNewRound({ju=1,tiles={"4z"}})
    assert(latest().numbered and latest().self==1)
    routes.ResLogin({account_id=0})
    routes.NotifyRoomGameStart({game_uuid="private-one"})
    assert(latest().name=="start")
    for i=1,5 do
        request("private-one")
        routes.ResAuthGame({})
        assert(latest().name=="recovering")
        routes.ReqSyncGame({step=1})
        routes.ResSyncGame({step=1})
        assert(latest().name=="resume")
    end
    routes.ReqSyncGame({step=5})
    assert(latest().name=="recovering" and latest().since==5)
    routes.ResSyncGame({step=5})
    assert(latest().name=="resume")
    request("private-two")
    routes.ResAuthGame({is_game_start=true,seat_list={8,5731,43}})
    assert(latest().name=="sync")
    assert(not table.concat(data[5]):find("private") and not table.concat(data[5]):find("5731"))
end)

test("mixed nested and deferred replays consume each public action once", function()
    local data, emit = sink()
    local function read(name, bytes)
        if bytes=="already-typed" then return {seat=1,tile="9p",left_tile_count=68} end
    end
    local routes=panel(M,emit,json,nil,nil,read)
    routes.ResEnterGame({step=4,game_restore={actions={
        {name="ActionNewRound",step=1,data="opaque"},
        {name="ActionDiscardTile",step=2,data="opaque"},
        {name="ActionDealTile",step=3,data="already-typed"}}}})
    routes.ActionNewRound({ju=0,tiles={"1m"}})
    routes.ActionDiscardTile({seat=0,tile="7s"})
    local batch=json.decode(data[5][#data[5]])
    assert(batch.name=="restore" and #batch.actions==3)
    local count=#data[5]
    routes.ActionDealTile({seat=1,tile="9p",left_tile_count=68})
    assert(#data[5]==count)
    routes.ActionPrototype({name="ActionDiscardTile",step=4})
    routes.ActionDiscardTile({seat=1,tile="9p"})
    assert(#data[5]==count+1 and json.decode(data[5][count+1]).step==4)
end)

print("1.."..n)
