-- Local presentation only. No serialization or network transport is replaced here.
return function(snapshot, M, emit, json, choose)
    local config, catalog = snapshot.config, snapshot.catalog
    local p, options = config.profile, config.settings
    local characters, skins = M.index(catalog.character), M.index(catalog.skin)
    local me
    local routes, choices = {}, {}

    local function skinFor(id)
        local key = tostring(id)
        local skin = p.charSkin[key]
        if not skins[skin] then
            skin = tonumber("40" .. key:sub(5) .. "01")
            p.charSkin[key] = skin
        end
        return skin
    end

    if not characters[p.mainChar] then p.mainChar = catalog.character[1] end
    for _, id in ipairs(catalog.character) do skinFor(id) end

    local function selectedViews(roll)
        local preset = p.viewsPresets[p.presetIndex + 1] or p.viewsPresets[1] or {}
        local result, frame = {}, 0
        for i, slot in ipairs(preset) do
            local item = slot.item_id
            if roll and slot.type == 1 and #slot.item_id_list > 0 then
                item = slot.item_id_list[choose(#slot.item_id_list)]
            end
            result[i] = {slot=slot.slot, item_id=item, type=slot.type, item_id_list=M.list(slot.item_id_list)}
            if slot.slot == 5 then frame = item end
        end
        return result, frame
    end

    local function character(id, skin, views)
        local extra = p.emojiSwitch and catalog.emoji[tostring(id)] or {}
        return {charid=id, skin=skin or skinFor(id), is_upgraded=true, level=5, exp=0,
                rewarded_level={1,2,3,4,5}, extra_emoji=extra, views=views or selectedViews(false)}
    end

    local function characterInfo(info)
        if not info then return end
        local list = {}
        for i, id in ipairs(catalog.character) do list[i] = character(id) end
        M.put(info, {characters=list, skins=catalog.skin, main_character_id=p.mainChar,
            character_sort=p.starCharacter, hidden_characters=p.hiddenCharacters,
            finished_endings=catalog.endings, rewarded_endings=catalog.endings})
    end
    routes.ResCharacterInfo = characterInfo

    local function bagInfo(info)
        local bag = M.optional(info, "bag")
        if not bag then return end
        local items = M.child(bag, "items")
        if not items then return end
        local seen = {}
        for _, item in ipairs(items) do seen[item.item_id] = true end
        for _, ids in ipairs({catalog.item, catalog.loading_image}) do
            for _, id in ipairs(ids) do
                if not seen[id] then
                    seen[id] = true
                    M.append(items, {item_id=id, stack=1})
                end
            end
        end
    end
    routes.ResBagInfo = bagInfo

    function routes.ResTitleList(msg) M.put(msg, {title_list=catalog.title}) end

    function routes.ResAllcommonViews(msg)
        local presets = {}
        for i, slots in ipairs(p.viewsPresets) do
            presets[i] = {index=i-1, name="View " .. (i-1), values=slots}
        end
        M.put(msg, {use=p.presetIndex, views=presets})
    end

    function routes.ResRandomCharacter(msg)
        local pool = {}
        for _, pair in ipairs(p.randomCharPool) do
            if characters[pair[1]] and skins[pair[2]] then
                pool[#pool + 1] = {character_id=pair[1], skin_id=pair[2]}
            end
        end
        M.put(msg, {enabled=p.randomCharSwitch, pool=pool})
    end

    function routes.ResSetHiddenCharacter(msg)
        M.put(msg, {hidden_characters=p.hiddenCharacters})
    end

    function routes.ResServerSettings(msg)
        local nick = M.optional(M.optional(msg, "settings"), "nickname_setting")
        if nick and p.antiNicknameCensorship then M.put(nick, {enable=0, nicknames={}}) end
    end

    function routes.ResFetchInfo(msg)
        characterInfo(M.optional(msg, "character_info"))
        bagInfo(M.optional(msg, "bag_info"))
        for field, fn in pairs({all_common_views=routes.ResAllcommonViews, title_list=routes.ResTitleList,
                random_character=routes.ResRandomCharacter, server_setting=routes.ResServerSettings}) do
            local sub = M.child(msg, field)
            if sub then fn(sub) end
        end
    end

    local function account(a)
        if not a then return end
        local _, frame = selectedViews(false)
        M.put(a, {avatar_id=skinFor(p.mainChar), avatar_frame=frame, title=p.title,
            loading_image=p.loadingBg, verified=p.verified})
        if p.nickname ~= "" then M.put(a, {nickname=p.nickname}) end
    end

    function routes.ResLogin(msg)
        me = msg.account_id
        if me == 0 then me = nil end
        if me then account(M.optional(msg, "account")) end
    end

    function routes.ResAccountInfo(msg)
        local a = M.optional(msg, "account")
        if me and a and a.account_id == me then account(a) end
    end

    local function players(list, roll)
        for _, player in ipairs(list or {}) do
            if me and player.account_id == me then
                local id, skin = p.mainChar, skinFor(p.mainChar)
                if roll and p.randomCharSwitch and #p.randomCharPool > 0 then
                    local pair = p.randomCharPool[choose(#p.randomCharPool)]
                    if characters[pair[1]] and skins[pair[2]] then id, skin = pair[1], pair[2] end
                end
                local views, frame = selectedViews(roll)
                M.put(player, {avatar_id=skin, avatar_frame=frame, verified=p.verified, title=p.title, views=views})
                if p.nickname ~= "" then M.put(player, {nickname=p.nickname}) end
                local char = M.optional(player, "character")
                if char then M.put(char, character(id, skin, views)) end
            end
            if p.showServer then M.put(player, {nickname=M.zone(player.account_id, player.nickname)}) end
        end
    end

    function routes.ResCreateRoom(msg)
        local room = M.optional(msg, "room")
        if room then players(room.persons, false) end
    end
    routes.ResSelfRoom = routes.ResCreateRoom

    function routes.ResAuthGame(msg)
        local game = M.optional(msg, "game_config")
        if p.hintSwitch and game then
            local rule = M.optional(M.optional(game, "mode"), "detail_rule")
            if rule then M.put(rule, {bianjietishi=true}) end
            local meta = M.optional(game, "meta")
            if meta then
                local mode = ({[15]=11, [16]=12, [25]=23, [26]=24})[meta.mode_id]
                if mode then M.put(meta, {mode_id=mode}) end
            end
        end
        players(msg.players, true)
        players(msg.robots, false)
    end

    function routes.NotifyRoomPlayerUpdate(msg)
        players(msg.player_list, false)
        players(msg.robots, false)
    end

    function routes.NotifyCustomContestSystemMsg(msg)
        local start = M.optional(msg, "game_start")
        if start then players(start.players, false) end
    end

    function routes.NotifyAccountUpdate(msg)
        local update = M.optional(msg, "update")
        if not update then return end
        -- Keep unrelated updates (coins, tasks, etc.) intact.
        local delta = M.optional(update, "character")
        if delta then
            for _, obj in ipairs(delta.characters or {}) do
                if characters[obj.charid] then M.put(obj, character(obj.charid)) end
            end
        end
        local main = M.optional(update, "main_character")
        if main then M.put(main, {character_id=p.mainChar, skin_id=skinFor(p.mainChar)}) end
    end

    function routes.NotifyGameFinishRewardV2(msg)
        local main = M.optional(msg, "main_character")
        if main then M.put(main, {exp=0, level=5, add=0}) end
    end

    function routes.ResGameRecord(msg)
        if not options.showRecords then return end
        local text = M.record(M.optional(msg, "head"), me)
        if text then emit(3, text) end
    end

    -- Observe only explicit appearance selections. Never change an outgoing request,
    -- replace a heartbeat, or fabricate a reward response.
    function choices.ReqChangeMainCharacter(msg)
        if not characters[msg.character_id] then return false end
        p.mainChar = msg.character_id
    end

    local function validPair(id, skin)
        return characters[id] and skins[skin] and math.floor(skinFor(id) / 100) == math.floor(skin / 100)
    end

    function choices.ReqChangeCharacterSkin(msg)
        if not validPair(msg.character_id, msg.skin) then return false end
        p.charSkin[tostring(msg.character_id)] = msg.skin
    end

    function choices.ReqUpdateCharacterSort(msg)
        p.starCharacter, p.hiddenCharacters = M.list(msg.sort), M.list(msg.hidden_characters)
    end
    function choices.ReqUseTitle(msg) p.title = msg.title or 0 end
    function choices.ReqSetLoadingImage(msg) p.loadingBg = M.list(msg.images) end
    function choices.ReqSetHiddenCharacter(msg) p.hiddenCharacters = M.list(msg.chara_list) end
    function choices.ReqRandomCharacter(msg)
        local pool = {}
        for _, pair in ipairs(msg.pool or {}) do
            if not validPair(pair.character_id, pair.skin_id) then return false end
            pool[#pool + 1] = {pair.character_id, pair.skin_id}
        end
        p.randomCharSwitch, p.randomCharPool = msg.enabled == true, pool
    end
    function choices.ReqSaveCommonViews(msg)
        local index = msg.save_index or 0
        if not p.viewsPresets[index + 1] then return false end
        local views, seen = {}, {}
        for _, v in ipairs(msg.views or {}) do
            local slot, kind = v.slot or 0, v.type or 0
            if seen[slot] or slot < 0 or slot > 255 or (kind ~= 0 and kind ~= 1) then return false end
            seen[slot] = true
            views[#views+1] = {slot=slot, type=kind, item_id=kind == 0 and (v.item_id or 0) or 0,
                item_id_list=kind == 1 and M.list(v.item_id_list) or {}}
        end
        p.viewsPresets[index + 1] = views
        if msg.is_use == 1 then p.presetIndex = index end
    end
    function choices.ReqUseCommonView(msg)
        local index = msg.index or 0
        if not p.viewsPresets[index + 1] then return false end
        p.presetIndex = index
    end

    local function observe(name, msg)
        if choices[name] and choices[name](msg) ~= false then emit(2, json.encode(p)) end
    end
    return routes, choices, observe
end
