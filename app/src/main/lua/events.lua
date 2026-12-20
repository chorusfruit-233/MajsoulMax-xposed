-- Only already-decoded, allowlisted game events reach the loopback helper.
return function(options, M, emit, json)
    local handlers = {}
    if not options.helperSwitch then return handlers end
    local methods, allowed = M.index(options.sendMethod), M.index(options.sendAction)
    local pending
    local function post(tableValue)
        local text = json.encode(tableValue)
        if #text <= 262144 then emit(1, text) end
    end

    if methods[".lq.Lobby.login"] or methods[".lq.Lobby.oauth2Login"] then
        -- Both login methods share exactly the same response type.
        function handlers.ResLogin(msg)
            pending = nil
            if msg.account_id and msg.account_id > 0 then post({account_id=msg.account_id}) end
        end
    end
    if methods[".lq.Lobby.fetchFriendList"] then
        function handlers.ResFriendList(msg) post({friend_count=msg.friend_count or #(msg.friends or {})}) end
    end
    if methods[".lq.Lobby.fetchGameRecordList"] then
        function handlers.ResGameRecordList(msg) post({total_count=msg.total_count or #(msg.record_list or {})}) end
    end
    if methods[".lq.FastTest.authGame"] then
        function handlers.ResAuthGame(msg)
            pending = nil
            local game = M.optional(msg, "game_config")
            local meta = M.optional(game, "meta")
            local mode = M.optional(game, "mode")
            local rule = M.optional(mode, "detail_rule")
            local seats = M.list(msg.seat_list)
            local players = {}
            for i, p in ipairs(msg.players or {}) do players[i] = {account_id=p.account_id} end
            post({seat_list=seats, players=players, is_game_start=msg.is_game_start or false,
                ready_id_list=M.list(msg.ready_id_list),
                game_config={category=game and game.category or 0, meta={mode_id=meta and meta.mode_id or 0},
                    mode={mode=mode and mode.mode or 0, detail_rule={guyi_mode=rule and rule.guyi_mode or 0}}}})
        end
    end
    if methods[".lq.NotifyPlayerLoadGameReady"] then
        function handlers.NotifyPlayerLoadGameReady(msg) post({ready_id_list=M.list(msg.ready_id_list)}) end
    end

    local live = methods[".lq.ActionPrototype"]
    if not live and not methods[".lq.FastTest.syncGame"] then return handlers end

    -- Current clients nest LiQiSuccess in an action. Some older clients emit
    -- ActionLiqi on its own. Honour the selection in both representations.
    local listen = M.index(options.sendAction)
    if allowed.ActionLiqi then
        for _, name in ipairs({"ActionDealTile", "ActionChiPengGang", "ActionLiuJu",
                               "ActionHuleXueZhanMid", "ActionFillAwaitingTiles"}) do
            listen[name] = true
        end
    end

    local function actionData(name, data)
        local copy = M.action(data)
        if not allowed.ActionLiqi then copy.liqi = nil end
        if name == "ActionNewRound" then
            -- Compatibility marker expected by mahjong-helper. Never change the game object.
            copy.md5 = "0123456789abcdef0123456789abcdef"
        end
        return next(copy) and copy or json.object()
    end

    local function flush()
        if pending and pending.remaining == 0 then
            local batch = {}
            for _, row in ipairs(pending.actions) do
                if allowed[row.name] then
                    batch[#batch+1] = row
                elseif row.data.liqi then
                    batch[#batch+1] = {name="ActionLiqi", data=row.data.liqi}
                end
            end
            pending = nil
            post({sync_game_actions=batch})
        end
    end

    if methods[".lq.FastTest.syncGame"] then
        function handlers.ResSyncGame(msg)
            pending = nil
            local restore = M.optional(msg, "game_restore")
            if not restore or not restore.actions or #restore.actions > 4096 then return end
            local batch = {actions={}, remaining=0, cursor=1}
            for _, item in ipairs(restore.actions) do
                local name = item.name
                if listen[name] then
                    local row = {name=name}
                    if type(item.data) == "table" then
                        row.data = actionData(name, item.data)
                    elseif not item.data or item.data == "" then
                        row.data = json.object()
                    else
                        -- Wait for the host to materialize this typed action.
                        batch.remaining = batch.remaining + 1
                    end
                    batch.actions[#batch.actions+1] = row
                end
            end
            pending = batch
            flush()
        end
    end

    for action in pairs(listen) do
        local name = action
        handlers[name] = function(msg)
            if pending then
                while pending.actions[pending.cursor] and pending.actions[pending.cursor].data do
                    pending.cursor = pending.cursor + 1
                end
                local row = pending.actions[pending.cursor]
                if row and row.name == name then
                    row.data = actionData(name, msg)
                    pending.remaining = pending.remaining - 1
                    flush()
                    return
                end
                -- A fresh live event after an incomplete restore supersedes the old batch.
                pending = nil
            end
            if not live then return end
            if not allowed[name] then
                local liqi = M.optional(msg, "liqi")
                if liqi then post(M.action(liqi)) end
                return
            end
            local data = actionData(name, msg)
            post(data)
            if data.liqi then post(data.liqi) end
        end
    end
    return handlers
end
