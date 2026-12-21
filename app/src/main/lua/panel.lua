-- Private in-process feed. Never consult the HTTP filters, copy opaque bytes,
-- or pass account identifiers, player profiles or network messages to Go.
return function(M, emit, json)
    local handlers = {}
    local account, me, players, pending, header
    local names = {
        ActionNewRound="start", ActionDealTile="draw", ActionDiscardTile="discard",
        ActionChiPengGang="meld", ActionAnGangAddGang="kan", ActionBaBei="north",
        ActionLiqi="reach", ActionHule="end", ActionNoTile="end", ActionLiuJu="end",
        ActionChangeTile="unsupported", ActionSelectGap="unsupported",
        ActionHuleXueZhanMid="unsupported", ActionHuleXueZhanEnd="end",
    }
    local function send(event)
        local data = json.encode(event)
        if #data > 262144 then data = '{"name":"sync"}' end
        emit(5, data)
    end
    function handlers.ResLogin(msg)
        -- Refreshing the lobby identity during a match does not start a
        -- different game. Keep the authenticated seat until it changes.
        if me and account and account == msg.account_id then return end
        account, me, players, pending, header = msg.account_id, nil, nil, nil, nil
        send({name="reset"})
    end
    function handlers.ResAuthGame(msg)
        me, players, pending, header = nil, #(msg.seat_list or {}), nil, nil
        for i, id in ipairs(msg.seat_list or {}) do
            if account and account > 0 and id == account then me = i - 1 end
        end
        send({name=msg.is_game_start and "sync" or "reset"})
    end
    function handlers.NotifyGameEndResult()
        pending, header = nil, nil
        send({name="end"})
    end
    handlers.NotifyGameTerminate = handlers.NotifyGameEndResult

    local function project(kind, msg)
        local row = {name=kind}
        if kind == "end" or kind == "unsupported" then return row end
        if kind == "start" then
            row.players = players and players > 0 and players or #(msg.scores or {})
            row.self, row.dealer, row.wind = me, msg.ju or 0, msg.chang or 0
            row.tiles, row.left = M.list(msg.tiles), M.optional(msg, "left_tile_count")
        else
            row.seat = msg.seat or 0
            if kind == "reach" then return row end
            if kind == "draw" then
                row.left = M.optional(msg, "left_tile_count")
                if not me or me == row.seat then row.tile = msg.tile end
            elseif kind == "discard" then
                row.tile, row.riichi = msg.tile, msg.is_liqi or msg.is_wliqi or false
            elseif kind == "meld" then
                row.mode, row.tiles, row.froms = msg.type or 0, M.list(msg.tiles), M.list(msg.froms)
            elseif kind == "kan" then
                row.mode, row.tile = msg.type, msg.tiles
            end
            row.furiten = M.optional(msg, "zhenting")
        end
        if kind ~= "meld" then
            row.doras = M.list(msg.doras)
            if kind == "start" and #row.doras == 0 and msg.dora and msg.dora ~= "" then
                row.doras[1] = msg.dora
            end
        end
        local liqi = M.optional(msg, "liqi")
        if liqi then row.reach = liqi.seat or 0 end
        local op = M.optional(msg, "operation")
        if op then
            row.self = me or op.seat or 0
            -- A missing operation (e.g. replay) is different from a turn
            -- where the game offered a discard but no riichi.
            local ownTurn = kind == "start" or (kind == "draw" and row.seat == row.self)
            if ownTurn and #(op.operation_list or {}) > 0 then row.noRiichi = true end
            for _, action in ipairs(op.operation_list or {}) do
                if action.type == 1 and kind == "meld" then row.forbidden = M.list(action.combination)
                elseif ownTurn and action.type == 7 then
                    row.noRiichi = false
                    row.riichiTiles = M.list(action.combination)
                elseif kind == "discard" and (action.type == 2 or action.type == 3) then
                    row.calls = row.calls or {}
                    for _, combination in ipairs(action.combination or {}) do
                        if combination:match("^[0-9][mpsz]|[0-9][mpsz]$") then
                            row.calls[#row.calls+1] = combination
                        end
                    end
                elseif action.type == 8 then row.tsumo = true
                elseif action.type == 9 then row.ron = true end
            end
        end
        if kind == "start" then
            local seat = row.self or (#row.tiles == 14 and row.dealer)
            local score = seat and (msg.scores or {})[seat + 1]
            if score then row.lowScore = score < 1000 end
        end
        return row
    end

    local function snapshot(s)
        if not s or #(s.hands or {}) == 0 then return end
        local row = {
            self=me, dealer=s.ju or 0, wind=s.chang or 0, seat=s.index_player or 0,
            tiles=M.list(s.hands), doras=M.list(s.doras), left=M.optional(s, "left_tile_count"),
            furiten=M.optional(s, "zhenting"), table={}
        }
        for i, p in ipairs(s.players or {}) do
            local pos = M.optional(p, "liqiposition")
            local seat = {river=M.list(p.qipais), melds={}, count=p.tilenum,
                          riichi=pos and pos >= 0 or false}
            for j, m in ipairs(p.mings or {}) do
                seat.melds[j] = {mode=m.type or 0, tiles=M.list(m.tile), froms=M.list(m.from)}
            end
            row.table[i] = seat
            local score = M.optional(p, "score")
            if i-1 == me and score then row.lowScore = score < 1000 end
        end
        return row
    end

    local function actionKind(name)
        return names[(name or ""):match("([%w_]+)$")]
    end
    -- Associate the sequence number with the next typed callback. Never
    -- copy ActionPrototype.data or decode a network payload here.
    function handlers.ActionPrototype(msg)
        header = {kind=actionKind(msg.name), step=M.optional(msg, "step")}
    end

    -- A reconnect can mix decoded tables with actions awaiting host decoding.
    local function advance()
        while pending.rows[pending.cursor] do pending.cursor = pending.cursor + 1 end
        if pending.cursor > #pending.kinds then
            local batch = pending
            pending = nil
            if #batch.rows > 0 or batch.snapshot then
                send({name="restore", actions=batch.rows, snapshot=batch.snapshot})
            end
        end
    end
    function handlers.ResSyncGame(msg)
        if msg.is_end then handlers.NotifyGameEndResult(); return end
        local restore = M.optional(msg, "game_restore")
        if not restore then return end
        local batch = {rows={}, kinds={}, steps={}, cursor=1, snapshot=snapshot(M.optional(restore, "snapshot"))}
        if #(restore.actions or {}) > 1024 then
            pending, header = nil, nil
            send({name=batch.snapshot and "restore" or "sync", snapshot=batch.snapshot})
            return
        end
        for _, item in ipairs(restore.actions or {}) do
            local kind = actionKind(item.name)
            if kind then
                local i = #batch.kinds + 1
                batch.kinds[i], batch.steps[i] = kind, M.optional(item, "step")
                if type(item.data) == "table" then
                    batch.rows[i] = project(kind, item.data)
                    batch.rows[i].step = batch.steps[i]
                end
            end
        end
        -- A successful empty acknowledgement carries no change to the hand.
        if #batch.kinds == 0 and not batch.snapshot then return end
        pending, header = batch, nil
        advance()
        if pending then
            if pending.snapshot then
                send({name="restore", snapshot=pending.snapshot})
            elseif pending.kinds[1] == "start" then
                send({name="sync"})
            else
                send({name="recovering"})
            end
        end
    end
    handlers.ResEnterGame = handlers.ResSyncGame
    for name, key in pairs(names) do
        local kind = key
        handlers[name] = function(msg)
            local row = project(kind, msg)
            if header and header.kind == kind then row.step = header.step end
            header = nil
            if pending then
                local expected = pending.steps[pending.cursor]
                if pending.kinds[pending.cursor] == kind and (not row.step or not expected or row.step == expected) then
                    row.step = expected or row.step
                    pending.rows[pending.cursor] = row
                    advance()
                    return
                end
                pending = nil
            end
            send(row)
        end
    end
    -- Keep the local seat across toggles, but never finish a stale restore.
    return handlers, function() pending, header = nil, nil end
end
