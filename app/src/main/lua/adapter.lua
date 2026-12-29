-- A ToLua protobuf-lua message exposes its methods on the class metatable.
-- Operate after successful parsing and return every value from the host unchanged.
return function(snapshot, emit, json, M, appearance, events, panelEvents, shared)
    shared = shared or {}
    local settings, draw, choices, observe, helper, panel, targets
    local seen, registered = shared.seen or {}, shared.registered or {}
    shared.seen, shared.registered = seen, registered
    -- Factory-only message classes may never appear in package.loaded.
    local generated = shared.generated or setmetatable({}, {__mode="k"})
    shared.generated = generated
    local announced, warned, frame, account = shared.announced, false, 0, shared.account
    -- Parse only nested actions of a typed GameRestore, on disposable
    -- messages. Keep this private read out of all observers (including HTTP).
    local classes = shared.classes or setmetatable({}, {__mode="v"})
    shared.classes = classes
    local function decode(name, bytes)
        local class = classes[name]
        if not class or #bytes == 0 or #bytes > 65536 then return end
        shared.readingRestore = true
        local ok, value = pcall(function()
            local obj = class()
            obj:ParseFromString(bytes)
            return obj
        end)
        shared.readingRestore = nil
        if ok then return value end
    end
    local feed, clearRestore
    if panelEvents then
        local save
        feed, clearRestore, save = panelEvents(M, function(kind, data)
            if settings.panelSwitch then emit(kind, data) end
        end, json, function() return settings and settings.neuralMode end, shared.save and shared.save(), decode)
        shared.save = save
    end

    -- Existing class wrappers dispatch through these upvalues. Build a full
    -- replacement first. Keep the private seat and active round across edits.
    local function apply(next)
        local options = next.config.settings
        local routes, requests, onChoice = {}, {}, nil
        if options.modSwitch then
            -- Private PRNG: appearance rolls must not consume the game's random sequence.
            local seed = os and os.time and os.time() % 2147483646 + 1 or 1
            routes, requests, onChoice = appearance(next, M, emit, json, function(count)
                seed = (seed * 16807) % 2147483647
                return seed % count + 1
            end, account)
        end
        if not options.rememberChoices then requests = {} end
        local outgoing = events(options, M, emit, json)
        local incoming = options.panelSwitch and feed or {}
        local wanted = {ResLogin=true, ResAuthGame=true}
        for _, map in ipairs({routes, requests, outgoing, incoming}) do
            for name in pairs(map) do wanted[name] = true end
        end
        if shared.enabled ~= nil and shared.enabled ~= options.panelSwitch and clearRestore then clearRestore() end
        shared.enabled = options.panelSwitch
        settings, draw, choices, observe = options, routes, requests, onChoice
        helper, panel, targets = outgoing, incoming, wanted
        frame, warned = 0, false
    end
    apply(snapshot)

    local function warning()
        if not warned then
            warned = true
            emit(4, "部分显示数据与当前版本不兼容")
        end
    end

    local function received(name, obj)
        if shared.readingRestore then return end
        local err = M.optional(obj, "error")
        if err and err.code and err.code ~= 0 then return end
        local identity = name == "ResLogin" or name == "ResAuthGame"
        if name == "ResLogin" then
            account = (obj.account_id or 0) > 0 and obj.account_id or nil
            shared.account = account
        end
        local project = panel[name] or (identity and feed and feed[name])
        if project and not pcall(project, obj) and settings.panelSwitch then
            emit(5, identity and '{"name":"sync"}' or '{"name":"missing"}')
            warning()
        end
        if helper[name] and not pcall(helper[name], obj) then warning() end
        if draw[name] then draw[name](obj) end
        if not announced and (panel[name] or helper[name] or draw[name]) then
            announced, shared.announced = true, true
            emit(4, "已接入游戏数据")
        end
    end

    local function selected(name, obj)
        if (name == "ReqSyncGame" or name == "ReqAuthGame") and panel[name] then panel[name](obj) end
        if choices[name] then observe(name, obj) end
    end

    -- A game may cache these wrappers. They retain only a mutable routing
    -- table, so repeated APK upgrades never layer parsers or duplicate events.
    shared.received, shared.selected, shared.warning = received, selected, warning

    -- Some protobuf implementations delegate ParseFromString to the public
    -- MergeFromString method on the same object. Dispatch the outer call once.
    local parsing = setmetatable({}, {__mode="k"})
    local function wrap(member, key, name, callback)
        local original = rawget(member, key)
        if type(original) ~= "function" then return false end
        local function after(obj, ...)
            if not pcall(shared[callback], name, obj) then shared.warning() end
            return ...
        end
        local function parsed(obj, ok, ...)
            parsing[obj] = nil
            if not ok then error((...), 0) end
            return after(obj, ...)
        end
        member[key] = function(obj, ...)
            if key == "ParseFromString" then
                parsing[obj] = true
                return parsed(obj, pcall(original, obj, ...))
            end
            if key == "MergeFromString" and parsing[obj] then return original(obj, ...) end
            return after(obj, original(obj, ...))
        end
        return true
    end

    local function bind(name, class)
        if not targets[name] or type(class) ~= "table" then return end
        local member = getmetatable(class)
        if type(member) ~= "table" then return end
        if rawget(member, "type") ~= class or type(rawget(member, "__call")) ~= "function" then return end
        if name:match("^Action") then classes[name] = class end
        if seen[member] then return end
        local installed
        if choices[name] or name == "ReqSyncGame" or name == "ReqAuthGame" then
            installed = wrap(member, "SerializeToString", name, "selected")
            installed = wrap(member, "SerializeToIOString", name, "selected") or installed
        else
            installed = wrap(member, "ParseFromString", name, "received")
            installed = wrap(member, "MergeFromString", name, "received") or installed
        end
        if installed then
            seen[member], registered[name] = true, true
        end
    end

    local function visit(module)
        if type(module) ~= "table" then return end
        for key in pairs(targets) do
            local class = rawget(module, key)
            if class then bind(key, class) end
        end
    end

    shared.generatedClass = function(name, class)
        generated[class] = name
        if targets[name] and not pcall(bind, name, class) then warning() end
    end
    for class, name in pairs(generated) do bind(name, class) end

    local function factory(protobuf)
        if type(protobuf) ~= "table" or seen[protobuf] then return end
        local build = rawget(protobuf, "Message")
        if type(build) ~= "function" then return end
        seen[protobuf] = true
        protobuf.Message = function(descriptor, ...)
            local class = build(descriptor, ...)
            if type(descriptor) == "table" then
                local name = descriptor.name
                local full = descriptor.full_name
                if type(name) == "string" and type(class) == "table"
                    and (not full or full == name or full == "lq." .. name or full == ".lq." .. name) then
                    shared.generatedClass(name, class)
                end
            end
            return class
        end
    end

    return function(next)
        if next then
            apply(next)
            for class, name in pairs(generated) do bind(name, class) end
        end
        frame = frame + 1
        if frame > 8 and frame % 60 ~= 0 then return true end
        local loaded = package.loaded
        factory(loaded["protobuf.protobuf"])
        factory(loaded.protobuf)
        visit(rawget(_G, "lq"))
        for key, module in pairs(loaded) do
            if type(key) == "string" and type(module) == "table" then
                local lower = key:lower()
                if lower:find("pb", 1, true) or lower:find("proto", 1, true)
                    or lower:find("lq", 1, true) or lower:find("liqi", 1, true) then
                    visit(module)
                    visit(rawget(module, "lq"))
                end
            end
        end
        if (registered.ResLogin or not targets.ResLogin)
            and (registered.ResFetchInfo or not targets.ResFetchInfo)
            and (registered.ResAuthGame or not targets.ResAuthGame)
            and (registered.ActionNewRound or not targets.ActionNewRound) then return nil end
        if frame >= 7200 then
            if not announced and (settings.modSwitch or settings.panelSwitch or settings.helperSwitch) then
                emit(4, "没有找到兼容的 ToLua 消息接口")
            end
            return nil
        end
        return true
    end
end
