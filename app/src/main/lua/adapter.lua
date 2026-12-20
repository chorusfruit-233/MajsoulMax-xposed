-- A ToLua protobuf-lua message exposes its methods on the class metatable.
-- Operate after successful parsing and return every value from the host unchanged.
return function(snapshot, emit, json, M, appearance, events, panelEvents)
    local settings = snapshot.config.settings
    local draw, choices, observe = {}, {}, nil
    if settings.modSwitch then
        -- Private PRNG: local appearance rolls must not consume the game's random sequence.
        local seed = os and os.time and os.time() % 2147483646 + 1 or 1
        draw, choices, observe = appearance(snapshot, M, emit, json, function(count)
            seed = (seed * 16807) % 2147483647
            return seed % count + 1
        end)
    end
    if not settings.rememberChoices then choices = {} end
    local helper = events(settings, M, emit, json)
    local panel = settings.panelSwitch and panelEvents(M, emit, json) or {}
    local seen, registered, targets = {}, {}, {}
    local announced, warned = false, false
    for _, map in ipairs({draw, choices, helper, panel}) do
        for name in pairs(map) do targets[name] = true end
    end

    local function warning()
        if not warned then
            warned = true
            emit(4, "部分显示数据与当前版本不兼容")
        end
    end

    local function received(name, obj)
        local err = M.optional(obj, "error")
        if err and err.code and err.code ~= 0 then return end
        if panel[name] and not pcall(panel[name], obj) then
            emit(5, '{"name":"sync"}')
            warning()
        end
        if helper[name] and not pcall(helper[name], obj) then warning() end
        if draw[name] then draw[name](obj) end
        if not announced then
            announced = true
            emit(4, "已接入游戏数据")
        end
    end

    local function wrap(member, key, name, callback)
        local original = rawget(member, key)
        if type(original) ~= "function" then return false end
        local function after(obj, ...)
            if not pcall(callback, name, obj) then warning() end
            return ...
        end
        member[key] = function(obj, ...)
            return after(obj, original(obj, ...))
        end
        return true
    end

    local function bind(name, class)
        if not targets[name] or type(class) ~= "table" then return end
        local member = getmetatable(class)
        if type(member) ~= "table" or seen[member] then return end
        if rawget(member, "type") ~= class or type(rawget(member, "__call")) ~= "function" then return end
        local installed
        if choices[name] then
            installed = wrap(member, "SerializeToString", name, observe)
            installed = wrap(member, "SerializeToIOString", name, observe) or installed
        else
            installed = wrap(member, "ParseFromString", name, received)
            installed = wrap(member, "MergeFromString", name, received) or installed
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
                if targets[name] and (not full or full == name or full == "lq." .. name or full == ".lq." .. name) then
                    if not pcall(bind, name, class) then warning() end
                end
            end
            return class
        end
    end

    local frame = 0
    return function()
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
            if not announced then emit(4, "没有找到兼容的 ToLua 消息接口") end
            return nil
        end
        return true
    end
end
