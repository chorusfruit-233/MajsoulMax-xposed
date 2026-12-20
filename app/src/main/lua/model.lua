-- Operations shared by plain Lua tables and ToLua's protobuf-lua messages.
-- Repeated protobuf fields own their containers and cannot be replaced by assignment.
local M = {}

local function field(obj, key)
    if type(obj) ~= "table" then return false end
    local mt = getmetatable(obj)
    return not (type(mt) == "table" and mt._getter) or mt._getter[key] ~= nil
end

function M.optional(obj, key)
    if not field(obj, key) then return nil end
    if obj.HasField and not obj:HasField(key) then return nil end
    return obj[key]
end

function M.child(obj, key)
    if not field(obj, key) then return nil end
    if obj[key] == nil then obj[key] = {} end
    return obj[key]
end

function M.list(source)
    local copy = {}
    for i, value in ipairs(source or {}) do copy[i] = value end
    return copy
end

function M.index(list)
    local set = {}
    for _, id in ipairs(list or {}) do set[id] = true end
    return set
end

function M.append(list, value)
    if list.add and type(value) == "table" then
        M.put(list:add(), value)
    elseif list.append then
        list:append(value)
    else
        list[#list + 1] = value
    end
end

function M.put(obj, patch)
    for key, value in pairs(patch) do
        if field(obj, key) then
            if type(value) ~= "table" then
                obj[key] = value
            elseif obj.ClearField then
                -- ToLua's ClearField only accepts singular fields.
                local list = obj[key]
                for i = #list, 1, -1 do list:remove(i) end
                for _, item in ipairs(value) do M.append(list, item) end
            else
                obj[key] = M.list(value)
            end
        end
    end
end

-- Copy only decoded actions. Never serialize a login, account, or request object.
local private = {access_token=true, token=true, password=true, phone=true, email=true,
                 oauth_token=true, session=true, auth_token=true, cookie=true}
local function project(obj, depth)
    if depth > 16 then error("nested action") end
    if type(obj) == "userdata" or type(obj) == "cdata" then return tostring(obj) end
    if type(obj) ~= "table" then return obj end
    local result = {}
    local mt = getmetatable(obj)
    if type(mt) == "table" and mt._descriptor then
        for _, descriptor in ipairs(mt._descriptor.fields) do
            local name = descriptor.name
            if not private[name] and descriptor.type ~= 12 then -- omit opaque bytes
                if descriptor.label == 3 then
                    result[name] = project(M.list(obj[name]), depth + 1)
                elseif descriptor.type ~= 11 or M.optional(obj, name) then
                    result[name] = project(obj[name], depth + 1)
                end
            end
        end
    else
        for k, value in pairs(obj) do
            if (type(k) == "number" or type(k) == "string" and not k:match("^_") and not private[k])
                and type(value) ~= "function" then
                result[k] = project(value, depth + 1)
            end
        end
    end
    return result
end

function M.action(obj) return project(obj, 0) end

function M.zone(id, name)
    if not name or not id or id == 0 then return name end
    if name:match("^%[CN%]") or name:match("^%[JP%]") or name:match("^%[EN%]")
        or name:sub(1, 4) == "[??]" then return name end
    local code = math.floor(id / 8388608)
    local prefix = code <= 6 and "[CN]" or code <= 12 and "[JP]" or code <= 15 and "[EN]" or "[??]"
    return prefix .. name
end

-- Public replay and friend identifiers use unsigned 32-bit arithmetic.
local function xor(a, b)
    local r, bit = 0, 1
    while a > 0 or b > 0 do
        if a % 2 ~= b % 2 then r = r + bit end
        a, b, bit = math.floor(a / 2), math.floor(b / 2), bit * 2
    end
    return r
end

local function friend(id)
    local p = xor(6139246, id)
    local z = p % 67108864
    local high = p - z
    for _ = 1, 5 do z = (z % 512) * 131072 + math.floor(z / 512) end
    return (high + z + 10000000) % 4294967296
end

local function anonymous(uuid)
    local digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    local out = ""
    for i = 1, #uuid do
        local char = uuid:sub(i, i)
        local pos = digits:find(char, 1, true)
        if pos then
            local n = (pos - 1 + 16 + i) % 36 + 1
            char = digits:sub(n, n)
        end
        out = out .. char
    end
    return out
end

function M.record(head, me)
    if not head or not head.uuid or #head.uuid > 128 or head.uuid == "" then return nil end
    local labels = {"东", "南", "西", "北"}
    local lines = {}
    for _, p in ipairs(head.accounts or {}) do
        if p.account_id and p.account_id > 0 and #lines < 4 then
            local id = p.account_id
            local perspective = (xor((7 * id + 1117113) % 4294967296, 86216345) + 1358437) % 4294967296
            local seat = labels[(p.seat or 0) + 1] or "?"
            local suffix = "_a" .. perspective
            lines[#lines + 1] = seat .. (id == me and "（自己）" or " · ") .. M.zone(id, p.nickname or "")
                .. "\n账号 " .. id .. "  ·  好友 " .. friend(id)
                .. "\n" .. head.uuid .. suffix .. "\n" .. anonymous(head.uuid) .. suffix .. "_2"
        end
    end
    if #lines > 0 then return table.concat(lines, "\n\n") end
end

return M
