-- cyberpath_telemetry: Cyber Engine Tweaks mod that exports player/vehicle telemetry
-- for the cyberpath Python bridge (cyberpath/game/telemetry.py).
--
-- Install: copy this folder to
--   Cyberpunk 2077/bin/x64/plugins/cyber_engine_tweaks/mods/cyberpath_telemetry/
-- Output (inside this mod folder, CET's io sandbox only allows the mod's own dir):
--   telemetry.json      one JSON object, overwritten ~20x per second
--   telemetry_log.jsonl optional append log (config.log = true)
--
-- Conventions written to the file are RAW game coordinates (x, y, z with z up).
-- Python converts them (yaw = atan2(fwd.y, fwd.x)).
--
-- API calls marked "UNVERIFIED" are written from memory of the CET / game script API and
-- must be checked in the real game (CET console shows errors; all are wrapped in pcall).

local config = {
    hz = 20,                 -- telemetry write rate
    log = false,             -- also append to telemetry_log.jsonl
    lidar = true,            -- 16-ray horizontal raycast "lidar"
    lidar_range_car = 80.0,  -- m (spec CALIBURN.lidar_range)
    lidar_range_foot = 25.0, -- m (spec ON_FOOT.lidar_range)
    lidar_height = 0.8,      -- m, ray origin above agent position
    lidar_start_car = 2.6,   -- m, start rays outside the own car body
    lidar_start_foot = 0.4,
    -- VERIFIED (source: https://raw.githubusercontent.com/WolvenKit/cet-examples/main/ai-components/TargetingHelper.lua):
    -- valid groups there: Dynamic, Vehicle, Static, Water, Terrain, PlayerBlocker (trees/barriers).
    lidar_groups = { "Static", "Vehicle" },
    show_window = true,
}

local N_LIDAR = 16
local state = {
    frame = 0,
    t = 0.0,
    acc = 0.0,
    last_pos = nil,
    vel = { 0.0, 0.0, 0.0 },
    status = "init",
    last_json = "",
    overlay = false,
    manual_goal = nil,       -- {x, y, z} set via the overlay button
    errors = 0,
    last_error = "",
}

-- ---------------------------------------------------------------- JSON
local function num(x)
    if x == nil or x ~= x or x == math.huge or x == -math.huge then return "null" end
    return string.format("%.3f", x)
end

local function encode(v)
    local tv = type(v)
    if v == nil then return "null"
    elseif tv == "boolean" then return v and "true" or "false"
    elseif tv == "number" then return num(v)
    elseif tv == "string" then
        return '"' .. v:gsub('[%c"\\]', function(c)
            if c == '"' then return '\\"' elseif c == "\\" then return "\\\\" end
            return string.format("\\u%04x", c:byte())
        end) .. '"'
    elseif tv == "table" then
        if #v > 0 or next(v) == nil and v.__array then
            local parts = {}
            for i = 1, #v do parts[i] = encode(v[i]) end
            return "[" .. table.concat(parts, ",") .. "]"
        end
        local parts = {}
        for k, val in pairs(v) do
            if k ~= "__array" then parts[#parts + 1] = encode(tostring(k)) .. ":" .. encode(val) end
        end
        return "{" .. table.concat(parts, ",") .. "}"
    end
    return "null"
end

-- ---------------------------------------------------------------- helpers
local function err(where, e)
    state.errors = state.errors + 1
    state.last_error = where .. ": " .. tostring(e)
end

local function try(where, f, ...)
    local ok, a, b = pcall(f, ...)
    if not ok then err(where, a); return nil end
    return a, b
end

local function v3(v)
    if v == nil then return nil end
    return { v.x, v.y, v.z }
end

local function horiz_fwd(f)
    local n = math.sqrt(f[1] * f[1] + f[2] * f[2])
    if n < 1e-6 then return { 1.0, 0.0, 0.0 } end
    return { f[1] / n, f[2] / n, 0.0 }
end

local function getPlayer()
    return try("GetPlayer", function() return Game.GetPlayer() end)
end

local function getVehicle(player)
    -- VERIFIED: Game.GetMountedVehicle(player) used the same way in a CET mod
    -- (source: https://raw.githubusercontent.com/koryboc/CP2077-TPPCamToolkit/master/ThirdPersonVehicleCameraTool/init.lua).
    return try("GetMountedVehicle", function() return Game.GetMountedVehicle(player) end)
end

local function vehicleInfo(veh)
    local info = {}
    -- VERIFIED: entEntity:GetWorldPosition()/GetWorldForward() -> Vector4 (source:
    -- https://raw.githubusercontent.com/In-Question/MOD_Development_Reference/main/Definitions/Game_Definitions/classes/entEntity.lua)
    info.pos = try("veh.pos", function() return v3(veh:GetWorldPosition()) end)
    info.fwd = try("veh.fwd", function() return v3(veh:GetWorldForward()) end)
    -- VERIFIED exists, returns Float = vehicle blackboard SpeedValue
    -- (source: https://raw.githubusercontent.com/CDPR-Modding-Documentation/Cyberpunk-Scripts/main/scripts/core/gameplay/vehicles.script).
    -- Signed: game scripts wrap it in AbsF() (e.g. vehicleTransition.script in the same repo);
    -- the HUD converts it via a "vehicle_ui" curve, so it is a raw physical value.
    -- UNVERIFIED: unit m/s (only a third-party mod log claims m/s). Python cross-checks with "vel".
    info.speed = try("veh.speed", function() return veh:GetCurrentSpeed() end)
    -- VERIFIED: vehicleBaseObject:GetRecordID() -> TweakDBID
    -- (source: https://raw.githubusercontent.com/In-Question/MOD_Development_Reference/main/Definitions/Game_Definitions/classes/vehicleBaseObject.lua);
    -- TDBID.ToStringDEBUG(e:GetRecordID()) used the same way in a CET mod
    -- (source: github.com/dariulone/cyberpunk-vr-port mods/cet/CyberpunkVRPort_VRIK/init.lua).
    info.record = try("veh.record", function() return TDBID.ToStringDEBUG(veh:GetRecordID()) end) or ""
    -- FIXED: gameObject:GetDisplayName() returns a String, not a CName/LocKey
    -- (source: https://raw.githubusercontent.com/In-Question/MOD_Development_Reference/main/Definitions/Game_Definitions/classes/gameObject.lua),
    -- so it is used directly instead of Game.GetLocalizedTextByKey(...).
    info.name = try("veh.name", function() return tostring(veh:GetDisplayName() or "") end) or ""
    return info
end

-- Tracked map pin / quest objective position (best effort).
local function trackedMappin(player)
    if state.manual_goal then return state.manual_goal end
    -- FIXED: MappinSystem has no GetCustomMappinPosition (not in the native class dump:
    -- https://raw.githubusercontent.com/In-Question/MOD_Development_Reference/main/Definitions/Game_Definitions/classes/gamemappinsMappinSystem.lua).
    -- Player waypoint as read by the EasyTrainers CET mod
    -- (https://raw.githubusercontent.com/Avi6481/EasyTrainers/main/Features/Teleports/Markers.lua).
    -- UNVERIFIED: GetManuallyTrackedMappinID / GetMappin are not in the native dump, so they
    -- probably need the Codeware mod; without it this pcall just fails and we fall through.
    local p = try("mappin.custom", function()
        local ms = Game.GetMappinSystem()
        local pin = ms:GetMappin(ms:GetManuallyTrackedMappinID())
        if not pin or not pin:IsPlayerTracked() then return nil end
        local pos = pin:GetWorldPosition()
        if pos and (pos.x ~= 0 or pos.y ~= 0) then return v3(pos) end
        return nil
    end)
    if p then return p end
    -- FIXED/VERIFIED: tracked quest objective -> GetQuestMappinPositionsByObjective(objectiveHash)
    -- returns (Bool, Vector3[]) (source: gamemappinsMappinSystem.lua dump above); same pattern
    -- GetTrackedEntry -> GetEntryHash -> ByObjective in Markers.lua (EasyTrainers, URL above).
    -- GetQuestMappinPosition expects a *mappin* hash, not the journal entry hash. Nearest wins.
    p = try("mappin.quest", function()
        local jm = Game.GetJournalManager()
        local entry = jm:GetTrackedEntry()
        if not entry then return nil end
        local ms = Game.GetMappinSystem()
        local hash = jm:GetEntryHash(entry)
        local ok, positions = ms:GetQuestMappinPositionsByObjective(hash)
        if not ok or type(positions) ~= "table" then return nil end
        local pp = state.last_pos
        local best, bestd = nil, math.huge
        for _, q in ipairs(positions) do
            local d = pp and ((q.x - pp[1]) ^ 2 + (q.y - pp[2]) ^ 2) or 0
            if d < bestd then best, bestd = q, d end
        end
        if best then return v3(best) end
        return nil
    end)
    return p
end

-- 16-ray horizontal lidar. Ray 0 = forward, then counter-clockwise (left), like spec.lidar_angles().
local function lidar(origin, fwd, range, start)
    local sqs = Game.GetSpatialQueriesSystem()
    if not sqs then return nil end
    local yaw0 = math.atan2(fwd[2], fwd[1]) -- Lua 5.1/LuaJIT: math.atan2 exists in CET
    local out = {}
    local oz = origin[3] + config.lidar_height
    for i = 0, N_LIDAR - 1 do
        local a = yaw0 + i * (2.0 * math.pi / N_LIDAR)
        local dx, dy = math.cos(a), math.sin(a)
        local from = Vector4.new(origin[1] + dx * start, origin[2] + dy * start, oz, 1.0)
        local to = Vector4.new(origin[1] + dx * range, origin[2] + dy * range, oz, 1.0)
        local best = range
        for _, group in ipairs(config.lidar_groups) do
            -- VERIFIED: SyncRaycastByCollisionGroup(start, end, collisionGroup (CName|string),
            -- staticOnly, dynamicOnly) -> (Bool, physicsTraceResult) with .position
            -- (sources: https://raw.githubusercontent.com/WolvenKit/cet-examples/main/ai-components/TargetingHelper.lua,
            -- In-Question/MOD_Development_Reference classes/gameSpatialQueriesSystem.lua).
            local ok, hit, res = pcall(function()
                return sqs:SyncRaycastByCollisionGroup(from, to, CName.new(group), false, false)
            end)
            if ok and hit and res and res.position then
                local hp = res.position
                local d = math.sqrt((hp.x - origin[1]) ^ 2 + (hp.y - origin[2]) ^ 2)
                if d > 0.05 and d < best then best = d end
            elseif not ok then
                err("raycast", hit)
            end
        end
        out[i + 1] = best
    end
    return out
end

-- ---------------------------------------------------------------- sampling
local function sample(dt_since)
    local d = { frame = state.frame, t = state.t, valid = false }
    local player = getPlayer()
    if not player then d.reason = "no_player"; return d end
    local ppos = try("player.pos", function() return v3(player:GetWorldPosition()) end)
    local pfwd = try("player.fwd", function() return v3(player:GetWorldForward()) end)
    if not ppos or not pfwd then d.reason = "no_transform"; return d end

    local veh = getVehicle(player)
    local in_vehicle = veh ~= nil
    local vinfo = in_vehicle and vehicleInfo(veh) or nil
    if vinfo and (not vinfo.pos or not vinfo.fwd) then in_vehicle = false; vinfo = nil end

    local agent_pos = in_vehicle and vinfo.pos or ppos
    local agent_fwd = horiz_fwd(in_vehicle and vinfo.fwd or pfwd)
    if state.last_pos and dt_since > 1e-4 then
        state.vel = {
            (agent_pos[1] - state.last_pos[1]) / dt_since,
            (agent_pos[2] - state.last_pos[2]) / dt_since,
            (agent_pos[3] - state.last_pos[3]) / dt_since,
        }
    end
    state.last_pos = agent_pos

    d.valid = true
    d.player = { pos = ppos, fwd = pfwd, vel = state.vel }
    d.in_vehicle = in_vehicle
    if in_vehicle then
        vinfo.vel = state.vel
        d.vehicle = vinfo
    end
    d.mappin = trackedMappin(player)
    if config.lidar then
        local range = in_vehicle and config.lidar_range_car or config.lidar_range_foot
        local start = in_vehicle and config.lidar_start_car or config.lidar_start_foot
        d.lidar = try("lidar", lidar, agent_pos, agent_fwd, range, start)
        d.lidar_range = range
    end
    return d
end

-- VERIFIED: CET sandbox io.open(path, mode) resolves relative paths inside the mod's own dir
-- and allows write modes (source: https://raw.githubusercontent.com/maximegmd/CyberEngineTweaks/master/src/scripting/LuaSandbox.cpp).
local function writeFile(name, mode, text)
    local f = io.open(name, mode)
    if not f then err("io.open", name); return false end
    f:write(text)
    f:write("\n")
    f:close()
    return true
end

-- ---------------------------------------------------------------- events
-- VERIFIED event names onInit/onShutdown/onUpdate/onDraw/onOverlayOpen/onOverlayClose
-- (source: https://raw.githubusercontent.com/maximegmd/CyberEngineTweaks/master/src/scripting/ScriptContext.cpp).
registerForEvent("onInit", function()
    state.status = "ready"
    print("[cyberpath_telemetry] loaded, writing telemetry.json at " .. config.hz .. " Hz")
end)

registerForEvent("onOverlayOpen", function() state.overlay = true end)
registerForEvent("onOverlayClose", function() state.overlay = false end)

registerForEvent("onUpdate", function(dt)
    state.t = state.t + dt
    state.acc = state.acc + dt
    local period = 1.0 / config.hz
    if state.acc < period then return end
    local since = state.acc
    state.acc = 0.0
    state.frame = state.frame + 1
    local ok, d = pcall(sample, since)
    if not ok then
        err("sample", d)
        d = { frame = state.frame, t = state.t, valid = false, reason = "error" }
    end
    if not d.valid then state.last_pos = nil end
    state.status = d.valid and (d.in_vehicle and "driving" or "on foot") or ("invalid: " .. tostring(d.reason))
    local line = encode(d)
    state.last_json = line
    writeFile("telemetry.json", "w", line)
    if config.log then writeFile("telemetry_log.jsonl", "a", line) end
end)

registerForEvent("onDraw", function()
    if not (state.overlay or config.show_window) then return end
    if ImGui.Begin("CyberPath Telemetry") then
        ImGui.Text("status: " .. state.status .. "   frame: " .. tostring(state.frame))
        ImGui.Text("errors: " .. tostring(state.errors))
        if state.last_error ~= "" then ImGui.TextWrapped("last error: " .. state.last_error) end
        config.lidar = ImGui.Checkbox("lidar raycasts", config.lidar)
        config.log = ImGui.Checkbox("append telemetry_log.jsonl", config.log)
        if state.overlay then
            config.show_window = ImGui.Checkbox("show window outside CET overlay", config.show_window)
        end
        if ImGui.Button("set goal = current position") then
            local p = state.last_pos
            if p then state.manual_goal = { p[1], p[2], p[3] } end
        end
        ImGui.SameLine()
        if ImGui.Button("clear goal") then state.manual_goal = nil end
        if state.manual_goal then
            ImGui.Text(string.format("manual goal: %.1f %.1f", state.manual_goal[1], state.manual_goal[2]))
        end
    end
    ImGui.End()
end)

registerForEvent("onShutdown", function()
    writeFile("telemetry.json", "w", encode({ frame = state.frame, t = state.t, valid = false, reason = "shutdown" }))
end)
