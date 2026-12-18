-- SMW Yoshi's Island 1. Record applied inputs, never emulator memory or graphics.
local T = {}
local masks, previous, alive, level, timer, prior
local count, best, farthest, bestClear = 0, -math.huge, -1, -math.huge
local hex = {}
for n=0,255 do hex[n] = string.format("%02x", n) end
local buttons = {"A","B","X","Y","Up","Down","Left","Right"}

function T.reset()
    assert(memory.readbyte(0x1493) == 0, "State already has end-level timer")
    masks, previous, alive = {}, 0, true
end

function T.record(keys)
    local mask = 0
    for i, name in ipairs(buttons) do
        if keys["P1 "..name] then mask = mask + 2^(i-1) end
    end
    masks[#masks+1] = hex[mask]
end

function T.observe()
    local mode = memory.readbyte(0x0100)
    level = memory.readbyte(0x13BF)
    prior, timer = previous, memory.readbyte(0x1493)
    if mode ~= 20 or level ~= 41 or memory.readbyte(0x71) == 9 then alive = false end
    previous = timer
    -- Require two consecutive active samples after an initially clear timer.
    return alive and timer > 0 and prior > 0, alive and timer > 0
end

local function checkpoint(agent, algo, frames)
    assert(#masks == frames, "Input count mismatch")
    local f = assert(io.open("champion_"..count..".txt","w"))
    f:write(table.concat(masks),"\n")
    if algo == "gp" then
        for b=1,8 do f:write(nodeToString(agent.trees[b]),"\n") end
    else
        f:write(agent.maxneuron,"\n")
        for _,g in ipairs(agent.genes) do
            f:write(string.format("%d %d %.17g %d %d\n",
                g.into,g.out,g.weight,g.innovation,g.enabled and 1 or 0))
        end
    end
    f:close()
end

function T.finish(algo, agent, gen, score, x, frames, jumps, clear)
    count = count + 1
    if SMWArchive and (score > best or x > farthest or (clear and score > bestClear)) then
        checkpoint(agent, algo, frames)
    end
    best, farthest = math.max(score,best), math.max(x,farthest)
    if clear then bestClear = math.max(score,bestClear) end
    local f = assert(io.open("smw_events.csv","a"))
    f:write(string.format("%d,%d,%.1f,%d,%d,%d,%d,%d,%d,%d,%s,%d,%d,%d\n",
        os.time(),gen,score,x,frames,marioX,marioY,jumps,memory.readbyte(0x0100),
        memory.readbyte(0x71),clear and "goal" or "timeout",level,prior,timer))
    f:close()
end
return T
