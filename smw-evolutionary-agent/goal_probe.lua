-- Controlled integration test only. Never include this assisted traversal in training.
local trial = dofile("trial.lua")
local read = memory.readbyte
client.speedmode(600)
assert(savestate.load("DP1.state", true))
trial.reset()
local f = assert(io.open("goal_probe.csv", "w"))
f:write("event,frame,x,y,mode,player,level,timer,goal\n")
local function log(event, frame, goal)
    f:write(event, ",", frame, ",", memory.read_s16_le(0x94), ",", memory.read_s16_le(0x96),
            ",", read(0x100), ",", read(0x71), ",", read(0x13BF), ",", read(0x1493),
            ",", tostring(goal), "\n")
    f:flush()
end
local first, confirmed
for frame=0,3200 do
    local goal = trial.observe()
    if frame == 0 then log("start", frame, goal) end
    if frame < 1594 then
        -- Move the player past hazards. Never write the timer, mode or level.
        memory.write_s16_le(0x94, 16 + frame*3)
        memory.write_s16_le(0x96, 295)
        memory.writebyte(0x1497, 8)
    elseif not first then
        if frame == 1594 then log("release", frame, goal) end
        joypad.set({["P1 Right"]=true})
    end
    if not first and read(0x1493) > 0 then
        assert(frame > 1602 and not goal)
        first = frame
        log("timer_on", frame, goal)
    elseif goal and not confirmed then
        assert(first and frame == first + 1)
        confirmed = true
        log("confirmed", frame, goal)
    elseif read(0x100) == 14 then
        assert(confirmed and not goal)
        log("overworld", frame, goal)
        break
    end
    emu.frameadvance()
end
f:close()
while true do emu.frameadvance() end
