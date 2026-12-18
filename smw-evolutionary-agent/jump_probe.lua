-- Diagnostic only. Hold a direction + Y, vary onset of a 20-frame B press.
pcall(function() client.speedmode(600) end)
local out = assert(io.open("jump_probe.csv", "w"))
out:write("direction,jump_start,timeout_constant,frames,rightmost,raw_score,mode,player_state,end_x,end_y,min_y,translevel,stop\n")
for _, direction in ipairs({"Left", "Right"}) do
for _, start in ipairs({-1, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75}) do
    for _, limit in ipairs({20, 60}) do
        savestate.load("DP1.state")
        local best, left, minY = 0, limit, 32767
        for frame = 0, 300 do
            local x = memory.read_s16_le(0x94)
            local y = memory.read_s16_le(0x96)
            minY = math.min(minY, y)
            if x > best then best, left = x, limit end
            left = left - 1
            local expired = left + frame / 4 <= 0
            if expired or frame == 300 then
                out:write(string.format("%s,%d,%d,%d,%d,%.1f,%d,%d,%d,%d,%d,%d,%s\n",
                    direction, start, limit, frame, best, best - frame / 2, memory.readbyte(0x0100),
                    memory.readbyte(0x71), x, y, minY, memory.readbyte(0x13BF), expired and "timeout" or "cap"))
                out:flush()
                break
            end
            joypad.set({["P1 "..direction]=true, ["P1 Y"]=true,
                        ["P1 B"]=start >= 0 and frame >= start and frame < start + 20})
            emu.frameadvance()
        end
    end
end
end
out:close()
while true do emu.frameadvance() end
