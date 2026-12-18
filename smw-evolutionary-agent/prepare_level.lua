-- Cold boot, no previous save RAM. Mode 20 alone also admits the intro.
pcall(function() client.speedmode(600) end)
local mapFrame = nil
for frame = 0, 5000 do
    local mode = memory.readbyte(0x0100)
    local level = memory.readbyte(0x13BF)
    if mode == 14 and not mapFrame then mapFrame = frame end
    if mapFrame and mode == 20 and level == 41 and memory.readbyte(0x1426) == 0 then
        savestate.save("DP1.state")
        local marker = assert(io.open("level_ready.txt", "w"))
        marker:write("41")
        marker:close()
        break
    end
    if mapFrame then
        local elapsed = frame - mapFrame
        joypad.set({["P1 Left"]=elapsed < 320 and frame % 20 < 8,
                    ["P1 B"]=elapsed > 340 and elapsed % 30 < 5})
    else
        local press = frame % 30 < 5
        joypad.set({["P1 Start"]=press, ["P1 A"]=press, ["P1 B"]=press})
    end
    emu.frameadvance()
end
while true do emu.frameadvance() end
