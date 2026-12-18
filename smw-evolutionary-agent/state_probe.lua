-- Inspect the starting state without a progress timeout.
pcall(function() client.speedmode(600) end)
local out = assert(io.open("state_probe.csv", "w"))
out:write("action,frame,x,y,mode,player_state,translevel,message_flag\n")
for _, action in ipairs({"right", "confirm"}) do
    savestate.load("DP1.state")
    for frame = 0, 899 do
        if frame % 10 == 0 then
            out:write(string.format("%s,%d,%d,%d,%d,%d,%d,%d\n",
                action, frame, memory.read_s16_le(0x94), memory.read_s16_le(0x96),
                memory.readbyte(0x0100), memory.readbyte(0x71),
                memory.readbyte(0x13BF), memory.readbyte(0x1426)))
            out:flush()
        end
        joypad.set({["P1 Right"]=true, ["P1 Y"]=true,
                    ["P1 B"]=action=="confirm" and frame >= 300 and frame % 30 < 5})
        emu.frameadvance()
    end
end
out:close()
while true do emu.frameadvance() end
