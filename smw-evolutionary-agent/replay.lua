-- The replay consumes only validated controller masks, never executable policy text.
local trial = dofile("trial.lua")
local buttons = {"A","B","X","Y","Up","Down","Left","Right"}
local input = assert(io.open("replay.txt","r"))
local speed = tonumber(input:read("*l"))
client.speedmode(speed)
local out = assert(io.open("verified.csv","w"))
for masks in input:lines() do
    assert(savestate.load("DP1.state", true))
    assert(memory.readbyte(0x0100)==20 and memory.readbyte(0x13BF)==41)
    trial.reset()
    local best, prior, completed = 0, 0, false
    for frame=0,#masks/2 do
        local x,y = memory.read_s16_le(0x94),memory.read_s16_le(0x96)
        best = math.max(x,best)
        local clear = trial.observe()
        completed = completed or clear
        local timer = memory.readbyte(0x1493)
        if frame == #masks/2 then
            out:write(string.format("%d,%d,%d,%d,%d,%d,%s,%d,%d,%d\n",best,frame,x,y,
                memory.readbyte(0x0100),memory.readbyte(0x71),completed and "goal" or "timeout",
                memory.readbyte(0x13BF),prior,timer))
            out:flush()
        else
            prior = timer
            local value = tonumber(masks:sub(2*frame+1,2*frame+2),16)
            local ctrl = {}
            for _,button in ipairs(buttons) do
                ctrl["P1 "..button] = value % 2 == 1
                value = math.floor(value / 2)
            end
            joypad.set(ctrl)
            gui.drawText(4, 4, "Replay    X: "..x.."    frame: "..frame, 0xFFFFFFFF, 0xAA000000, 12)
            emu.frameadvance()
        end
    end
end
out:close()
input:close()
io.open("verified.done","w"):close()
while true do emu.frameadvance() end
