"""Load only locally built S31 PT_LOADs into SRAM. Never use a flash stub."""
import sys, os, hashlib, re, time, struct, json
from pathlib import Path
from serial.tools.list_ports import comports
import esptool

HERE = Path(__file__).resolve().parent
TARGETS = {"soft":"riscv32imac-unknown-none-elf", "hard":"riscv32imafc-unknown-none-elf"}

def verify_elf(data, mode):
    if (data[:6] != b"\x7fELF\x01\x01" or struct.unpack_from("<HH",data,16)!=(2,243)
        or struct.unpack_from("<I",data,36)[0] != {"soft":1,"hard":3}[mode]
        or TARGETS[mode].encode() not in data):
        raise ValueError("wrong ELF type, ABI or target")
    entry, off = struct.unpack_from("<II",data,24)
    size, count = struct.unpack_from("<HH",data,42)
    segments = []
    floor = 0x2f004000
    if size!=32 or entry!=floor:
        raise ValueError("entry/header mismatch")
    for k in range(count):
        kind,pos,addr,phys,n,m,flags,_ = struct.unpack_from("<8I",data,off+k*size)
        if kind!=1:
            continue
        end = addr + ((m+3)&~3)
        if (addr!=phys or addr%4 or addr<floor or end>0x2f040000-32768 or
                m<n or pos+n>len(data) or (not segments and (addr!=entry or not flags&1 or not n))):
            raise ValueError("invalid SRAM segment/stack")
        floor = end
        if n:
            segments.append((addr,data[pos:pos+n]+bytes((-n)%4)))
    if not segments:
        raise ValueError("no code")
    return entry,segments

def run(port, out, mode):
    data = (HERE/"target"/TARGETS[mode]/"release"/"s31-bench").read_bytes()
    entry, segments = verify_elf(data,mode)
    info = dict(target=TARGETS[mode],sha256=hashlib.sha256(data).hexdigest(),
                entry=hex(entry),segments=[(hex(a),len(b)) for a,b in segments],
                esptool=esptool.__version__,baud=115200)
    serial = os.environ['S31_SERIAL'].strip()
    mac = os.environ['S31_MAC'].lower().strip()
    if not serial or not re.fullmatch(r'(?:[0-9a-f]{2}:){5}[0-9a-f]{2}',mac):
        raise ValueError("supply the expected adapter serial and board MAC")
    if [p.device for p in comports() if (p.vid,p.pid,p.serial_number)==(0x1a86,0x55d3,serial)] != [port]:
        raise RuntimeError("missing or wrong CH343")
    out.mkdir(parents=True,exist_ok=True)
    meta = out/(mode+".json")
    if any((out/(mode+ext)).exists() for ext in (".uart",".time",".json")):
        raise FileExistsError("choose an empty run directory")
    print(info)
    with esptool.detect_chip(port,baud=115200,connect_attempts=3) as esp:
        if esp.IS_STUB or esp.CHIP_NAME!="ESP32-S31" or esp.get_security_info()["chip_id"]!=32:
            raise RuntimeError("wrong chip/ROM")
        board = struct.pack(">HI",esp.read_reg(0x20715054)&65535,esp.read_reg(0x20715050)).hex(":")
        if board!=mac:
            raise RuntimeError("unexpected board")
        info.update(chip=esp.CHIP_NAME,chip_id=32,matched_mac=True,matched_adapter=True,rom=True)
        print("S31 ROM, ID 32, board and adapter match. SRAM only.")
        for a,b in segments:
            esp.mem_begin(len(b),(len(b)+4095)//4096,4096,a)
            for i in range(0,len(b),4096):
                esp.mem_block(b[i:i+4096],i//4096)
        with (out/(mode+".uart")).open("xb",buffering=0) as raw, (out/(mode+".time")).open("x",buffering=1) as times:
            meta.write_text(json.dumps(info,indent=2))
            start=time.perf_counter()
            esp.mem_finish(entry)
            ser=esp._port
            ser.timeout=0.5
            line=b""
            done=0
            while time.perf_counter()-start<43200:
                chunk=ser.read_until(b"\n",4096)
                if not chunk:
                    continue
                elapsed=time.perf_counter()-start
                raw.write(chunk)
                line+=chunk
                if not line.endswith(b"\n"):
                    continue
                msg=line.decode("ascii","replace").strip()
                line=b""
                print(f"{elapsed:.6f}",file=times)
                print(f"{elapsed:.3f}",msg[:112])
                if "PANIC" in msg:
                    raise RuntimeError(msg)
                if msg.startswith("DONE "):
                    done+=1
                if re.fullmatch(r"=== ALL_DONE total_cycles=\d+ ===",msg):
                    if done!=3:
                        raise RuntimeError("missing experiment")
                    info.update(wall_s=elapsed,completed=done)
                    meta.write_text(json.dumps(info,indent=2))
                    return
            raise TimeoutError("no ALL_DONE, no reset requested")

if __name__=="__main__":
    port,folder,*modes=sys.argv[1:]
    for mode in (modes or ["hard","soft"]):
        run(port,Path(folder),mode)
