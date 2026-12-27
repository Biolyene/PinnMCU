"""Local, offline benchmark driver. Without --port there is no device access."""
import argparse
import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def call(cmd, cwd, log=None):
    print(">",subprocess.list2cmdline(cmd),flush=True)
    if log:
        with log.open("w",encoding="utf-8") as f:
            process=subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
        print(log.read_text(encoding="utf-8",errors="replace"))
        process.check_returncode()
    else:
        subprocess.run(cmd,cwd=cwd,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--port",help="Run ONLY the expected S31 on this Windows COM port, via SRAM")
    p.add_argument("--out",type=Path,default=ROOT/"runs"/datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if not shutil.which("riscv32-esp-elf-objdump"):
        tools=sorted(Path("C:/Espressif/tools/riscv32-esp-elf").glob("*/riscv32-esp-elf/bin/riscv32-esp-elf-objdump.exe"))
        if not tools:
            raise SystemExit("Please put Espressif RISC-V binutils on PATH")
        os.environ["PATH"]=str(tools[-1].parent)+os.pathsep+os.environ["PATH"]
    for var in ("RUSTFLAGS","CARGO_ENCODED_RUSTFLAGS","CARGO_TARGET_DIR"):
        os.environ.pop(var,None)
    from run_ram import TARGETS,run
    from check import main as verify
    from audit_elf import inspect
    host=["--locked","--offline","--target","x86_64-pc-windows-gnu"]
    call(["cargo","test","--workspace",*host],ROOT,out/"host-test.log")
    for key,example in zip("ABC",("oscillator","heat1d","inverse_oscillator")):
        os.environ["PINN_HOST_MODEL"]="1"
        call(["cargo","run","--profile","fast","--example",example,*host],ROOT,out/("host-"+example+".log"))
        lines=(out/("host-"+example+".log")).read_text(encoding="utf-8").splitlines()
        model,=[s.split()[1] for s in lines if s.startswith("HOST_PIN1 ")]
        (out/("host-"+key+".pinn")).write_bytes(bytes.fromhex(model))
    del os.environ["PINN_HOST_MODEL"]
    for mode,target in TARGETS.items():
        call(["cargo","build","--release","--locked","--offline","--target",target],HERE)
        inspect(mode,out)
    call([sys.executable,"test_loader.py","-v"],HERE,out/"loader-tests.log")
    if a.port:
        for mode in ("hard","soft"):
            run(a.port,out,mode)
        verify(out)
    else:
        print("Host verification and builds completed. No device opened.")
    print(out)

if __name__=="__main__":
    main()
