"""Inspect both local builds before a RAM run. No device access."""
from collections import Counter
from pathlib import Path
import hashlib, json, os, re, subprocess, sys
from run_ram import HERE, TARGETS, verify_elf

def inspect(mode, out):
    elf = Path("target") / TARGETS[mode] / "release" / "s31-bench"
    data = (HERE/elf).read_bytes()
    verify_elf(data,mode)
    def command(tool,*args):
        return subprocess.check_output(["riscv32-esp-elf-"+tool,*args,str(elf)],cwd=HERE,text=True)
    headers = command("readelf","-hlA")
    dump = command("objdump","-d","-M","numeric,no-aliases")
    instructions = re.findall(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\S+)", dump,re.M)
    fp = Counter(op for op in instructions if re.match(r'^(?:c\.)?f(?!ence)',op))
    ops = sum(fp[k] for k in ("fadd.s","fsub.s","fmul.s","fdiv.s"))
    if not instructions or (mode=="hard" and (not ops or "single-float ABI" not in headers)) or (
        mode=="soft" and (fp or "soft-float ABI" not in headers or "__mulsf3" not in dump)):
        raise RuntimeError("float codegen check failed")
    digest = hashlib.sha256(data).hexdigest()
    result = dict(target=TARGETS[mode],sha256=digest,fp_mnemonics=dict(fp),basic_fp_ops=ops,
                  soft_symbols=sorted(set(re.findall(r'__(?:add|mul|sub|div)sf3',dump))))
    print(json.dumps(result))
    out.mkdir(exist_ok=True, parents=True)
    (out/(mode+".elf.json")).write_text(json.dumps(result,indent=2))
    (out/(mode+".readelf.txt")).write_text(headers)
    (out/(mode+".disasm.txt")).write_text(dump)

if __name__=="__main__":
    for key in TARGETS:
        inspect(key,Path(sys.argv[1]))
