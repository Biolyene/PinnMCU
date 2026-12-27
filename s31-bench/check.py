"""Offline verification of S31 board runs. Standard library only."""
import csv, hashlib, json, math, re, struct, sys
from pathlib import Path

CASES = {"A":(1,7,2500),"B":(2,19,2000),"C":(1,11,3000)}
def require(condition, what):
    if not condition:
        raise ValueError(what)

def f32(v):
    return struct.unpack("<f",struct.pack("<f",v))[0]

def initialize(width, seed):
    # Independent reconstruction of Xavier weights and 32-bit RNG.
    blob = bytearray(struct.pack("<4sHHHBB",b"PIN1",width,12,1,2,0))
    for fan_in,fan_out in [(width,12),(12,12),(12,1)]:
        bound=f32(math.sqrt(f32(6/(fan_in+fan_out))))
        for _ in range(fan_out):
            blob.extend(bytes(4))
            for _ in range(fan_in):
                seed ^= (seed<<13)&0xffffffff
                seed ^= seed>>17
                seed ^= (seed<<5)&0xffffffff
                blob.extend(struct.pack("<f",((seed>>8)/8388608-1)*bound))
    return bytes(blob)

def decode(msg, phase):
    match=re.fullmatch("PIN1 "+phase+r" ([a-f0-9]+) fnv=([a-f0-9]{8})",msg)
    require(match,phase+" framing")
    blob=bytes.fromhex(match[1])
    h=2166136261
    for b in blob:
        h=((h^b)*16777619)&0xffffffff
    require(h==int(match[2],16),phase+" checksum")
    return blob

def weights(blob):
    w=struct.unpack_from("<%df"%((len(blob)-12)//4),blob,12)
    require(all(map(math.isfinite,w)),"nonfinite weights")
    return w

def predict(w,x):
    params=iter(w)
    for size in [12,12,1]:
        x=[next(params)+sum(next(params)*v for v in x) for _ in range(size)]
        if size!=1:
            x=list(map(math.tanh,x))
    return x[0]

def exact(case,x):
    if case=="B":
        return math.exp(-.1*math.pi**2*x[1])*math.sin(math.pi*x[0])
    t=x[0]
    z=.25 if case=="A" else .3
    wd=2*math.sqrt(1-z*z)
    return math.exp(-2*z*t)*(math.cos(wd*t)+2*z/wd*math.sin(wd*t))

def grid(case,midpoints):
    if case=="B":
        if midpoints:
            return [((i+.5)/40,(j+.5)/80) for i in range(40) for j in range(40)]
        return [(i/10,j/20) for i in range(11) for j in range(11)]
    if midpoints:
        return [((i+.5)/200,) for i in range(400)]
    return [(i/25,) for i in range(51)]

def score(case,w,midpoints):
    err=[abs(predict(w,x)-exact(case,x)) for x in grid(case,midpoints)]
    return math.sqrt(sum(v*v for v in err)/len(err)),max(err)

def parse_run(folder,mode):
    def load(suffix):
        return (folder/(mode+"."+suffix)).read_text("ascii")
    info=json.loads(load("json"))
    elf=json.loads(load("elf.json"))
    require(info["completed"]==3 and info["chip_id"]==32 and info["matched_mac"] and
            info["matched_adapter"] and info["rom"] and info["chip"]=="ESP32-S31","device/completion")
    require(info["sha256"]==elf["sha256"] and info["target"]==elf["target"]==
            "riscv32ima"+("f" if mode=="hard" else "")+"c-unknown-none-elf" and
            (elf["basic_fp_ops"]>0 if mode=="hard" else not elf["fp_mnemonics"]),"wrong ELF evidence")
    messages=load("uart").splitlines()
    times=list(map(float,load("time").splitlines()))
    require(len(messages)==len(times) and times==sorted(times) and abs(info["wall_s"]-times[-1])<1e-5,"timestamps")
    require(any(s.startswith("ISA="+info["target"]+" ") for s in messages),"target banner")
    clocks=[tuple(map(int,m.groups())) for s in messages if (m:=re.fullmatch(r"CLOCK rom_mhz=(\d+) ticks_10ms=(\d+)",s))]
    mhz=clocks[0][0]
    require(len(clocks)==2 and all(m==mhz and abs(t-m*10000)<2000 for m,t in clocks),"clock")
    require([s[:7] for s in messages if s.startswith("[EXP-")]==["[EXP-A]","[EXP-B]","[EXP-C]"],"order")
    done=re.fullmatch(r"=== ALL_DONE total_cycles=(\d+) ===",messages[-1])
    require(done and abs(int(done[1])/mhz/1e6-times[-1])<.5,"ALL_DONE or elapsed time")
    results={}
    for case,(width,seed,n) in CASES.items():
        start=messages.index("BEGIN steps="+str(n))
        end=next(i for i in range(start,len(messages)) if messages[i].startswith("END steps="))
        init=decode(messages[start-1],"init")
        final=decode(messages[end+1],"final")
        require(init==initialize(width,seed) and init[:12]==final[:12] and len(init)==len(final),case+" initialization/header")
        w0,w=weights(init),weights(final)
        changed=sum(a!=b for a,b in zip(w0,w))
        require(changed>0,"no training")
        expected=sorted({0,1,2,10,n-1,*range(0,n,100)})
        history=[]
        for i in range(start+1,end):
            row=dict(pair.split("=") for pair in messages[i].split())
            history.append({k:int(v) if k in ["step","cycles"] else float(v) for k,v in row.items()})
            r=history[-1]
            require(all(map(math.isfinite,r.values())) and r["loss"]>=0 and
                    math.isclose(r["data"]+r["pde"],r["loss"],rel_tol=.00012),"loss")
        require([r["step"] for r in history]==expected and all(a["cycles"]<b["cycles"] for a,b in zip(history,history[1:])),"checkpoints")
        cycles=history[-1]["cycles"]
        require(messages[end]==f"END steps={n} cycles={cycles}","cycle total")
        sec=cycles/mhz/1e6
        wall=times[end]-times[start]
        require(abs(wall-sec)<2,"training vs host time")
        board=messages[end+2]
        rmse,maximum=score(case,w,False)
        mid,midmax=score(case,w,True)
        if case=="C":
            require(board==f'DONE omega0={history[-1]["omega0"]:.4f} (true 2.0000) zeta={history[-1]["zeta"]:.4f} (true 0.3000)',"inverse")
        else:
            m=re.fullmatch(r"DONE RMSE=(\S+) max=(\S+)",board)
            require(m and abs(float(m[1])-rmse)<2e-6 and abs(float(m[2])-maximum)<2e-6,"board RMSE")
        results[case]=dict(steps=n,cycles=cycles,cycles_per_step=cycles/n,train_s=sec,wall_s=wall,
             first=history[0]["loss"],last=history[-1]["loss"],board=board,changed=changed,parameters=len(w),
             initial_sha256=hashlib.sha256(init).hexdigest(),final_sha256=hashlib.sha256(final).hexdigest(),
             check_rmse=rmse,check_max=maximum,midpoint_rmse=mid,midpoint_max=midmax,history=history)
        for phase,blob in [("init",init),("final",final)]:
            (folder/f"{mode}-{case}-{phase}.pinn").write_bytes(blob)
    return dict(mhz=mhz,clock_checks=clocks,wall_s=times[-1],suite_cycles=int(done[1]),cases=results)

def main(folder):
    hard,soft=[parse_run(folder,m) for m in ("hard","soft")]
    require(soft["mhz"]==hard["mhz"],"frequency mismatch")
    comparison={}
    for k in CASES:
        a,b=soft["cases"][k],hard["cases"][k]
        require(a["initial_sha256"]==b["initial_sha256"],"different seeds")
        comparison[k]=dict(speedup=a["cycles"]/b["cycles"],same_weights=a["final_sha256"]==b["final_sha256"],
            same_checkpoints=all(dict(x,cycles=0)==dict(y,cycles=0) for x,y in zip(a["history"],b["history"])))
        ref=folder/f"host-{k}.pinn"
        if ref.exists():
            board=weights((folder/f"hard-{k}-final.pinn").read_bytes())
            host=weights(ref.read_bytes())
            require(len(board)==len(host),"host parameters")
            comparison[k].update(host_same=host==board,host_max_abs_delta=max(abs(x-y) for x,y in zip(host,board)))
    comparison["weighted_speedup"]=sum(c["cycles"] for c in soft["cases"].values())/sum(c["cycles"] for c in hard["cases"].values())
    report=dict(hard=hard,soft=soft,comparison=comparison)
    (folder/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (folder/"curves.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames="mode case step cycles loss data pde omega0 zeta".split())
        writer.writeheader()
        for mode in ("hard","soft"):
            for k,c in report[mode]["cases"].items():
                writer.writerows(dict(r,mode=mode,case=k) for r in c["history"])
    print(json.dumps(comparison,indent=2))

if __name__=="__main__":
    main(Path(sys.argv[1]))
