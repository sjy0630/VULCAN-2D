"""Offline P2 pilot design, trace intake and frozen-prediction evaluation (stdlib)."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from statistics import mean, median

MATRIX = "run,block,split,condition,step_x,gap_x,set_limit_x,width_x"
SAMPLES = ("run,point,device_id,session_id,source,t_s,phase,gate_V,command_V,"
           "terminal_V,current_A,set_limit_A,status")
PRED = "run,point,p15_abs_A,p50_abs_A,p85_abs_A"
REG = dict(device_id="", session_id="", protocol_id="", gate_V=1.3, step_V=None,
           set_peak_V=None, reset_peak_V=None, step_s=None, gap_s=None,
           set_limit_A=None, read_V=None, pulse_V=None, width_s=None,
           noise_dt_s=None, timing_rel_tol=None, voltage_tol_V=None,
           noise_low_A=None, noise_high_A=None)
RAMP = ("set_out", "set_back", "gap", "rst_out", "rst_back")
PULSE = ("pre", "pulse", "post")
NOISE = ("hold",)
MIN_HOLD = 1024


def plan(pulses=True):
    # One session per device. Every second block reverses its matched partner.
    levels = [
        ("ref", 1, 1, 1, ""), ("fast", .5, 1, 1, ""), ("slow", 2, 1, 1, ""),
        ("gap10", 1, 10, 1, ""), ("gap100", 1, 100, 1, ""),
        ("limit50", 1, 1, .5, ""), ("limit75", 1, 1, .75, ""),
        ("p_short", "", "", 1, .5), ("p_ref", "", "", 1, 1),
        ("p_long", "", "", 1, 2), ("noise_LRS", "", "", 1, ""),
        ("noise_HRS", "", "", 1, "")]
    rng = random.Random(20261216)
    rows = []
    for block in range(1, 7):
        if block % 2:
            rng.shuffle(levels)
        else:
            levels.reverse()
        for level in levels:
            if not pulses and level[4]:
                continue
            rows.append((len(rows)+1, block, "dev" if block <= 4 else "blind", *level))
    return rows


def write_templates(path, pulses=True):
    path.mkdir(parents=True, exist_ok=True)
    files = {"matrix.csv": (MATRIX, plan(pulses)), "samples.csv": (SAMPLES, []),
             "predictions.csv": (PRED, [])}
    for name in [*files, "register.json"]:
        if (path / name).exists():
            raise ValueError(f"refuse overwrite {path/name}")
    for name, (header, data) in files.items():
        with (path/name).open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(data)
    (path/"register.json").write_text(json.dumps(REG, indent=2)+"\n", encoding="utf-8")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    require(not isinstance(x, bool) and x is not None, f"missing number {x!r}")
    value = float(x)
    require(math.isfinite(value), f"non-finite value {x}")
    return value


def rows(path, header):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == header.split(","), f"wrong header {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"ragged row {reader.line_num}")
            yield row


def register(path, pulses):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(cfg, dict) and set(cfg) == set(REG), "wrong register keys")
    for key, value in cfg.items():
        if key.endswith("_id"):
            require(isinstance(value, str) and value.strip(), f"missing {key}")
        elif not pulses and key in ("pulse_V", "width_s") and value is None:
            continue
        elif key in ("noise_low_A", "noise_high_A") and value is None:
            continue
        else:
            cfg[key] = number(value)
            if key == "read_V":
                require(abs(cfg[key]) > .05, "read voltage outside scoring domain")
            elif key == "reset_peak_V":
                require(cfg[key] < 0, key)
            else:
                require(cfg[key] > 0, key)
    low, high = cfg["noise_low_A"], cfg["noise_high_A"]
    require((low is None and high is None) or
            (low is not None and high is not None and low < high), "noise thresholds")
    require(math.isfinite(cfg["step_s"]*2) and math.isfinite(cfg["gap_s"]*100)
            and math.isfinite((cfg["width_s"] or 0)*2), "timing bounds")
    require(cfg["timing_rel_tol"] < 1/3, "overlapping timing bands")
    require(cfg["voltage_tol_V"] < min(cfg["step_V"]/2, abs(cfg["read_V"])), "voltage_tol_V")
    return cfg


def noise_summary(data, cfg):
    """Raw signed current correlations and threshold-defined complete interior runs."""
    t = [s["t_s"] for s in data]
    x = [s["current_A"] for s in data]
    mu = mean(x)
    z = [v-mu for v in x]
    energy = sum(v*v for v in z)
    acf = {str(k): sum(a*b for a,b in zip(z, z[k:]))/energy if energy else None
           for k in (1, 2, 4, 8, 16, 32)}
    out = dict(n=len(x), dt_s=median(b-a for a,b in zip(t, t[1:])),
               mean_A=mu, sd_A=math.sqrt(energy/len(x)), acf=acf)
    lo, hi = cfg["noise_low_A"], cfg["noise_high_A"]
    # Single latent-state reference, not a prediction of the measured port ACF.
    out["latent_refresh_reference"] = {k: (1-.3468)**(int(k)*out["dt_s"]/.02) for k in acf}
    if lo is not None:
        transitions = []
        state = None
        for v, stamp in zip(x, t):
            new = "low" if abs(v) <= lo else "high" if abs(v) >= hi else state
            if state is not None and new != state:
                transitions.append((stamp, new))
            state = new
        out["n_transitions"] = len(transitions)
        out["interior_dwell_s"] = {s: [b[0]-a[0] for a,b in zip(transitions, transitions[1:])
                                      if a[1] == s] for s in ("low", "high")}
    return out


def diagnose(spec, data, cfg):
    run, _, split, cond, step, gap, _, width = spec
    prefix = f"run {run} "
    parts = [(name, list(group)) for name, group in itertools.groupby(data, lambda r:r["phase"])]
    expected = RAMP if step else PULSE if width else NOISE
    require(tuple(k for k,_ in parts) == expected, prefix + "wrong phases")
    parts = dict(parts)
    out = dict(run=run, condition=cond, split=split, n=len(data),
               limited=sum(r["status"]=="limited" for r in data),
               invalid=sum(r["status"] in ("range","invalid") for r in data))

    def control(row, target):
        require(math.isclose(row["command_V"], target, abs_tol=1e-8), prefix+"waveform")
        if row["status"] == "ok":
            require(abs(row["terminal_V"]-target) <= cfg["voltage_tol_V"], prefix+"voltage")

    def timing(elapsed, target):
        require(abs(elapsed-target) <= cfg["timing_rel_tol"]*target, prefix+"timing")

    if expected == RAMP:
        times = []
        for name in ("set_out", "set_back", "rst_out", "rst_back"):
            usable = [r for r in parts[name] if r["status"]=="ok" and abs(r["command_V"])>.05+1e-10]
            require(usable, prefix+"no usable points in "+name)
        for name, peak, sign in (("set",cfg["set_peak_V"],1),("rst",cfg["reset_peak_V"],-1)):
            outer, back = parts[name+"_out"], parts[name+"_back"]
            count = round(abs(peak)/cfg["step_V"])
            require(count > 0 and len(outer)==count and len(back)==count, prefix+"incomplete sweep")
            control(outer[-1], peak)
            for k,row in enumerate(outer + back, 1):
                control(row, sign*cfg["step_V"]*min(k, 2*count-k))
            for a,b in zip(outer+back, (outer+back)[1:]):
                times.append(b["t_s"]-a["t_s"])
                timing(times[-1], cfg["step_s"]*step)
        for row in parts["gap"]:
            control(row,0)
        elapsed = parts["rst_out"][0]["t_s"]-parts["set_back"][-1]["t_s"]
        timing(elapsed, cfg["gap_s"]*gap)
        out.update(step_s=median(times), gap_s=elapsed,
                   set_limited=sum(r["status"]=="limited" for r in parts["set_out"]))
        reads = [next((abs(r["current_A"]) for r in parts["rst_out"]
                       if r["status"]=="ok" and abs(r["command_V"]-v)<1e-8),None)
                 for v in (-.15,-.8)]
        out["reads_abs_A"] = reads
        out["drop_gt10"] = reads[0] > 10*reads[1] if None not in reads else None
    elif expected == PULSE:
        for row in data:
            control(row, cfg["pulse_V"] if row["phase"]=="pulse" else cfg["read_V"])
        elapsed = parts["post"][0]["t_s"]-parts["pulse"][0]["t_s"]
        timing(elapsed,cfg["width_s"]*width)
        out["width_s"] = elapsed
        for name in ("pre","post"):
            good = [abs(r["current_A"]) for r in parts[name] if r["status"]=="ok"]
            require(good, prefix+"missing pulse readout")
            out[name+"_abs_A"] = median(good)
    else:
        require(len(data)>=MIN_HOLD and not out["invalid"] and not out["limited"],
                prefix+"need continuous valid noise record")
        for row in data:
            control(row, cfg["read_V"])
        for a,b in zip(data,data[1:]):
            timing(b["t_s"]-a["t_s"], cfg["noise_dt_s"])
        out["noise"] = noise_summary(data,cfg)
    return out


def read_samples(path, cfg, source, specs):
    last_t = -math.inf
    last_run = 0
    for row in rows(path, SAMPLES):
        run = int(row["run"])
        require(1 <= run <= len(specs), "missing or unordered run")
        if run != last_run:
            require(run == last_run+1, "missing or unordered run")
            last_run = run
            point = 0
        point += 1
        where = f"run {run}, point {point} "
        require(int(row["point"]) == point, where+"point sequence")
        require(row["source"] == source and row["device_id"] == cfg["device_id"]
                and row["session_id"] == cfg["session_id"], where+"provenance")
        row.update(run=run,point=point)
        for field in ("t_s","gate_V","command_V","terminal_V","current_A","set_limit_A"):
            if field in ("terminal_V","current_A") and row[field]=="" and row["status"] in ("edge","invalid"):
                row[field] = None
            else:
                row[field] = number(row[field])
        require(row["t_s"] >= 0 and row["t_s"] > last_t, where+"timestamps")
        last_t = row["t_s"]
        require(math.isclose(row["gate_V"], cfg["gate_V"], abs_tol=1e-8), where+"gate")
        require(math.isclose(row["set_limit_A"], cfg["set_limit_A"]*specs[run-1][6],
                             rel_tol=1e-6), where+"limit")
        require(row["status"] in ("ok","limited","range","invalid") or
                (row["status"]=="edge" and row["phase"] in ("gap","pulse","post")), where+"status")
        yield row


def score_cycle(data, pred):
    metrics = {}
    for r in data:
        name = r["phase"]
        if r["status"]=="edge" or name in ("gap","pulse","pre") or abs(r["command_V"]) <= .05+1e-10:
            continue
        metrics.setdefault(name,[])
        key = (r["run"],r["point"])
        require(key in pred, f"missing prediction {key}")
        lo,mid,hi = pred.pop(key)
        if r["status"] != "ok":
            continue
        y = math.log10(max(1e-15, abs(r["current_A"])))
        metrics[name].append(((mid-y)**2, float(lo<=y<=hi),
                              hi-lo+(2/.30)*max(0, lo-y, y-hi)))
    out = {}
    for name, values in metrics.items():
        require(values, f"run {data[0]['run']} no scorable {name} samples")
        m,c,s = map(mean,zip(*values))
        out[name] = dict(n=len(values),rmse_dec=math.sqrt(m),coverage70=c,interval_score=s)
    require(out, "empty scoring domain")
    return out


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate(path, source="measured", predictions=None, raw=None, dev=False, pulses=True):
    cfg = register(path/"register.json", pulses)
    matrix = plan(pulses)
    actual = [tuple(row.values()) for row in rows(path/"matrix.csv", MATRIX)]
    require(actual == [tuple(map(str, r)) for r in matrix], "matrix differs from design")
    files = {"matrix":path/"matrix.csv", "register": path/"register.json","samples":path/"samples.csv"}
    if source=="measured":
        require(raw and raw.is_file() and raw.stat().st_size>0, "need original nonempty raw file/archive")
        require(not any(raw.samefile(p) for p in files.values()), "raw must be separate")
        files["raw"] = raw
    require(source in ("measured","synthetic"), "source")
    forecasts = {}
    if predictions is not None:
        files["predictions"] = predictions
        for r in rows(predictions,PRED):
            key = int(r["run"]),int(r["point"])
            a,b,c = [number(r[name]) for name in PRED.split(",")[2:]]
            require(0<=a<=b<=c and key not in forecasts, f"quantiles or duplicate {key}")
            forecasts[key] = [math.log10(max(1e-15,v)) for v in (a,b,c)]
    result = dict(source=source, device=cfg["device_id"], session=cfg["session_id"],
                  protocol=cfg["protocol_id"], stage="dev" if dev else "full",
                  sha256={k:digest(v) for k,v in files.items()}, runs=[])
    specs = [s for s in matrix if not dev or s[2]=="dev"]
    for run,group in itertools.groupby(read_samples(files["samples"],cfg,source,specs),lambda r:r["run"]):
        require(run<=len(specs),"blind rows in dev intake")
        data = list(group)
        row = diagnose(specs[run-1],data,cfg)
        if predictions is not None and row["split"] == ("dev" if dev else "blind"):
            row["scores"] = score_cycle(data, forecasts)
        result["runs"].append(row)
    require(len(result["runs"])==len(specs),f"expected {len(specs)} runs")
    require(not forecasts, "unexpected prediction keys")
    if predictions is not None:
        grouped = {}
        for r in result["runs"]:
            for phase,m in r.get("scores",{}).items():
                grouped.setdefault(r["condition"]+"/"+phase,[]).append(m)
        result["equal_run_means"] = {
            k:dict(n_runs=len(ms), **{name:mean(m[name] for m in ms)
                                      for name in ("rmse_dec","coverage70","interval_score")})
            for k,ms in grouped.items()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="mode")
    design = sub.add_parser("plan")
    design.add_argument("path", type=Path)
    design.add_argument("--no-pulses", action="store_true")
    task = sub.add_parser("check")
    task.add_argument("path",type=Path)
    task.add_argument("--predictions",type=Path)
    task.add_argument("--dev",action="store_true")
    task.add_argument("--no-pulses",action="store_true")
    source = task.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw",type=Path)
    source.add_argument("--synthetic",action="store_true")
    args = p.parse_args()
    try:
        if args.mode=="plan":
            write_templates(args.path, not args.no_pulses)
        else:
            result = evaluate(args.path,"synthetic" if args.synthetic else "measured",
                              args.predictions,args.raw,args.dev,not args.no_pulses)
            print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError, OSError, TypeError, csv.Error) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
