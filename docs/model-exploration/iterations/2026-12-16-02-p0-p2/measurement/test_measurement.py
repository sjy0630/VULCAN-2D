"""Synthetic fixtures only. This test suite does not use an instrument."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import measurement as m


def fixture(path, dev=False, pulses=True):
    m.write_templates(path, pulses)
    cfg = dict(m.REG, device_id="fake", session_id="test", protocol_id="fixture",
               step_V=.05, set_peak_V=.15, reset_peak_V=-.8, step_s=.02,
               gap_s=.03, read_V=.1, set_limit_A=.001, noise_dt_s=.001,
               timing_rel_tol=.05, voltage_tol_V=.001, noise_low_A=1.1e-9,
               noise_high_A=3e-9)
    if pulses:
        cfg.update(pulse_V=.2,width_s=.005)
    (path/"register.json").write_text(json.dumps(cfg))
    with (path/"samples.csv").open("a", newline="") as a, (path/"predictions.csv").open("a", newline="") as b:
        obs,pred = csv.writer(a),csv.writer(b)
        t = 0.0

        def emit(name,v,dt,status="ok",i=1e-9):
            nonlocal n,t
            t += dt
            n += 1
            obs.writerow([run,n,"fake","test","synthetic",t,name,1.3,v,v,i,.001*limit,status])
            if (split=="dev")==dev and name not in ("pre","pulse","gap") and status!="edge" and abs(v)>.05000001:
                pred.writerow([run,n,abs(i)/2,abs(i),abs(i)*2])

        for run,_,split,cond,step,gap,limit,width in m.plan(pulses):
            if dev and split=="blind":
                break
            n = 0
            if step:
                emit("set_out",.05,.02*step)
                emit("set_out",.1,.02*step)
                emit("set_out",.15,.02*step,"limited")
                emit("set_back",.1,.02*step)
                emit("set_back",.05,.02*step)
                emit("set_back",0,.02*step)
                emit("gap",0,.015*gap,"edge")
                for k in range(1,17):
                    emit("rst_out",-k*.05,.015*gap if k==1 else .02*step,i=-2e-8 if k==3 else -1e-9)
                for k in reversed(range(16)):
                    emit("rst_back",-k*.05,.02*step)
            elif width:
                emit("pre",.1,.01)
                emit("pulse",.2,.01,"edge")
                emit("post",.1,.005*width,"edge")
                emit("post",.1,.001,i=1e-8)
            else:
                for k in range(m.MIN_HOLD):
                    emit("hold",.1,.001,i=1e-9 if (k//4)%2 else 4e-9)


class TestMeasurement(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)
        self.pred = self.path/"predictions.csv"

    def mutate(self, name, change):
        path = self.path/name
        with path.open() as f:
            rows = list(csv.reader(f))
        change(rows)
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(rows)

    def test_design(self):
        for pulses,n in [(True,12),(False,9)]:
            rows = m.plan(pulses)
            self.assertEqual(len(rows),6*n)
            for k in (0,2,4):
                a = [r[3:] for r in rows[k*n:(k+1)*n]]
                b = [r[3:] for r in rows[(k+1)*n:(k+2)*n]]
                self.assertEqual(a,b[::-1])
                self.assertEqual(len(set(a)),n)
        m.write_templates(self.path)
        with self.assertRaisesRegex(ValueError,"overwrite"):
            m.write_templates(self.path)

    def test_full(self):
        fixture(self.path)
        report = m.evaluate(self.path,"synthetic",self.pred)
        self.assertEqual(report["source"],"synthetic")
        self.assertEqual(sum("scores" in r for r in report["runs"]),24)
        self.assertTrue(report["runs"][0]["drop_gt10"])
        self.assertEqual(report["runs"][0]["limited"],1)
        row = report["equal_run_means"]["ref/rst_out"]
        self.assertEqual((row["rmse_dec"],row["coverage70"],row["n_runs"]),(0,1,2))
        self.assertAlmostEqual(row["interval_score"],.6020599913)
        noise = next(r["noise"] for r in report["runs"] if "noise" in r)
        self.assertEqual(noise["n_transitions"],255)
        self.assertAlmostEqual(noise["interior_dwell_s"]["low"][0],.004)
        self.assertAlmostEqual(noise["acf"]["4"],-(1020/1024))
        with self.assertRaisesRegex(ValueError,"unordered run|blind rows"):
            m.evaluate(self.path,"synthetic",dev=True)

    def test_dev_without_pulses(self):
        fixture(self.path,dev=True,pulses=False)
        report = m.evaluate(self.path,"synthetic",self.pred,dev=True,pulses=False)
        self.assertEqual(len(report["runs"]),36)
        with self.assertRaisesRegex(ValueError,"expected 54"):
            m.evaluate(self.path,"synthetic",pulses=False)
        with self.assertRaises(ValueError):
            m.evaluate(self.path,"synthetic",dev=True)

    def test_provenance(self):
        fixture(self.path)
        with self.assertRaisesRegex(ValueError,"raw"):
            m.evaluate(self.path)
        raw = self.path/"raw"
        raw.write_text("synthetic")
        with self.assertRaisesRegex(ValueError,"provenance"):
            m.evaluate(self.path,raw=raw)
        self.mutate("matrix.csv",lambda r:r[1].__setitem__(2,"blind"))
        with self.assertRaisesRegex(ValueError,"matrix"):
            m.evaluate(self.path,"synthetic")

    def test_trace_validation(self):
        fixture(self.path)
        sample = self.path/"samples.csv"
        old = sample.read_bytes()
        for col,value in [(0,"0"),(1,"2"),(2,"other"),(5,"NaN"),(5,"3"),(6,"hold"),
                          (7,".9"),(8,".2"),(9,".3"),(10,"inf"),(11,"1"),(12,"unknown")]:
            with self.subTest(col=col,value=value):
                sample.write_bytes(old)
                self.mutate(sample.name,lambda r:r[1].__setitem__(col,value))
                with self.assertRaises(ValueError):
                    m.evaluate(self.path,"synthetic")
        sample.write_bytes(old)
        self.mutate(sample.name,lambda r:r[2].__setitem__(5,".035"))
        with self.assertRaisesRegex(ValueError,"timing"):
            m.evaluate(self.path,"synthetic")

    def test_prediction_validation(self):
        fixture(self.path)
        old = self.pred.read_bytes()
        for change in (lambda r:r.pop(),lambda r:r.append(r[1]),lambda r:r[1].__setitem__(2,"1.0"),
                       lambda r:r[1].__setitem__(2,"-1.0"), lambda r:r[1].__setitem__(3,"nan"),
                       lambda r:r.append(["1","1","0","0","0"])):
            self.pred.write_bytes(old)
            self.mutate(self.pred.name,change)
            with self.assertRaises(ValueError):
                m.evaluate(self.path,"synthetic",self.pred)


if __name__=="__main__":
    unittest.main()
