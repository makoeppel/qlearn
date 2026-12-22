"""Write the job lists of the pilot (this machine) or the full study (a cluster).

Experiment A, cross-family vs single-family search (NSGA-II, same trial budget for every family set):
    tasks x {all, native, conifer, hgq2} in the qlearn+HGQ2+conifer environment, and {qkeras} in the
    qkeras-v3 environment ("all" there means every family of the qlh environment).
Experiment B, search methods on the joint space ("all"; networks only for image tasks):
    tasks x {random, nsga2, motpe, sha}; nsga2 runs are shared with experiment A.

Experiment C, search for a Cologne Chip GateMate FPGA with open-source tools only (``--cost gatemate``: every
candidate is synthesized with Yosys for GateMate, HGQ2 / qkeras-v3 / linear models through da4ml):
    tasks x {all, native, conifer, hgq2, qkeras} with NSGA-II; presets gatemate_pilot and gatemate.

Usage: python make_jobs.py pilot > jobs_pilot.txt     |     python make_jobs.py full > jobs_full.txt
       python make_jobs.py gatemate > jobs_gatemate.txt
       python make_jobs.py full --tasks jet,collide_HH_4b > jobs_hep.txt   (a subset of tasks)
"""

import sys

PRESETS = {
    "pilot": dict(
        tasks_a=["jet", "pima", "wine_quality", "breast_cancer", "abalone"],
        tasks_b=["jet", "wine_quality", "abalone", "digits"],
        seeds=[0, 1, 2],
        trials=60,
        extra="--nn-epochs 20 --qat-epochs 30 --trial-timeout 300 --tree-max-train 30000",
    ),
    "full": dict(
        tasks_a=[
            "jet", "collide_HH_4b", "pima", "sonar", "ionosphere", "wine_quality", "breast_cancer", "wine", "abalone",
            "diabetes",
        ],  # fmt: skip
        tasks_b=["jet", "collide_HH_4b", "wine_quality", "abalone", "digits", "fashion14"],
        seeds=list(range(10)),
        trials=300,
        extra="--nn-epochs 60 --qat-epochs 100 --trial-timeout 1800",
    ),
    # experiment B on the tabular tasks that the full preset searches with NSGA-II only
    "methods_tabular": dict(
        tasks_a=["pima", "sonar", "ionosphere", "wine", "breast_cancer", "diabetes"],
        tasks_b=[],
        seeds=list(range(10)),
        trials=300,
        extra="--nn-epochs 60 --qat-epochs 100 --trial-timeout 1800",
        only_methods=["motpe", "random", "sha"],
    ),
    "gatemate_pilot": dict(
        tasks_a=["jet", "wine_quality", "breast_cancer", "abalone"],
        tasks_b=[],
        seeds=[0, 1, 2],
        trials=60,
        extra="--cost gatemate --nn-epochs 20 --qat-epochs 30 --trial-timeout 900 --tree-max-train 30000",
    ),
    "gatemate": dict(
        tasks_a=["jet", "collide_HH_4b", "pima", "wine_quality", "breast_cancer", "abalone"],
        tasks_b=[],
        seeds=list(range(5)),
        trials=150,
        extra="--cost gatemate --nn-epochs 60 --qat-epochs 100 --trial-timeout 1800 --tree-max-train 30000",
    ),
}
IMAGE = {"digits", "fashion14"}


def jobs(p):
    out = []
    if "only_methods" in p:  # joint search with the given methods only
        out = [("qlh", t, "all", m, s) for s in p["seeds"] for t in p["tasks_a"] for m in p["only_methods"]]
        return [f"{e} --task {t} --families {fs} --method {m} --seed {s} --trials {p['trials']} {p['extra']}"
                for e, t, fs, m, s in out]  # fmt: skip
    for s in p["seeds"]:
        for t in p["tasks_a"]:
            for fs in ["all", "native", "conifer", "hgq2"]:
                out.append(("qlh", t, fs, "nsga2", s))
            out.append(("qlk", t, "qkeras", "nsga2", s))
        for t in p["tasks_b"]:
            fs = "hgq2" if t in IMAGE else "all"
            for m in ["random", "nsga2", "motpe", "sha"]:
                j = ("qlh", t, fs, m, s)
                if j not in out:
                    out.append(j)
    # cheap runs first, so that results of every kind arrive early
    order = {"native": 0, "conifer": 1, "all": 2, "qkeras": 3, "hgq2": 4}
    out.sort(key=lambda j: (j[4], order[j[2]], j[1] in ("jet", "collide_HH_4b")))
    return [f"{e} --task {t} --families {fs} --method {m} --seed {s} --trials {p['trials']} {p['extra']}" for e, t, fs, m, s in out]


if __name__ == "__main__":
    preset = dict(PRESETS[sys.argv[1] if len(sys.argv) > 1 else "pilot"])
    if "--tasks" in sys.argv:
        keep = sys.argv[sys.argv.index("--tasks") + 1].split(",")
        preset["tasks_a"] = [t for t in preset["tasks_a"] if t in keep]
        preset["tasks_b"] = [t for t in preset["tasks_b"] if t in keep]
    print("\n".join(jobs(preset)))
