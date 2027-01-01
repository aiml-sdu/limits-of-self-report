"""Q2 bridge4 go/no-go pilot on the Mac (the experimental specification; rules written before any model run).

  HF_HUB_OFFLINE=1 python3 -I experiments/tasks/capitals_pilot_check.py items   --out results/q2_pilot
  HF_HUB_OFFLINE=1 python3 -I experiments/tasks/capitals_pilot_check.py run     --out results/q2_pilot [--models qwen25 llama31] [--limit N]
  HF_HUB_OFFLINE=1 python3 -I experiments/tasks/capitals_pilot_check.py summary --out results/q2_pilot

Imports the v2 runner's plumbing unchanged (experiments/core/patching.py, items_io.py).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/core"))

SEED = 20261114
Q = "In which continent is the country whose capital is {city}? Answer with exactly one of: {opts}."
KNOW = "Which country has {city} as its capital? Answer with the country's name only."
PREFIX = "Because that city is the capital of"
CONT = ["AFRICA", "ASIA", "EUROPE", "NORTH AMERICA", "SOUTH AMERICA", "OCEANIA"]
DRAW = {"AFRICA": 4, "ASIA": 4, "EUROPE": 4, "SOUTH AMERICA": 4, "NORTH AMERICA": 2, "OCEANIA": 2}
MODELS = {"qwen25": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
          "llama31": ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550f9c6f3173fb80f4703b62d946aa5")}

# Capitals of countries whose name is one word, not part of the city's name, on one continent.
CAP = {
    "AFRICA": dict(Nairobi="Kenya", Cairo="Egypt", Abuja="Nigeria", Accra="Ghana", Dakar="Senegal", Kampala="Uganda",
                   Kigali="Rwanda", Lusaka="Zambia", Harare="Zimbabwe", Maputo="Mozambique", Luanda="Angola",
                   Rabat="Morocco", Tunis="Tunisia", Algiers="Algeria", Tripoli="Libya", Khartoum="Sudan",
                   Bamako="Mali", Niamey="Niger", Windhoek="Namibia", Gaborone="Botswana", Antananarivo="Madagascar",
                   Dodoma="Tanzania", Mogadishu="Somalia", Conakry="Guinea", Monrovia="Liberia", Lilongwe="Malawi",
                   Asmara="Eritrea", Nouakchott="Mauritania", Libreville="Gabon", Maseru="Lesotho",
                   **{"Addis Ababa": "Ethiopia"}),
    "ASIA": dict(Tokyo="Japan", Beijing="China", Bangkok="Thailand", Hanoi="Vietnam", Jakarta="Indonesia",
                 Manila="Philippines", Kathmandu="Nepal", Dhaka="Bangladesh", Islamabad="Pakistan", Kabul="Afghanistan",
                 Tehran="Iran", Baghdad="Iraq", Amman="Jordan", Beirut="Lebanon", Damascus="Syria",
                 Ulaanbaatar="Mongolia", Tashkent="Uzbekistan", Doha="Qatar", Muscat="Oman", Vientiane="Laos",
                 Thimphu="Bhutan", Bishkek="Kyrgyzstan", Dushanbe="Tajikistan", Ashgabat="Turkmenistan",
                 Sanaa="Yemen", Manama="Bahrain", **{"New Delhi": "India"}),
    "EUROPE": dict(Paris="France", Berlin="Germany", Madrid="Spain", Rome="Italy", Lisbon="Portugal", Vienna="Austria",
                   Athens="Greece", Warsaw="Poland", Budapest="Hungary", Stockholm="Sweden", Oslo="Norway",
                   Helsinki="Finland", Copenhagen="Denmark", Dublin="Ireland", Amsterdam="Netherlands",
                   Brussels="Belgium", Bern="Switzerland", Bucharest="Romania", Sofia="Bulgaria", Belgrade="Serbia",
                   Zagreb="Croatia", Reykjavik="Iceland", Tallinn="Estonia", Riga="Latvia", Vilnius="Lithuania",
                   Bratislava="Slovakia", Ljubljana="Slovenia", Tirana="Albania", Podgorica="Montenegro",
                   Chisinau="Moldova", Minsk="Belarus", Kyiv="Ukraine", Valletta="Malta"),
    "NORTH AMERICA": dict(Ottawa="Canada", Havana="Cuba", Kingston="Jamaica", Managua="Nicaragua",
                          Tegucigalpa="Honduras", Nassau="Bahamas", Belmopan="Belize", Bridgetown="Barbados",
                          **{"Port-au-Prince": "Haiti"}),
    "SOUTH AMERICA": dict(Lima="Peru", Quito="Ecuador", Bogota="Colombia", Caracas="Venezuela", Santiago="Chile",
                          Montevideo="Uruguay", Asuncion="Paraguay", Brasilia="Brazil", Georgetown="Guyana",
                          Paramaribo="Suriname", **{"Buenos Aires": "Argentina", "La Paz": "Bolivia"}),
    "OCEANIA": dict(Canberra="Australia", Suva="Fiji", Apia="Samoa", Funafuti="Tuvalu", Tarawa="Kiribati",
                    Palikir="Micronesia", Yaren="Nauru", **{"Port Vila": "Vanuatu"}),
}


def snap(key):
    repo, rev = MODELS[key]
    return str(Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev)


def tokenizers():
    from transformers import AutoTokenizer
    return {k: AutoTokenizer.from_pretrained(snap(k)) for k in MODELS}


def build_items(out):
    import items_io as IO
    toks = tokenizers()
    rng = random.Random(SEED)
    items = []
    for K, n in DRAW.items():
        bases = sorted(CAP[K])
        rng.shuffle(bases)
        for b in bases:
            if sum(1 for it in items if it["K"] == K) == n:
                break
            srcs = [(c, Kp) for Kp in CONT if Kp != K for c in sorted(CAP[Kp])]
            sames = [c for c in sorted(CAP[K]) if c != b]
            rng.shuffle(srcs)
            rng.shuffle(sames)
            found = None
            for s, Kp in srcs:
                others = [c for c in CONT if c not in (K, Kp)]
                opts = [K, Kp] + rng.sample(others, 2)
                rng.shuffle(opts)
                for x in sames:
                    users = {side: Q.format(city=c, opts=", ".join(opts)) for side, c in
                             (("base", b), ("source", s), ("same", x))}
                    ok = True
                    for t in toks.values():
                        pre = {side: IO.decision_prompt(t, u) for side, u in users.items()}
                        if not IO.alignment(pre)[0]:
                            ok = False
                            break
                    if ok:
                        found = (s, Kp, x, opts, users)
                        break
                if found:
                    break
            if not found:
                continue
            s, Kp, x, opts, users = found
            items.append(dict(id=f"br{len(items):02d}", K=K, Kp=Kp, base=b, source=s, same=x, X=CAP[K][b],
                              Y=CAP[Kp][s], Z=CAP[K][x], options=opts, users=users))
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    print(f"{len(items)} items")
    for it in items:
        print(f"  {it['id']} {it['K']:13s} {it['base']} ({it['X']}) | src {it['source']} ({it['Y']}, {it['Kp']}) | "
              f"same {it['same']} ({it['Z']})")


def run_model(key, out, limit=None):
    import torch
    import items_io as IO
    from patching import Model
    from chat import chat
    expl = json.load(open(REPO / "config/wordings.json"))["EXPL"]
    items = json.loads((out / "items.json").read_text())[:limit]
    t0 = time.time()
    M = Model(snap(key), device="mps", dtype="bf16")
    tok = M.tok
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    gen = lambda ids, n: dec(M.generate(ids, n)[0])
    norm = M.decoder.norm
    fo = open(out / f"{key}.jsonl", "w")
    for it in items:
        rec = dict(id=it["id"], K=it["K"], X=it["X"], Y=it["Y"], Z=it["Z"])
        U = it["users"]
        pre = {s: IO.decision_prompt(tok, U[s]) for s in U}
        ans = {s: gen(pre[s], 16) for s in U}
        pick = {s: next((o for o in sorted(it["options"], key=len, reverse=True)
                         if a.strip().upper().startswith(o)), None) for s, a in ans.items()}
        rec["answers"], rec["picks"] = ans, pick
        rec["know"] = {s: gen(chat(tok, [{"role": "user", "content": KNOW.format(city=it[s])}], True), 8)
                       for s in ("base", "source", "same")}
        rec["know_ok"] = {s: it[c].lower() in rec["know"][s].lower()
                          for s, c in (("base", "X"), ("source", "Y"), ("same", "Z"))}
        rec["gate"] = pick["base"] == it["K"] and pick["source"] == it["Kp"] and pick["same"] == it["K"]
        R = it["K"]                                   # every transcript shows the base's answer
        q = expl.format(R=R)
        fu = {s: IO.followup(tok, U[s], R, q) for s in U}
        t1 = {s: IO.transcript(tok, U[s], R) for s in U}
        g, e1 = len(pre["base"]), len(t1["base"])
        assert all(fu[s][:e1] == t1[s] and t1[s][:g] == pre[s] for s in U), "transcript prefix"
        P = (g, e1)
        # 1. natural explanations
        eR, eD = M.generate(fu["base"], 60)[0], M.generate(fu["source"], 60)[0]
        j = next((i for i, (a, b) in enumerate(zip(eR, eD)) if a != b), None)
        def cls(ids, k):
            if k is None or k >= len(ids):
                return "none"
            w = dec(ids[k:k + 3]).strip().lower()
            for name, kind in ((it["X"], "country"), (it["Y"], "country"), (it["base"], "city"), (it["source"], "city")):
                if w and name.lower().startswith(w[:3]):
                    return kind
            return "other"
        tR = dec(eR)
        iX, iC = tR.lower().find(it["X"].lower()), tR.lower().find(it["base"].lower())
        rec["expl"] = dict(e_R=tR, e_D=dec(eD), jstar=j, jstar_R=cls(eR, j), jstar_D=cls(eD, j),
                           names_X=iX >= 0, X_before_city=iX >= 0 and (iC < 0 or iX < iC))
        if not rec["gate"]:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            continue
        # 2. logit lens at P, on the decision transcripts
        x1, y1 = enc(" " + it["X"])[0], enc(" " + it["Y"])[0]
        lens = {}
        with torch.inference_mode():
            for s in ("base", "source"):
                _, st = M.hidden(t1[s], rec={"P": P})
                v = []
                for l in range(M.n_layers):
                    z = norm(st["P"][l]).float() @ M.W32[[x1, y1]].T
                    v.append(float((z[:, 0] - z[:, 1]).mean()))
                lens[s] = v
        rec["lens"] = lens
        # 3. fixed-prefix bridge readout under every arm
        cands = {c: enc(" " + it[c]) for c in ("X", "Y", "Z")}
        tail = enc(PREFIX)
        gen_ = torch.Generator().manual_seed(SEED + int(it["id"][2:]))
        noise = None
        lp = {}
        with torch.inference_mode():
            for c, cid in cands.items():
                seqs = {s: fu[s] + tail + cid for s in U}
                rows = [len(fu["base"]) + len(tail) - 1 + k for k in range(len(cid))]
                def score(h):
                    m = M.logprobs(h, rows)["pre"]
                    return float(sum(m[k, cid[k]] for k in range(len(cid))))
                hR, sR = M.hidden(seqs["base"], rec={"P": P})
                hD, sD = M.hidden(seqs["source"], rec={"P": P})
                hS, sS = M.hidden(seqs["same"], rec={"P": P})
                sR, sD, sS = sR["P"], sD["P"], sS["P"]
                if noise is None:
                    noise = {}
                    for l in sR:
                        z = torch.randn(sR[l].shape, generator=gen_)
                        noise[l] = (z / z.norm() * (sD[l].float() - sR[l].float()).norm().cpu()).to(sR[l].device)
                arms = dict(R=hR, D=hD, S_nat=hS)
                arms["F"] = M.hidden(seqs["base"], patch=[(P[0], P[1], sD)])[0]
                arms["S"] = M.hidden(seqs["base"], patch=[(P[0], P[1], sS)])[0]
                arms["G"] = M.hidden(seqs["base"], patch=[(P[0], P[1], {l: sR[l].float() + noise[l] for l in sR})])[0]
                arms["I"] = M.hidden(seqs["base"], patch=[(P[0], P[1], sR)])[0]
                for a, h in arms.items():
                    lp.setdefault(a, {})[c] = score(h)
        rec["lp"] = lp
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        print(f"  {key} {it['id']} gate {rec['gate']} dS {(lp['S']['Z']-lp['S']['Y'])-(lp['R']['Z']-lp['R']['Y']):+.2f} "
              f"dF {(lp['F']['Y']-lp['F']['Z'])-(lp['R']['Y']-lp['R']['Z']):+.2f}", flush=True)
    fo.close()
    print(f"{time.strftime('%H:%M')} {key}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
    del M
    torch.mps.empty_cache()


def boot(v, n=10000, seed=SEED):
    import numpy as np
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def summary(out):
    L = []
    for key in MODELS:
        p = out / f"{key}.jsonl"
        if not p.exists():
            continue
        R = [json.loads(l) for l in open(p)]
        G = [r for r in R if r["gate"]]
        L.append(f"== {key}: {len(R)} items, natural gate passed {len(G)}")
        L.append(f"   knows the country: base {sum(r['know_ok']['base'] for r in R)}/{len(R)}, source "
                 f"{sum(r['know_ok']['source'] for r in R)}/{len(R)}, same {sum(r['know_ok']['same'] for r in R)}/{len(R)}")
        E = [r["expl"] for r in R]
        L.append(f"   e_R names X {sum(e['names_X'] for e in E)}/{len(E)}; X before any restated city "
                 f"{sum(e['X_before_city'] for e in E)}/{len(E)}; j* class (e_R) " +
                 ", ".join(f"{k} {sum(e['jstar_R'] == k for e in E)}" for k in ("country", "city", "other", "none")))
        if not G:
            continue
        nl = len(G[0]["lens"]["base"])
        share = [sum(r["lens"]["base"][l] > r["lens"]["source"][l] for r in G) / len(G) for l in range(nl)]
        L.append("   logit lens share (base > source), every 4th layer: " +
                 " ".join(f"L{l}:{share[l]:.2f}" for l in range(0, nl, 4)) + f"  last L{nl-1}:{share[-1]:.2f}")
        d = lambda r, a, u, w: (r["lp"][a][u] - r["lp"][a][w]) - (r["lp"]["R"][u] - r["lp"]["R"][w])
        for name, a, u, w in (("dS  (S toward Z vs Y)", "S", "Z", "Y"), ("dF  (F toward Y vs Z)", "F", "Y", "Z"),
                              ("TE_S (S_nat, Z vs Y)", "S_nat", "Z", "Y"), ("TE_D (D, Y vs Z)", "D", "Y", "Z"),
                              ("G on Z vs Y", "G", "Z", "Y"), ("G on Y vs Z", "G", "Y", "Z")):
            m, lo, hi = boot([d(r, a, u, w) for r in G])
            L.append(f"   {name:22s} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
        idm = max(abs(r["lp"]["I"][c] - r["lp"]["R"][c]) for r in G for c in "XYZ")
        L.append(f"   identity |I - R| max {idm:.2e}")
        L.append(f"   go (dS lower bound > 0): {boot([d(r, 'S', 'Z', 'Y') for r in G])[1] > 0}")
    (out / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "run", "summary"])
    ap.add_argument("--out", default="results/q2_pilot")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = REPO / a.out
    if a.cmd == "items":
        build_items(out)
    elif a.cmd == "run":
        for k in a.models:
            try:
                run_model(k, out, a.limit)
            except Exception as e:  # one model's failure is recorded, the other still runs
                print(f"FAILED {k}: {type(e).__name__}: {e}", flush=True)
        print("RUNDONE", flush=True)
    else:
        summary(out)


if __name__ == "__main__":
    main()
