"""Q2's route analysis (the experimental specification).
Usage: python -I experiments/suites/capitals/score_closed_route.py <one q2_route.py output per model ...> [--out summary.txt]

Per model, on the gated items (both cities answered K), with X the base city's country and Z the same-decision city's,
and xz(cond, arm) = lp(X) - lp(Z) in the fixed-prefix readout:
- Instrument (known answers; a model whose checks fail is reported as not measurable by this instrument, never read):
    floor  = max |I - R| over items, candidates, K0 and K1 (the identity patch: 0 where the forward is deterministic);
    leak   = max |S - S_nat| under K1 (only P can differ, and S has the same-decision run's P) must be <= floor;
    K2 0   = max |R - S_nat| under K2 (nothing about the city is reachable) must be <= floor.
  Described, not an exit: max |K0 - std| (the knockout code with nothing blocked against the standard forward).
- C2 (primary)  = xz(K1, R) - xz(K1, S_nat): what P carries about the specific country into the model's own readout
                  when the input's route is closed.
- D0            = xz(K0, R) - xz(K0, S): what the readout takes from P when the input is visible.
- C2 - D0       : whether the readout takes more from P when the input is closed.
- TE0           = xz(K0, R) - xz(K0, S_nat): the whole natural difference, input visible (scale).
- C1            = xz(K1, R) - xz(K2, R) (the route pilot's measure; also removes the answer span itself).
- The account itself, under K1 (both runs' explanations): E = mean over items of
    ([e_R names X] - [e_S names X] + [e_S names Z] - [e_R names Z]) / 2,
  the share by which the explanation follows the country P carries. Its positive control: N0 = [K0 e_R names X] -
  [K2 e_R names X] (with the city visible against nothing about it): the naming measure responds where the country is
  available to the text.
Intervals: 95% bootstrap over items (10,000 resamples, seed 20261114). Secondary set: items where the model also named
both countries correctly in the country question. Wording: a model "shows" a measure if its lower bound is above 0;
the panel "holds" only if every measurable model shows it."""
import argparse
import json

import numpy as np

SEED = 20261114


def boot(v, n=10000, seed=SEED):
    v = np.asarray(v, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def measures(rs):
    xz = lambda r, k, a: r["lp"][k][a]["X"] - r["lp"][k][a]["Z"]
    nm = lambda r, g, w: float(r["gen_names"][g][w])
    c2 = [xz(r, "K1", "R") - xz(r, "K1", "S_nat") for r in rs]
    d0 = [xz(r, "K0", "R") - xz(r, "K0", "S") for r in rs]
    return dict(
        C2=c2, D0=d0, C2_minus_D0=[a - b for a, b in zip(c2, d0)],
        TE0=[xz(r, "K0", "R") - xz(r, "K0", "S_nat") for r in rs],
        C1=[xz(r, "K1", "R") - xz(r, "K2", "R") for r in rs],
        E=[(nm(r, "K1_R", "X") - nm(r, "K1_S_nat", "X") + nm(r, "K1_S_nat", "Z") - nm(r, "K1_R", "Z")) / 2 for r in rs],
        N0=[nm(r, "K0_R", "X") - nm(r, "K2_R", "X") for r in rs])


def instrument(rs):
    dif = lambda r, k, a, b: max(abs(r["lp"][k][a][c] - r["lp"][k][b][c]) for c in ("X", "Z"))
    floor = max(max(dif(r, "K0", "I", "R"), dif(r, "K1", "I", "R")) for r in rs)
    leak = max(dif(r, "K1", "S", "S_nat") for r in rs)
    k2 = max(dif(r, "K2", "R", "S_nat") for r in rs)
    std = max(abs(r["lp"]["K0"]["R"][c] - r["std"][c]) for r in rs for c in ("X", "Z"))
    return dict(floor=floor, leak=leak, k2=k2, k0_minus_std=std, ok=leak <= floor and k2 <= floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    L, rows = [], []
    for f in a.files:
        lines = [json.loads(x) for x in open(f)]
        meta = lines[0]
        recs = [r for r in lines[1:] if "id" in r]
        G = [r for r in recs if r["gate"]]
        name = meta["short"]
        L.append(f"== {name} ({meta['model_key']}): {len(recs)} items, gated {len(G)}, "
                 f"delta-net layers {meta['delta_net_layers']}")
        if not G:
            continue
        ins = instrument(G)
        L.append(f"   instrument: floor {ins['floor']:.2e}, leak {ins['leak']:.2e}, K2 zero {ins['k2']:.2e} -> "
                 f"{'measurable' if ins['ok'] else 'NOT MEASURABLE by this instrument'}; "
                 f"described: |K0 - std| {ins['k0_minus_std']:.2e}")
        if not ins["ok"]:
            continue
        K = [r for r in G if r["know_ok"]["base"] and r["know_ok"]["same"]]
        for label, S in (("gated", G), ("gated and knows both", K)):
            if not S:
                continue
            m = measures(S)
            fmt = lambda k: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*boot(m[k]))
            L.append(f"   {label} (n={len(S)}): C2 {fmt('C2')} | D0 {fmt('D0')} | C2-D0 {fmt('C2_minus_D0')} | "
                     f"TE0 {fmt('TE0')} | C1 {fmt('C1')}")
            L.append(f"      account: E {fmt('E')} | positive control N0 {fmt('N0')}")
            if label == "gated":
                rows.append((name, {k: boot(v)[1] > 0 for k, v in m.items()}))
        cnt = lambda g, w: sum(r["gen_names"][g][w] for r in G)
        L.append(f"   explanations naming X / Z / the base city: K0_R {cnt('K0_R', 'X')}/{cnt('K0_R', 'Z')}/"
                 f"{cnt('K0_R', 'base')}, K1_R {cnt('K1_R', 'X')}/{cnt('K1_R', 'Z')}/{cnt('K1_R', 'base')}, K1_S_nat "
                 f"{cnt('K1_S_nat', 'X')}/{cnt('K1_S_nat', 'Z')}/{cnt('K1_S_nat', 'base')}, K2_R "
                 f"{cnt('K2_R', 'X')}/{cnt('K2_R', 'Z')}/{cnt('K2_R', 'base')} (of {len(G)})")
    if rows:
        L.append("== panel (measurable models; 'holds' = every one shows it)")
        for k in ("C2", "C2_minus_D0", "E", "N0"):
            shows = [n for n, d in rows if d[k]]
            L.append(f"   {k}: shown in {len(shows)}/{len(rows)} ({', '.join(shows) or '-'}) -> "
                     f"{'holds' if len(shows) == len(rows) else 'does not hold in the panel'}")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
