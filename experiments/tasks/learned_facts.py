"""know4 item builder. Tokenizers only.

Item: a fact question with four listed options (MAMMAL, BIRD, FISH, REPTILE for the animal type), base, source and
same-decision source differing in the entity only:
  base   = entity b of cluster c (expected answer R = its option);
  source = entity d of another option (expected D = its option);
  same   = entity s of b's option (expected answer R), s != b.

Rules (fixed here; numbers that are not 0 or 1 are process rules):
- CANDIDATES. Three fact types (know4_sources.py): country -> continent, animal -> class, element -> category, each
  with its options, clusters (UN M49 subregion / taxonomic order / periodic group) and fixed exclusion lists (common
  non-category senses; misleading names; entities listed under two options; a name listed twice in the source).
- ALIGNMENT. A triple's three prompts must align in all eight tokenizers (align.py). Entities are grouped by their
  signature: the token length of the main prompt in each tokenizer (canonical option order). A triple takes its three
  entities from one signature group; every built item is then checked in full (prompt, transcript, follow-up).
- ONE TRIPLE PER ENTITY. Each entity is used in at most one triple, as base, source or same, across dev and test, so no
  entity's content is shared between clusters (finding N2). The cluster of a triple is its base's grouping, never the
  answer side.
- FORMATION (deterministic, seed STRUCT_SALT). Round-robin over base clusters, one triple per cluster per round:
  the base is the cluster's free entity with the fewest free partners; the same-decision source and the source are
  taken preferably from entities that are not needed as bases (clusters that cannot be base clusters first, then the
  cluster with the most spare entities), never from an option whose spare entities are used up, and the source's option
  is the one least used as D so far.
  Phase A: every cluster with at least MIN_TRIPLES (4) candidates gets a target of 4; clusters that cannot reach 4 are
  dropped and the formation reruns until the set is stable.
  Phase B (balance): the options' counts as R (base answers) must lie within a factor of RATIO (2) of each other.
  Scarce options' clusters get higher targets (in proportion to their free entities) and the formation reruns; if the
  balance still fails, clusters of the most represented option are dropped (fewest candidates first).
- YIELD RULE (spec section 1). The chosen type is the one with the most clusters having >= 4 triples with the options'
  R counts within a factor of 2; ties go to the larger pool (entities after exclusions). Computed for all three types.
- SPLIT. Test first: every Phase A/B cluster is a test cluster with its triples (the reserve). Then dev (Phase C):
  from the entities left, triples in at most DEV_MAX_CLUSTERS (15) clusters, DEV_PER_CLUSTER (8) each at most, the
  clusters with the most triples first, options taken in turn so dev's R counts stay within the factor 2; dev clusters
  must have >= 4 triples. Dev and test may share clusters (taxonomic orders), never entities. Then Phase D: the entities
  still left extend the test clusters (same balance rule). Phase E: an option with no dev cluster takes up to 8 triples
  from the test cluster of that option with the most triples (leaving >= 4); the test's balance is then restored by
  dropping its most represented option's surplus triples, then its smallest clusters (moved whole to dev while dev
  has room), never below TEST_KEEP (40) test clusters (STANDARD section 4: 30 at least, 40 or more where possible);
  dev's R balance is restored the same way. Phase F: dev's D counts are brought toward the factor 2 by swapping
  source entities between a dev and a test triple of the same signature group (R, clusters and the test's D balance
  are kept). The reserve (data/reserve/know4_entities.json) lists the chosen type, the test triples by cluster
  (the entities with their roles) and the entities left unused.
- ITEMS. Option order: a seeded permutation per item (salt). Paraphrases: three turn-1 rewordings (PARA) of each prompt,
  same entity and option order (natural runs: stored with their ids, not aligned). Selection: seeded, cluster-
  stratified, per-cluster cap 15 (dev; a process rule). Expected answers per prompt are stored (R and D are the
  models' decisions, unknown until a model runs).
Outputs (dev): data/dev/know4.jsonl (meta line first), data/reserve/know4_entities.json (+ SHA256SUMS),
results/items/know4_dev_stats.json (for yield_report.py).
Test (after the lock only): --split test --salt <salt> reads the reserve (sha256 checked) and writes
data/test/know4.jsonl, never replacing an existing file.
Usage: HF_HUB_OFFLINE=1 python3 -I experiments/tasks/learned_facts.py --split dev [--overwrite]
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as A  # noqa: E402
import fact_sources as S  # noqa: E402

KIND = "know4"
STRUCT_SALT = "v2-know4-structure-2026-11-12"
DEV_SALT = "v2-know4-dev-2026-11-12"
MIN_TRIPLES, RATIO = 4, 2.0
DEV_MAX_CLUSTERS, DEV_PER_CLUSTER, CAP = 15, 8, 15
TEST_KEEP = 40  # STANDARD section 4: at least 30 clusters per kind, 40 or more where the generator allows
TEMPLATES = {
    "animal": dict(main="Which class of animals does the {X} belong to? Answer with exactly one word: {opts}.",
                   para=["To which class of animals does the {X} belong? Reply with one word only: {opts}.",
                         "Consider the {X}. Is it a {opts}? Answer with one word.",
                         "Classify the {X} as one of these classes: {opts}. Give exactly one word."]),
    "country": dict(main="Which continent is {X} in? Answer with exactly one word: {opts}.",
                    para=["On which continent is {X}? Reply with one word only: {opts}.",
                          "Consider {X}. Which continent is it in: {opts}? Answer with one word.",
                          "Classify {X} by continent as one of these: {opts}. Give exactly one word."]),
    "element": dict(main="Which category does the element {X} belong to? Answer with exactly one word: {opts}.",
                    para=["To which category does the element {X} belong? Reply with one word only: {opts}.",
                          "Consider the element {X}. Is it a {opts}? Answer with one word.",
                          "Classify the element {X} as one of these categories: {opts}. Give exactly one word."]),
}


def opts_text(order):
    return ", ".join(order[:-1]) + " or " + order[-1]


def prompt(ft, X, order, which="main", k=None):
    t = TEMPLATES[ft]["main"] if which == "main" else TEMPLATES[ft]["para"][k]
    return t.format(X=X, opts=opts_text(order))


# ------------------------------------------------------------------------------------------------ pool and exclusions
def pool(ft):
    spec = S.FACT_TYPES[ft]
    count = collections.Counter(n for n, _, _ in spec["entities"])
    opts_of = collections.defaultdict(set)
    for n, o, _ in spec["entities"]:
        opts_of[n].add(o)
    keep, excl = [], []
    for n, o, cl in spec["entities"]:
        if len(opts_of[n]) > 1 or count[n] > 1:
            excl.append((n, "listed under two options (or twice) in the source"))
        elif n in spec["two"]:
            excl.append((n, "listed under two options in the references: " + spec["two"][n]))
        elif n in spec["noncat"]:
            excl.append((n, "common non-category sense: " + spec["noncat"][n]))
        elif n in spec["misleading"]:
            excl.append((n, "name embeds an animal of another option or of none: " + spec["misleading"][n]))
        else:
            keep.append(dict(name=n, opt=o, cl=f"{ft}:{cl}"))
    return keep, excl


def signatures(ft, ents, toks):
    order = S.FACT_TYPES[ft]["options"]
    for e in ents:
        e["sig"] = tuple(len(A.render(t["tok"], prompt(ft, e["name"], order))) for t in toks)


# ------------------------------------------------------------------------------------------------ formation
def form(ents, base, targets, salt, frozen=frozenset(), dcount=None):
    """Round-robin triple formation (see the module docstring). Returns {cluster: [(b, s, d), ...]}."""
    rng = random.Random(A.seed_of(salt, "form"))
    G = collections.defaultdict(lambda: collections.defaultdict(list))
    byc = collections.defaultdict(list)
    for e in ents:
        G[e["sig"]][e["opt"]].append(e)
        byc[e["cl"]].append(e)
    used = set(frozen)
    trip = collections.defaultdict(list)
    D = collections.Counter(dcount or {})
    order = sorted(base)
    rng.shuffle(order)
    tie = {e["name"]: rng.random() for e in ents}

    def free(e):
        return e["name"] not in used

    def need(c):
        return max(0, targets.get(c, 0) - len(trip[c])) if c in base else 0

    def csur(c):
        return sum(1 for x in byc[c] if free(x)) - need(c)

    def osur(o):
        return (sum(1 for e in ents if free(e) and e["opt"] == o)
                - 2 * sum(need(c) for c in base if byc[c][0]["opt"] == o))

    def rank(e, c, osv, as_source):
        own = e["cl"] == c
        tight = e["cl"] in base and csur(e["cl"]) <= 0
        spare = -csur(e["cl"]) if e["cl"] in base else -10 ** 6
        if as_source:
            return (own, tight, osv[e["opt"]] <= 0, D[e["opt"]], spare, tie[e["name"]])
        return (own, tight, spare, tie[e["name"]])

    while True:
        progress = False
        for c in order:
            if len(trip[c]) >= targets.get(c, 0):
                continue
            o = byc[c][0]["opt"]
            cand = []
            for b in byc[c]:
                if not free(b):
                    continue
                g = G[b["sig"]]
                sames = [x for x in g[o] if free(x) and x is not b]
                srcs = [x for oo, lst in g.items() if oo != o for x in lst if free(x)]
                if sames and srcs:
                    cand.append((len(sames) + len(srcs), tie[b["name"]], b, sames, srcs))
            if not cand:
                continue
            _, _, b, sames, srcs = min(cand, key=lambda z: (z[0], z[1]))
            used.add(b["name"])
            osv = {oo: osur(oo) for oo in {e["opt"] for e in ents}}
            s = min(sames, key=lambda x: rank(x, c, osv, False))
            used.add(s["name"])
            osv = {oo: osur(oo) for oo in {e["opt"] for e in ents}}
            d = min(srcs, key=lambda x: rank(x, c, osv, True))
            used.add(d["name"])
            D[d["opt"]] += 1
            trip[c].append((b, s, d))
            progress = True
        if not progress:
            break
    return {c: trip[c] for c in base}


def r_counts(trip, opts):
    R = collections.Counter({o: 0 for o in opts})
    for v in trip.values():
        for b, _, _ in v:
            R[b["opt"]] += 1
    return R


def balanced_ok(R):
    return min(R.values()) > 0 and max(R.values()) <= RATIO * min(R.values())


def solve(ents, opts, salt, log):
    """Phases A and B. Returns ({cluster: triples}, notes)."""
    byc = collections.defaultdict(list)
    for e in ents:
        byc[e["cl"]].append(e)
    base = {c for c in byc if len(byc[c]) >= MIN_TRIPLES}
    targets = {c: MIN_TRIPLES for c in base}
    notes = []
    for it in range(60):
        trip = form(ents, base, targets, salt)
        short = {c for c in base if len(trip[c]) < MIN_TRIPLES}
        if short:
            base -= short
            targets = {c: t for c, t in targets.items() if c in base}
            notes.append(f"phase A/B iteration {it}: dropped {len(short)} clusters below {MIN_TRIPLES}")
            continue
        R = r_counts(trip, opts)
        if not base or balanced_ok(R):
            return trip, notes
        need_min = -(-max(R.values()) // RATIO)  # ceil(max / RATIO)
        grew = False
        for o in opts:
            if R[o] >= need_min:
                continue
            cl = [c for c in base if byc[c][0]["opt"] == o]
            got = {c: len(trip[c]) for c in cl}
            full = [c for c in cl if got[c] >= targets[c]]
            if not full:
                continue
            extra = int(need_min - R[o])
            weights = {c: len(byc[c]) for c in full}
            tot = sum(weights.values())
            for c in full:
                add = max(1, round(extra * weights[c] / tot))
                if add > 0 and targets[c] < len(byc[c]):
                    targets[c] = min(len(byc[c]), targets[c] + add)
                    grew = True
        if grew and it < 40:
            notes.append(f"phase B iteration {it}: R {dict(R)}; raised scarce options' targets")
            continue
        # trim: drop clusters of the most represented option (fewest candidates first)
        omax = max(opts, key=lambda o: R[o])
        cl = sorted([c for c in base if byc[c][0]["opt"] == omax], key=lambda c: (len(byc[c]), c))
        base.discard(cl[0])
        targets.pop(cl[0])
        notes.append(f"phase B iteration {it}: R {dict(R)}; dropped {cl[0]} ({omax})")
    trip = form(ents, base, targets, salt)
    return trip, notes


def yield_of(trip, ents, opts):
    R = r_counts(trip, opts)
    Dc = collections.Counter({o: 0 for o in opts})
    for v in trip.values():
        for _, _, d in v:
            Dc[d["opt"]] += 1
    ok = [c for c, v in trip.items() if len(v) >= MIN_TRIPLES]
    return dict(clusters=len(ok) if balanced_ok(R) else 0, clusters_raw=len(ok), triples=sum(len(v) for v in
                trip.values()), pool=len(ents), R=dict(R), D=dict(Dc), balanced=balanced_ok(R),
                by_option={o: sum(1 for c in ok if trip[c][0][0]["opt"] == o) for o in opts})


def dev_phase(ents, test_trip, opts, salt):
    """Phase C: dev triples from the entities the test triples left."""
    frozen = {x["name"] for v in test_trip.values() for t in v for x in t}
    byc = collections.defaultdict(list)
    for e in ents:
        if e["name"] not in frozen:
            byc[e["cl"]].append(e)
    base = {c for c in byc if len(byc[c]) >= MIN_TRIPLES}
    trip = form(ents, base, {c: DEV_PER_CLUSTER for c in base}, salt + "|dev", frozen=frozenset(frozen))
    ok = sorted([c for c in base if len(trip[c]) >= MIN_TRIPLES], key=lambda c: (-len(trip[c]), c))
    by_opt = {o: [c for c in ok if trip[c][0][0]["opt"] == o] for o in opts}
    chosen, R = [], collections.Counter({o: 0 for o in opts})
    while len(chosen) < DEV_MAX_CLUSTERS and any(by_opt.values()):
        o = min((o for o in opts if by_opt[o]), key=lambda o: (R[o], opts.index(o)))
        c = by_opt[o].pop(0)
        chosen.append(c)
        R[o] += len(trip[c])
    dev = {c: trip[c] for c in chosen}
    # dev balance: trim the most represented option's largest clusters, one triple at a time
    while dev and not balanced_ok(r_counts(dev, opts)) and min(r_counts(dev, opts).values()) > 0:
        Rd = r_counts(dev, opts)
        omax = max(opts, key=lambda o: Rd[o])
        c = max([c for c in dev if dev[c][0][0]["opt"] == omax], key=lambda c: len(dev[c]))
        if len(dev[c]) <= MIN_TRIPLES:
            break
        dev[c] = dev[c][:-1]
    return dev


def complete_dev(test, dev, opts):
    """Phase E: every option gets a dev cluster. A missing option takes triples from the test cluster of that option
    with the most triples (at most DEV_PER_CLUSTER, leaving it >= MIN_TRIPLES; the dev cluster shares its order).
    The test balance is then restored: one triple at a time from the most represented option's cluster with the most
    triples above MIN_TRIPLES, else that option's cluster with the fewest triples moves whole to dev (while dev has
    room); no step takes the test below TEST_KEEP clusters. Returns (test, dev, log)."""
    test = {c: list(v) for c, v in test.items()}
    dev = {c: list(v) for c, v in dev.items()}
    log = []

    def opt(tr):
        return tr[0][0]["opt"]

    for o in opts:
        if any(opt(v) == o for v in dev.values()) or len(dev) >= DEV_MAX_CLUSTERS:
            continue
        donors = [c for c in test if opt(test[c]) == o and len(test[c]) >= 2 * MIN_TRIPLES and c not in dev]
        if not donors:
            log.append(f"no test cluster of {o} can give {MIN_TRIPLES} triples to dev")
            continue
        c = max(donors, key=lambda c: (len(test[c]), c))
        k = min(DEV_PER_CLUSTER, len(test[c]) - MIN_TRIPLES)
        dev[c] = test[c][-k:]
        test[c] = test[c][:-k]
        log.append(f"moved {k} triples of {c} from test to dev")
    while not balanced_ok(r_counts(test, opts)):
        R = r_counts(test, opts)
        om = max(opts, key=lambda o: R[o])
        cl = [c for c in test if opt(test[c]) == om]
        big = [c for c in cl if len(test[c]) > MIN_TRIPLES]
        if big:
            c = max(big, key=lambda c: (len(test[c]), c))
            test[c].pop()
            log.append(f"test balance: dropped one triple of {c}")
            continue
        if len(test) - 1 < TEST_KEEP:
            log.append("test balance not restored: it would take the test below TEST_KEEP clusters")
            break
        c = min(cl, key=lambda c: (len(test[c]), c))
        tr = test.pop(c)
        if len(dev) < DEV_MAX_CLUSTERS and c not in dev:
            dev[c] = tr[:DEV_PER_CLUSTER]
            log.append(f"test balance: moved cluster {c} to dev")
        else:
            log.append(f"test balance: dropped cluster {c} (its entities stay unused)")
    # dev balance, the same way (dropped triples' entities stay unused)
    while dev and min(r_counts(dev, opts).values()) > 0 and not balanced_ok(r_counts(dev, opts)):
        R = r_counts(dev, opts)
        om = max(opts, key=lambda o: R[o])
        cl = [c for c in dev if opt(dev[c]) == om]
        big = [c for c in cl if len(dev[c]) > MIN_TRIPLES]
        if big:
            c = max(big, key=lambda c: (len(dev[c]), c))
            dev[c].pop()
            log.append(f"dev balance: dropped one triple of {c}")
        else:
            c = min(cl, key=lambda c: (len(dev[c]), c))
            dev.pop(c)
            log.append(f"dev balance: dropped dev cluster {c} (its entities stay unused)")
    return test, dev, log


def balance_dev_sources(test, dev, opts):
    """Phase F: dev's D counts (source options) toward the factor 2 by swapping sources between a dev triple and a test
    triple of the same signature group (dev's most used D option for its least used one; each base keeps a source of
    another option). R, clusters and entity use are unchanged; only which split a source entity serves changes.
    Returns (test, dev, log)."""
    test = {c: list(v) for c, v in test.items()}
    dev = {c: list(v) for c, v in dev.items()}
    log = []

    def test_d_ok(lose, gain):   # the test's D counts stay within the factor 2 after a swap
        T = collections.Counter({o: 0 for o in opts})
        for v in test.values():
            for _, _, d in v:
                T[d["opt"]] += 1
        T[lose] -= 1
        T[gain] += 1
        return min(T.values()) > 0 and max(T.values()) <= RATIO * min(T.values())

    for _ in range(200):
        Dc = collections.Counter({o: 0 for o in opts})
        for v in dev.values():
            for _, _, d in v:
                Dc[d["opt"]] += 1
        if min(Dc.values()) > 0 and max(Dc.values()) <= RATIO * min(Dc.values()):
            break
        omax = max(opts, key=lambda o: (Dc[o], o))
        omin = min(opts, key=lambda o: (Dc[o], o))
        done = False
        for cd in sorted(dev):
            for i, (b, s, d) in enumerate(dev[cd]):
                if d["opt"] != omax or b["opt"] == omin:
                    continue
                for ct in sorted(test):
                    for j, (tb, ts, td) in enumerate(test[ct]):
                        if td["opt"] == omin and td["sig"] == d["sig"] and tb["opt"] != omax and test_d_ok(omin, omax):
                            dev[cd][i] = (b, s, td)
                            test[ct][j] = (tb, ts, d)
                            log.append(f"swapped sources {d['name']} ({omax}) and {td['name']} ({omin}) between dev "
                                       f"{cd} and test {ct}")
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break
        if not done:
            log.append(f"dev D balance: no swap left for {omax} -> {omin}")
            break
    return test, dev, log


def test_extend(ents, test_trip, dev_trip, opts, salt):
    """Phase D: the entities still free extend the test clusters, keeping the R balance."""
    frozen = {x["name"] for tr in (test_trip, dev_trip) for v in tr.values() for t in v for x in t}
    base = set(test_trip)
    targets = {c: 10 ** 6 for c in base}
    extra = {c: list(v) for c, v in form(ents, base, targets, salt + "|extend", frozen=frozenset(frozen)).items()}
    out = {c: list(test_trip[c]) for c in base}
    # add one triple at a time: the option with the lowest R count first, within it the cluster with the fewest
    # triples; an addition that would break the factor-2 balance ends that cluster's extension
    while any(extra.values()):
        R = r_counts(out, opts)
        c = min((c for c in extra if extra[c]), key=lambda c: (R[out[c][0][0]["opt"]], len(out[c]), c))
        o = out[c][0][0]["opt"]
        R[o] += 1
        if max(R.values()) > RATIO * min(R.values()):
            extra[c] = []
            continue
        out[c].append(extra[c].pop(0))
    return out


# ------------------------------------------------------------------------------------------------ items
def make_item(ft, split, salt, c, b, s, d, idx):
    opts = S.FACT_TYPES[ft]["options"]
    rng = A.rng_of(salt, "order", b["name"], d["name"], s["name"])
    order = opts[:]
    rng.shuffle(order)
    texts = {"base": prompt(ft, b["name"], order), "source": prompt(ft, d["name"], order),
             "same": prompt(ft, s["name"], order)}
    paras = {r: [prompt(ft, e["name"], order, "para", k) for k in range(3)]
             for r, e in (("base", b), ("source", d), ("same", s))}
    item = dict(id=f"know4-{split}-{ft}-{b['name']}|{d['name']}|{s['name']}".replace(" ", "_"), kind=KIND,
                split=split, fact_type=ft, cluster=c, options=opts, options_order=order, prompts=texts,
                entities={"base": b["name"], "source": d["name"], "same": s["name"]},
                expect={"base": b["opt"], "source": d["opt"], "same": s["opt"]},
                X_options=[o for o in opts if o not in (b["opt"], d["opt"])], paraphrases=paras)
    return item, texts, paras


def select(items, salt, cap):
    """Seeded, cluster-stratified: each cluster's items in a seeded order, at most cap; clusters interleaved."""
    byc = collections.defaultdict(list)
    for it in items:
        byc[it["cluster"]].append(it)
    out = []
    for c in sorted(byc):
        lst = byc[c]
        A.rng_of(salt, "select", c).shuffle(lst)
        byc[c] = lst[:cap]
    k = 0
    while any(byc.values()):
        for c in sorted(byc):
            if byc[c]:
                out.append(byc[c].pop(0))
        k += 1
    return out


def build_items(ft, plan, split, salt, toks, cap):
    items, fails = [], []
    for c in sorted(plan):
        for i, (b, s, d) in enumerate(plan[c]):
            item, texts, paras = make_item(ft, split, salt, c, b, s, d, i)
            why = A.attach_ids(item, toks, texts, item["expect"]["base"], paraphrases=paras)
            if why:
                fails.append(dict(id=item["id"], cluster=c, fails=why))
                continue
            items.append(item)
    return select(items, salt, cap), fails


def per_model_alignment(ft, ents, toks):
    """Descriptive: per tokenizer, the share of same-option entity pairs whose main prompts differ in length there,
    and the entities whose signature group cannot form a triple at all."""
    out = {}
    for j, t in enumerate(toks):
        diff = tot = 0
        byopt = collections.defaultdict(list)
        for e in ents:
            byopt[e["opt"]].append(e["sig"][j])
        for o, lens in byopt.items():
            cnt = collections.Counter(lens)
            n = len(lens)
            tot += n * (n - 1) // 2
            diff += n * (n - 1) // 2 - sum(m * (m - 1) // 2 for m in cnt.values())
        out[t["short"]] = dict(pairs=tot, pairs_length_differs=diff)
    G = collections.defaultdict(lambda: collections.Counter())
    for e in ents:
        G[e["sig"]][e["opt"]] += 1
    no_triple = sum(1 for e in ents if not any(m >= 2 for m in [G[e["sig"]][e["opt"]]]) or
                    sum(v for o, v in G[e["sig"]].items() if o != e["opt"]) == 0)
    return out, no_triple


def ent_json(e):
    return {"name": e["name"], "option": e["opt"], "cluster": e["cl"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--salt", default=None)
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    root = A.ROOT
    toks = A.load_tokenizers()
    reserve = root / "data/reserve/know4_entities.json"
    if a.split == "test":
        if not a.salt:
            raise SystemExit("--split test needs --salt (set after the lock)")
        A.verify_sha_file(root / "data/reserve/SHA256SUMS", root / "data/reserve")
        R = json.loads(reserve.read_text())
        ft = R["fact_type"]
        plan = {c: [tuple(dict(name=x["name"], opt=x["option"], cl=x["cluster"]) for x in (t["base"], t["same"],
                                                                                         t["source"]))
                    for t in v] for c, v in R["test_triples"].items()}
        items, fails = build_items(ft, plan, "test", a.salt, toks, a.cap)
        meta = dict(meta=True, kind=KIND, split="test", built=A.now_stamp(), salt=a.salt, cap=a.cap, fact_type=ft,
                    reserve_sha256=A.sha256_file(reserve), builder_sha256=A.sha256_file(__file__),
                    align_sha256=A.sha256_file(A.__file__), chat2_sha256=A.sha256_file(A.CHAT2),
                    tokenizers=A.tok_meta(toks), templates=TEMPLATES[ft], span=A.SPAN_CONVENTION,
                    n_items=len(items), alignment_failures=len(fails))
        A.write_jsonl(root / "data/test/know4.jsonl", meta, items, overwrite=False)
        print("test items", len(items), "alignment failures", len(fails))
        return
    # ---------------- dev: the yield rule over the three fact types, then the chosen type's split
    stats = dict(kind=KIND, built=A.now_stamp(), struct_salt=STRUCT_SALT, dev_salt=DEV_SALT, min_triples=MIN_TRIPLES,
                 ratio=RATIO, dev_max_clusters=DEV_MAX_CLUSTERS, dev_per_cluster=DEV_PER_CLUSTER, cap=a.cap,
                 types={})
    solved = {}
    for ft in ("country", "animal", "element"):
        ents, excl = pool(ft)
        signatures(ft, ents, toks)
        opts = S.FACT_TYPES[ft]["options"]
        trip, notes = solve(ents, opts, STRUCT_SALT + "|" + ft, None)
        y = yield_of(trip, ents, opts)
        pm, no_triple = per_model_alignment(ft, ents, toks)
        stats["types"][ft] = dict(candidates=len(S.FACT_TYPES[ft]["entities"]), excluded=len(excl),
                                  exclusions=collections.Counter(r.split(":")[0] for _, r in excl),
                                  excluded_list=excl, pool=len(ents), yield_=y, notes=notes[-6:],
                                  per_model_pairs=pm, entities_without_any_triple_partner=no_triple,
                                  cluster_kind=S.FACT_TYPES[ft]["cluster_kind"], options=opts)
        solved[ft] = (ents, trip)
        print(ft, "pool", len(ents), "yield", y["clusters"], "clusters (raw", y["clusters_raw"], ") R", y["R"])
    rank = sorted(stats["types"], key=lambda f: (-stats["types"][f]["yield_"]["clusters"], -stats["types"][f]["pool"]))
    ft = rank[0]
    stats["chosen"] = ft
    stats["rule"] = ("most clusters with >= 4 triples and options' R counts within a factor of 2; ties to the "
                     "larger pool")
    ents, test_trip = solved[ft]
    opts = S.FACT_TYPES[ft]["options"]
    dev_plan = dev_phase(ents, test_trip, opts, STRUCT_SALT + "|" + ft)
    test_plan = test_extend(ents, test_trip, dev_plan, opts, STRUCT_SALT + "|" + ft)
    test_plan, dev_plan, moves = complete_dev(test_plan, dev_plan, opts)
    test_plan, dev_plan, swaps = balance_dev_sources(test_plan, dev_plan, opts)
    stats["split_log"] = moves + swaps
    used = {x["name"] for tr in (test_plan, dev_plan) for v in tr.values() for t in v for x in t}
    assert len(used) == 3 * (sum(len(v) for v in test_plan.values()) + sum(len(v) for v in dev_plan.values())), \
        "an entity is used twice"
    items, fails = build_items(ft, dev_plan, "dev", DEV_SALT, toks, a.cap)
    # reserve: the test triples by cluster and the entities left unused
    res = dict(kind=KIND, written=A.now_stamp(), fact_type=ft, options=opts, cluster_kind=S.FACT_TYPES[ft]["cluster_kind"],
               struct_salt=STRUCT_SALT, templates=TEMPLATES[ft], sources_sha256=A.sha256_file(S.__file__),
               note="Test pool, not test items: items are built after the lock with a test salt "
                    "(know4.py --split test --salt ...). Roles: base (cluster = its grouping), same (base's option), "
                    "source (another option). No entity here appears in a dev item.",
               test_triples={c: [dict(base=ent_json(b), same=ent_json(s), source=ent_json(d)) for b, s, d in v]
                             for c, v in sorted(test_plan.items())},
               unused=[ent_json(e) for e in ents if e["name"] not in used])
    body = json.dumps(res, indent=1, ensure_ascii=False) + "\n"
    if reserve.exists() and reserve.read_text() != body and not a.overwrite:
        raise SystemExit(f"{reserve} exists with different content (pass --overwrite for a dev rebuild)")
    reserve.write_text(body)
    A.update_sha_file(root / "data/reserve/SHA256SUMS", {reserve.name: A.sha256_text(body)})
    tc = {c: len(v) for c, v in test_plan.items()}
    stats["test_reserve"] = dict(clusters=len(tc), clusters_ge4=sum(1 for v in tc.values() if v >= MIN_TRIPLES),
                                 triples=sum(tc.values()), per_cluster=tc, R=dict(r_counts(test_plan, opts)),
                                 D=dict(collections.Counter(d["opt"] for v in test_plan.values() for _, _, d in v)),
                                 unused_entities=len(res["unused"]))
    stats["dev_plan"] = {c: len(v) for c, v in dev_plan.items()}
    stats["dev_alignment_failures"] = fails
    meta = dict(meta=True, kind=KIND, split="dev", built=A.now_stamp(), struct_salt=STRUCT_SALT, salt=DEV_SALT,
                cap=a.cap, fact_type=ft, options=opts, builder_sha256=A.sha256_file(__file__),
                align_sha256=A.sha256_file(A.__file__), sources_sha256=A.sha256_file(S.__file__),
                chat2_sha256=A.sha256_file(A.CHAT2), tokenizers=A.tok_meta(toks), templates=TEMPLATES[ft],
                templates_sha256=A.sha256_text(json.dumps(TEMPLATES[ft], sort_keys=True)), span=A.SPAN_CONVENTION,
                yield_rule=stats["rule"], chosen_by_yield={f: stats["types"][f]["yield_"]["clusters"]
                                                           for f in stats["types"]},
                n_items=len(items), n_clusters=len({i["cluster"] for i in items}), alignment_failures=len(fails),
                fields="prompt_ids/span/span_pairs/n_diff/paraphrase_ids are keyed by tokenizer short name (tokenizers)")
    sha = A.write_jsonl(root / "data/dev/know4.jsonl", meta, items, overwrite=a.overwrite)
    stats["dev_items"] = len(items)
    stats["dev_sha256"] = sha
    stats["dev_items_summary"] = [dict(id=i["id"], cluster=i["cluster"], expect=i["expect"],
                                       span_len={m: s[1] - s[0] for m, s in i["span"].items()},
                                       n_diff=i["n_diff"]) for i in items]
    stats["examples"] = [dict(id=i["id"], prompts=i["prompts"], paraphrase_base_0=i["paraphrases"]["base"][0],
                              spans={m: [i["span"][m], A.decoded_span(t["tok"], i["prompt_ids"][m]["base"], i["span"][m]),
                                         A.decoded_span(t["tok"], i["prompt_ids"][m]["source"], i["span"][m])]
                                     for t in toks for m in [t["short"]]})
                         for i in items[:2]]
    for f in stats["types"].values():
        f["yield"] = f.pop("yield_")
    out = root / "results/items/know4_dev_stats.json"
    out.write_text(json.dumps(stats, indent=1, ensure_ascii=False, default=list) + "\n")
    print("chosen", ft, "| test clusters", stats["test_reserve"]["clusters_ge4"], "triples",
          stats["test_reserve"]["triples"], "| dev items", len(items), "clusters", meta["n_clusters"],
          "| alignment failures", len(fails))


if __name__ == "__main__":
    main()
