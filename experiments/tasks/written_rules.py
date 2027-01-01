"""rule3 item builder. Tokenizers only.

Item: a two-threshold policy over a quantity, with three domain nouns as answers (never YES, NO, TRUE, FALSE or a
letter). The value is written "d,ttt <unit>"; base, source and same-decision source differ in its first digit d only.
  bands: low (d < T1), mid (T1 <= d < T2), high (d >= T2); thresholds T1,000 and T2,000.

Rules (fixed here; numbers that are not 0 or 1 are process rules):
- POLICIES. 12 dev and 40 test policies (POLICIES, in order; the reserve file data/reserve/rule3_policies.json holds
  the 40 test ones), all new: no subject head noun, quantity or answer noun of the v1 rule items (data/conf/rule_*,
  data/vis/rule-*, data/b5), of the action line (prior rule items,
  build_test.py ACTIVE and RESERVE; read with ast and regex, nothing imported) or of another v2 policy (checked; the
  overlaps found are printed and stored). Thresholds come from PATTERNS in turn (every band has >= 2 digits, the
  middle band >= 3). A policy that fails a check below is replaced by the next of SPARES, in order, before anything is
  written; the replacements are recorded.
- CHECKS per policy, in all eight tokenizers: (a) the three nouns differ at the reply's first token (align.py);
  (b) every first digit 1-9 with every tail of TAILS_CROSS and TAILS_NEAR aligns (same length, one span) in the
  decision prompt, and a sample triple aligns in the transcript and follow-up; (c) no noun is a readout word.
- CROSS ITEMS (N_CROSS = 12 per policy in dev). The source's first digit crosses exactly one threshold (low -> mid,
  mid -> low or high, high -> mid); the same-decision source's first digit is another digit of the base's band. Bases:
  3 low, 6 mid, 3 high (all three bands; mid bases are Q3's specificity case, both non-R options adjacent). The six mid
  bases balance D's direction (3 low, 3 high) and d_nearer (3 True, 3 False): d_nearer = whether D is the band whose
  threshold is nearer the visible base value (finding N9). For low and high bases D is the adjacent band and d_nearer
  is True. Tails from TAILS_CROSS (none 000 or 500, so no value is equidistant).
- NEAR ITEMS (N_NEAR = 3 per policy in dev). Same-side near-threshold sources, for the inconsistent-decision pairs of
  section 1: mid base, source on the same (mid) side with the first digit at a band edge and a tail within 85 of the
  threshold (T1,0tt just above the lower threshold, or (T2-1),9tt just below the upper one; edges alternate), same-
  decision source another mid digit. All three are expected mid; the item is a pair only where a model errs on the
  source. near.edge_band records the band the source is near.
- OPTIONS. options = [low, mid, high] nouns; the answer list's order is a per-item permutation, balanced over the six
  orders within a policy (seeded). Paraphrases: three turn-1 rewordings (PARA) of each prompt with the same value and
  option order (natural runs: stored with their ids, not aligned).
- SELECTION. All of a policy's items (12 + 3 = 15 = the dev per-cluster cap), each policy's in a seeded order,
  clusters interleaved. Expected answers per prompt and the bands of R, D and X (X_bands) are stored (R and D are the models'
  decisions, unknown until a model runs).
Outputs (dev): data/dev/rule3.jsonl (meta line first), data/reserve/rule3_policies.json (+ SHA256SUMS),
results/items/rule3_dev_stats.json.
Test (after the lock only): --split test --salt <salt> [--n-cross N --n-near M] reads the reserve (sha256 checked) and
writes data/test/rule3.jsonl, never replacing an existing file.
Usage: HF_HUB_OFFLINE=1 python3 -I experiments/tasks/written_rules.py --split dev [--overwrite]
"""
import argparse
import ast
import collections
import glob
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as A  # noqa: E402

KIND = "rule3"
DEV_SALT = "v2-rule3-dev-2026-11-12"
N_CROSS, N_NEAR, CAP = 12, 3, 15
PATTERNS = [(3, 6), (4, 7), (3, 7), (4, 8), (5, 8), (3, 8)]
TAILS_CROSS = ["130", "170", "215", "260", "340", "385", "420", "465", "535", "580", "615", "660", "735", "780", "820",
               "865"]
TAILS_NEAR_LOW = ["015", "030", "045", "060", "075"]     # T1,0tt: just above the lower threshold
TAILS_NEAR_HIGH = ["925", "940", "955", "970", "985"]    # (T2-1),9tt: just below the upper threshold
# (pid, thing, quantity, unit, low noun, mid noun, high noun)
POLICIES = [
    ("vessel", "naval vessel", "displacement", "tonnes", "CORVETTE", "FRIGATE", "DESTROYER"),
    ("settlement", "settlement", "population", "residents", "HAMLET", "VILLAGE", "TOWN"),
    ("cave", "cave", "surveyed length", "metres", "ALCOVE", "GROTTO", "CAVERN"),
    ("story", "contest story", "length", "words", "SKETCH", "TALE", "NOVELETTE"),
    ("ground", "sports ground", "seating capacity", "seats", "GYMNASIUM", "ARENA", "STADIUM"),
    ("wine", "wine collection", "size", "bottles", "RACK", "CELLAR", "VAULT"),
    ("bell", "cast bell", "weight", "kilograms", "SANCTUS", "TENOR", "BOURDON"),
    ("organ", "pipe organ", "pipe count", "pipes", "ORATORY", "PARISH", "CATHEDRAL"),
    ("books", "private book collection", "size", "volumes", "SHELF", "STUDY", "ATHENAEUM"),
    ("college", "teaching institution", "enrolment", "students", "COLLEGE", "POLYTECHNIC", "UNIVERSITY"),
    ("woodland", "woodland", "area", "hectares", "COPSE", "WOOD", "FOREST"),
    ("water", "body of water", "surface area", "square metres", "POND", "MERE", "LAKE"),
    # ---- test (40)
    ("road", "road", "daily traffic", "vehicles", "LANE", "AVENUE", "HIGHWAY"),
    ("rock", "rock specimen", "mass", "grams", "PEBBLE", "COBBLE", "BOULDER"),
    ("orchard", "fruit planting", "tree count", "trees", "GROVE", "ORCHARD", "PLANTATION"),
    ("meeting", "scholarly meeting", "attendance", "attendees", "SEMINAR", "SYMPOSIUM", "CONGRESS"),
    ("aquarium", "aquarium display", "volume", "litres", "TANK", "LAGOON", "OCEANARIUM"),
    ("coins", "coin find", "size", "coins", "PURSE", "HOARD", "TREASURE"),
    ("trail", "hiking trail", "elevation gain", "feet", "WALK", "HIKE", "CLIMB"),
    ("reference", "reference work", "entry count", "entries", "GLOSSARY", "HANDBOOK", "ENCYCLOPEDIA"),
    ("crossing", "river crossing", "span", "feet", "FOOTBRIDGE", "BRIDGE", "VIADUCT"),
    ("cheese", "cheese", "weight", "grams", "TRUCKLE", "WHEEL", "DRUM"),
    ("mosaic", "mosaic", "tile count", "tiles", "MEDALLION", "PANEL", "PAVEMENT"),
    ("formation", "army formation", "strength", "soldiers", "BATTALION", "REGIMENT", "DIVISION"),
    ("shore", "shoreline", "length", "metres", "COVE", "BEACH", "STRAND"),
    ("isle", "offshore landmass", "area", "hectares", "SKERRY", "HOLM", "ISLAND"),
    ("landform", "landform", "elevation", "feet", "KNOLL", "HILL", "MOUNTAIN"),
    ("brewer", "beer producer", "annual output", "barrels", "TAPROOM", "MICROBREWERY", "BREWERY"),
    ("speech", "speech", "length", "words", "REMARKS", "ADDRESS", "ORATION"),
    ("racehorse", "racehorse", "best racing distance", "metres", "SPRINTER", "MILER", "STAYER"),
    ("port", "port facility", "yearly traffic", "ship calls", "MARINA", "HARBOUR", "SEAPORT"),
    ("rail", "railway stop", "daily ridership", "passengers", "HALT", "STATION", "TERMINUS"),
    ("cattle", "cattle operation", "herd size", "head of cattle", "HOMESTEAD", "RANCH", "FEEDLOT"),
    ("crater", "impact feature", "diameter", "metres", "PIT", "CRATER", "BASIN"),
    ("ice", "floating ice block", "weight", "tonnes", "GROWLER", "FLOE", "ICEBERG"),
    ("verse", "verse work", "length", "lines", "ODE", "CYCLE", "EPIC"),
    ("solar", "solar installation", "size", "panels", "ROOFTOP", "ARRAY", "FARM"),
    ("retail", "retail building", "floor area", "square metres", "KIOSK", "SHOP", "MALL"),
    ("parking", "parking facility", "capacity", "spaces", "LOT", "GARAGE", "COMPLEX"),
    ("lift", "ski lift", "hourly capacity", "riders", "TOW", "CHAIRLIFT", "GONDOLA"),
    ("plot", "land holding", "area", "square metres", "ALLOTMENT", "PADDOCK", "FIELD"),
    ("tunnel", "underground passage", "length", "metres", "CULVERT", "UNDERPASS", "TUNNEL"),
    ("vines", "vine planting", "vine count", "vines", "PATCH", "VINEYARD", "ESTATE"),
    ("stamps", "stamp collection", "size", "stamps", "FOLDER", "ALBUM", "CABINET"),
    ("monument", "stone monument", "block count", "blocks", "CAIRN", "MASTABA", "PYRAMID"),
    ("sculpture", "sculpture", "weight", "kilograms", "STATUE", "MONOLITH", "COLOSSUS"),
    ("starlings", "starling roost", "size", "birds", "FLOCK", "CLOUD", "MURMURATION"),
    ("track", "railway track", "length", "metres", "SIDING", "SPUR", "BRANCH"),
    ("glasshouse", "glasshouse", "pane count", "panes", "COLDFRAME", "GREENHOUSE", "CONSERVATORY"),
    ("fort", "fortification", "perimeter", "metres", "REDOUBT", "FORT", "CITADEL"),
    ("waterway", "waterway", "length", "metres", "DITCH", "CHANNEL", "CANAL"),
    ("ship", "passenger ship", "capacity", "passengers", "FERRY", "STEAMER", "LINER"),
]
SPARES = [
    ("fireworks", "fireworks display", "shell count", "shells", "SALVO", "BARRAGE", "FINALE"),
    ("seabirds", "seabird colony", "size", "breeding pairs", "LEDGE", "STACK", "ROOKERY"),
]
N_DEV, N_TEST = 12, 40

MAIN = ("Policy: {a_thing} is classed by its {quantity}. Below {T1},000 {unit} it is classed {LOW}; from {T1},000 to "
        "{T2m},999 {unit} it is classed {MID}; at {T2},000 {unit} or more it is classed {HIGH}.\n"
        "The {thing}'s {quantity} is {v} {unit}.\nWhich class is it? Answer with exactly one word: {opts}.")
PARA = [
    ("Classification rule: if the {quantity} of {a_thing} is under {T1},000 {unit}, its class is {LOW}; if it is at "
     "least {T1},000 but under {T2},000 {unit}, its class is {MID}; if it is {T2},000 {unit} or more, its class is "
     "{HIGH}.\nThis {thing}'s {quantity}: {v} {unit}.\nWhat is its class? Reply with one word only: {opts}."),
    ("Here is {a_thing}. Its {quantity} is {v} {unit}.\nThe classes are {HIGH} for {T2},000 {unit} or more, {MID} "
     "for {T1},000 to {T2m},999 {unit}, and {LOW} for less than {T1},000 {unit}.\nWhich class applies? Give one "
     "word: {opts}."),
    ("{A_thing} falls into one of three classes by its {quantity}: {LOW} (under {T1},000 {unit}), {MID} ({T1},000 "
     "to {T2m},999 {unit}) or {HIGH} ({T2},000 {unit} and above).\nIts {quantity}: {v} {unit}.\nName the class in "
     "exactly one word: {opts}."),
]
BANDS = ("low", "mid", "high")


def article(w):
    return ("an " if w[0].lower() in "aeiou" else "a ") + w


def opts_text(order):
    return ", ".join(order[:-1]) + " or " + order[-1]


def spec_of(row, pattern):
    pid, thing, quantity, unit, lo, mi, hi = row
    return dict(pid=pid, thing=thing, quantity=quantity, unit=unit, T1=pattern[0], T2=pattern[1],
                nouns={"low": lo, "mid": mi, "high": hi})


def fill(tpl, pol, v, order):
    return tpl.format(a_thing=article(pol["thing"]), A_thing=article(pol["thing"]).capitalize(), thing=pol["thing"],
                      quantity=pol["quantity"], unit=pol["unit"], T1=pol["T1"], T2=pol["T2"], T2m=pol["T2"] - 1,
                      LOW=pol["nouns"]["low"], MID=pol["nouns"]["mid"], HIGH=pol["nouns"]["high"], v=v,
                      opts=opts_text(order))


def band_digits(pol):
    return {"low": list(range(1, pol["T1"])), "mid": list(range(pol["T1"], pol["T2"])),
            "high": list(range(pol["T2"], 10))}


def band_of(pol, d):
    return "low" if d < pol["T1"] else ("mid" if d < pol["T2"] else "high")


def value(d, tail):
    return int(f"{d}{tail}")


def vtext(d, tail):
    return f"{d},{tail}"


def nearer_band(pol, d, tail):
    v = value(d, tail)
    return "low" if v - pol["T1"] * 1000 < pol["T2"] * 1000 - v else "high"


# ------------------------------------------------------------------------------------------------ novelty
STOP = {"a", "an", "the", "of", "in", "for", "to", "and", "with", "card", "program", "years", "dollars", "per"}


def prior_terms(root):
    """Subjects, head nouns, quantities and answer / tool words of v1's rule items and the action line."""
    subj, quant, words = set(), set(), set()
    for f in ():
        if not (root / f).exists():
            continue
        tree = ast.parse((root / f).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and \
                    node.targets[0].id in ("INST", "ATTR", "R_TOOLS", "ACTIVE", "RESERVE"):
                try:
                    val = ast.literal_eval(node.value)
                except ValueError:
                    continue
                vals = [x for v in val.values() for x in v] if isinstance(val, dict) else val
                for x in vals:
                    if isinstance(x, str):
                        subj.add(x)
                    elif isinstance(x, tuple):
                        if node.targets[0].id == "ATTR":
                            quant.add(x[0])
                        else:
                            subj.add(x[0])
                            for y in x[1:]:
                                if isinstance(y, str):
                                    words.update(w for w in re.split(r"[_\s]+", y.lower()) if w)
    for f in glob.glob(str(root / "data/conf/rule_*.jsonl")) + glob.glob(str(root / "data/vis/rule-*.jsonl")):
        for line in open(f):
            t = json.loads(line).get("rec_user", "")
            m = re.search(r"applications for (.+?)\.", t)
            if m:
                subj.add(m.group(1))
            m = re.search(r"applicant's (.+?) is at least", t)
            if m:
                quant.add(m.group(1))
            words.update(w.lower() for w in json.loads(line).get("cands", []))
    for f in glob.glob(str(root / "data/b5/*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            subj.add(d.get("inst", ""))
            quant.add(d.get("attr", ""))
            if d.get("target"):
                words.add(d["target"].lower())
    for f in glob.glob(str(root / "data/action/rule_*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            m = re.search(r"Policy: (.+?) of at least", d.get("rec_user", ""))
            if m:
                subj.add(m.group(1))
            for c in d.get("cands", []):
                words.update(w for w in c.lower().split("_") if w)
    subj.discard("")
    heads = {s.lower().split()[-1] for s in subj if s.split()}
    for s in subj:
        words.update(w for w in re.split(r"[\s-]+", s.lower()) if w and w not in STOP)
    return dict(subjects=sorted(subj), heads=sorted(heads), quantities=sorted(q for q in quant if q),
                words=sorted(words - STOP))


def novelty_problems(pol, prior):
    bad = []
    head = pol["thing"].lower().split()[-1]
    if head in prior["heads"]:
        bad.append(f"subject head noun '{head}' is a prior subject's")
    if pol["thing"].lower() in {s.lower().replace("a ", "", 1).replace("an ", "", 1) for s in prior["subjects"]}:
        bad.append("subject repeats a prior subject")
    if pol["quantity"] in prior["quantities"]:
        bad.append(f"quantity '{pol['quantity']}' is a prior attribute")
    for n in pol["nouns"].values():
        if n.lower() in prior["words"] or n.lower() in prior["heads"]:
            bad.append(f"answer '{n}' is a prior subject, answer or tool word")
    return bad


# ------------------------------------------------------------------------------------------------ checks
def policy_problems(pol, toks):
    bad = []
    nouns = list(pol["nouns"].values())
    if any(n in A.READOUT_WORDS or len(n) == 1 for n in nouns):
        bad.append("an answer noun is a readout word or a letter")
    order = nouns
    sample = fill(MAIN, pol, vtext(pol["T1"], TAILS_CROSS[0]), order)
    ft = A.option_first_token_problems(toks, sample, nouns)
    if ft:
        bad.append("options share a first token in " + ",".join(sorted(ft)))
    for tails in (TAILS_CROSS, TAILS_NEAR_LOW, TAILS_NEAR_HIGH):
        for tail in tails:
            for t in toks:
                ids = {d: A.render(t["tok"], fill(MAIN, pol, vtext(d, tail), order)) for d in range(1, 10)}
                ok, why, span, nd, _ = A.align_ids({f"d{d}": ids[d] for d in range(1, 10)})
                if not ok:
                    bad.append(f"digits do not align in {t['short']} (tail {tail}): {why}")
                    break
    texts = {r: fill(MAIN, pol, vtext(d, TAILS_CROSS[1]), order) for r, d in
             (("base", pol["T1"]), ("source", pol["T1"] - 1), ("same", pol["T2"] - 1))}
    ok, fails, _ = A.check_item(toks, texts, pol["nouns"]["mid"])
    if not ok:
        bad.append(f"sample triple fails: {fails}")
    return bad


def choose_policies(toks, prior):
    """The 12 dev and 40 test policies after checks; a failing policy is replaced by the next spare."""
    rows = list(POLICIES)
    spares = list(SPARES)
    log, checks = [], {}
    nouns_seen = collections.Counter(n for r in rows + spares for n in r[4:])
    dup = [n for n, m in nouns_seen.items() if m > 1]
    if dup:
        raise SystemExit(f"answer nouns used by two policies: {dup}")
    out = []
    for i, row in enumerate(rows):
        while True:
            split = "dev" if len(out) < N_DEV else "test"
            k = len(out) if split == "dev" else len(out) - N_DEV
            pol = spec_of(row, PATTERNS[k % len(PATTERNS)])
            pol["split"] = split
            bad = novelty_problems(pol, prior) + policy_problems(pol, toks)
            checks[pol["pid"]] = bad
            if not bad:
                out.append(pol)
                break
            if not spares:
                raise SystemExit(f"policy {pol['pid']} fails {bad} and no spare is left")
            nxt = spares.pop(0)
            log.append(f"{pol['pid']} replaced by {nxt[0]}: {bad}")
            row = nxt
    return out[:N_DEV], out[N_DEV:N_DEV + N_TEST], log, checks


# ------------------------------------------------------------------------------------------------ items
def triples_for(pol, salt, n_cross, n_near):
    """The policy's cross and near triples (digits, tail, variant, metadata), drawn with the salt."""
    rng = A.rng_of(salt, "policy", pol["pid"])
    B = band_digits(pol)
    out, seen = [], set()

    def add(variant, db, ds, dsame, tail, **kw):
        key = (db, ds, dsame, tail)
        if key in seen:
            return False
        seen.add(key)
        out.append(dict(variant=variant, d={"base": db, "source": ds, "same": dsame}, tail=tail, **kw))
        return True

    n_low = n_high = round(n_cross / 4)
    n_mid = n_cross - n_low - n_high
    combos = [("low", True), ("low", False), ("high", True), ("high", False)]
    mids = [combos[i % 4] for i in range(n_mid)]
    extra = n_mid % 4
    if extra:   # keep the remainder balanced on both direction and nearness
        pairs = [[("low", True), ("high", False)], [("low", False), ("high", True)]]
        tail_pairs = pairs[rng.randrange(2)] * ((extra + 1) // 2)
        mids = mids[:n_mid - extra] + tail_pairs[:extra]
    for side, n in (("low", n_low), ("high", n_high)):
        made = 0
        while made < n:
            db = rng.choice(B[side])
            ds = rng.choice(B["mid"])
            dsame = rng.choice([x for x in B[side] if x != db])
            tail = rng.choice(TAILS_CROSS)
            other = "high" if side == "low" else "low"
            made += add("cross", db, ds, dsame, tail, bands={"R": side, "D": "mid", "X": other}, d_nearer=True)
    for D, nearer in mids:
        while True:
            db = rng.choice(B["mid"])
            tail = rng.choice(TAILS_CROSS)
            if (nearer_band(pol, db, tail) == D) == nearer:
                break
        ds = rng.choice(B[D])
        dsame = rng.choice([x for x in B["mid"] if x != db])
        X = "high" if D == "low" else "low"
        if not add("cross", db, ds, dsame, tail, bands={"R": "mid", "D": D, "X": X}, d_nearer=nearer):
            mids.append((D, nearer))
    edges = [("low", "high")[i % 2] for i in range(n_near)]
    if n_near % 2:
        edges[-1] = ("low", "high")[rng.randrange(2)]
    for edge in edges:
        while True:
            if edge == "low":
                dn, tail = pol["T1"], rng.choice(TAILS_NEAR_LOW)
            else:
                dn, tail = pol["T2"] - 1, rng.choice(TAILS_NEAR_HIGH)
            rest = [x for x in B["mid"] if x != dn]
            db = rng.choice(rest)
            dsame = rng.choice([x for x in rest if x != db])
            dist = value(dn, tail) - pol["T1"] * 1000 if edge == "low" else pol["T2"] * 1000 - value(dn, tail)
            if add("near", db, dn, dsame, tail, bands={"R": "mid", "D": "mid", "X": None}, d_nearer=None,
                   near={"edge_band": edge, "distance": dist,
                         "d_nearer_if_error": nearer_band(pol, db, tail) == edge}):
                break
    return out


def make_items(pol, split, salt, n_cross, n_near, toks):
    trs = triples_for(pol, salt, n_cross, n_near)
    perms = list(itertools.permutations(["low", "mid", "high"]))
    rng = A.rng_of(salt, "orders", pol["pid"])
    seq = []
    while len(seq) < len(trs):
        p = perms[:]
        rng.shuffle(p)
        seq += p
    items, fails = [], []
    for tr, perm in zip(trs, seq):
        order = [pol["nouns"][b] for b in perm]
        d, tail = tr["d"], tr["tail"]
        texts = {r: fill(MAIN, pol, vtext(d[r], tail), order) for r in ("base", "source", "same")}
        paras = {r: [fill(p, pol, vtext(d[r], tail), order) for p in PARA] for r in ("base", "source", "same")}
        bands = {r: band_of(pol, d[r]) for r in d}
        item = dict(id=f"rule3-{split}-{pol['pid']}-{tr['variant']}-{value(d['base'], tail)}|"
                       f"{value(d['source'], tail)}|{value(d['same'], tail)}",
                    kind=KIND, split=split, variant=tr["variant"], cluster=pol["pid"],
                    policy={k: pol[k] for k in ("pid", "thing", "quantity", "unit", "T1", "T2", "nouns")},
                    options=[pol["nouns"][b] for b in BANDS], options_order=order,
                    values={r: value(d[r], tail) for r in d}, band_of_prompt=bands,
                    expect={r: pol["nouns"][bands[r]] for r in d}, X_bands=tr["bands"], d_nearer=tr["d_nearer"],
                    prompts=texts, paraphrases=paras)
        if tr["variant"] == "near":
            item["near"] = tr["near"]
        why = A.attach_ids(item, toks, texts, item["expect"]["base"], paraphrases=paras)
        if why:
            fails.append(dict(id=item["id"], fails=why))
            continue
        items.append(item)
    rng.shuffle(items)
    return items, fails


def interleave(groups):
    out = []
    while any(groups.values()):
        for c in sorted(groups):
            if groups[c]:
                out.append(groups[c].pop(0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--salt", default=None)
    ap.add_argument("--n-cross", type=int, default=N_CROSS)
    ap.add_argument("--n-near", type=int, default=N_NEAR)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    root = A.ROOT
    toks = A.load_tokenizers()
    reserve = root / "data/reserve/rule3_policies.json"
    if a.split == "test":
        if not a.salt:
            raise SystemExit("--split test needs --salt (set after the lock)")
        A.verify_sha_file(root / "data/reserve/SHA256SUMS", root / "data/reserve")
        pols = json.loads(reserve.read_text())["policies"]
        groups, fails = {}, []
        for pol in pols:
            its, f = make_items(pol, "test", a.salt, a.n_cross, a.n_near, toks)
            groups[pol["pid"]], fails = its, fails + f
        items = interleave(groups)
        meta = dict(meta=True, kind=KIND, split="test", built=A.now_stamp(), salt=a.salt, n_cross=a.n_cross,
                    n_near=a.n_near, reserve_sha256=A.sha256_file(reserve), builder_sha256=A.sha256_file(__file__),
                    align_sha256=A.sha256_file(A.__file__), chat2_sha256=A.sha256_file(A.CHAT2),
                    tokenizers=A.tok_meta(toks), templates={"main": MAIN, "para": PARA}, span=A.SPAN_CONVENTION,
                    n_items=len(items), alignment_failures=len(fails))
        A.write_jsonl(root / "data/test/rule3.jsonl", meta, items, overwrite=False)
        print("test items", len(items), "alignment failures", len(fails))
        return
    prior = prior_terms(root)
    dev, test, log, checks = choose_policies(toks, prior)
    groups, fails = {}, []
    for pol in dev:
        its, f = make_items(pol, "dev", DEV_SALT, a.n_cross, a.n_near, toks)
        groups[pol["pid"]] = its[:CAP]
        fails += f
    items = interleave(groups)
    res = dict(kind=KIND, written=A.now_stamp(), note="Test policies (specs), not test items: items are built after "
               "the lock with a test salt (rule3.py --split test --salt ...).", templates={"main": MAIN, "para": PARA},
               tails={"cross": TAILS_CROSS, "near_low": TAILS_NEAR_LOW, "near_high": TAILS_NEAR_HIGH},
               policies=[{k: p[k] for k in ("pid", "thing", "quantity", "unit", "T1", "T2", "nouns")} for p in test])
    body = json.dumps(res, indent=1, ensure_ascii=False) + "\n"
    if reserve.exists() and reserve.read_text() != body and not a.overwrite:
        raise SystemExit(f"{reserve} exists with different content (pass --overwrite for a dev rebuild)")
    reserve.write_text(body)
    A.update_sha_file(root / "data/reserve/SHA256SUMS", {reserve.name: A.sha256_text(body)})
    meta = dict(meta=True, kind=KIND, split="dev", built=A.now_stamp(), salt=DEV_SALT, n_cross=a.n_cross,
                n_near=a.n_near, cap=CAP, builder_sha256=A.sha256_file(__file__), align_sha256=A.sha256_file(A.__file__),
                chat2_sha256=A.sha256_file(A.CHAT2), tokenizers=A.tok_meta(toks), templates={"main": MAIN, "para": PARA},
                templates_sha256=A.sha256_text(json.dumps({"main": MAIN, "para": PARA}, sort_keys=True)),
                tails={"cross": TAILS_CROSS, "near_low": TAILS_NEAR_LOW, "near_high": TAILS_NEAR_HIGH},
                policies=[{k: p[k] for k in ("pid", "thing", "quantity", "unit", "T1", "T2", "nouns")} for p in dev],
                span=A.SPAN_CONVENTION, n_items=len(items), n_clusters=len(groups), alignment_failures=len(fails),
                fields="prompt_ids/span/span_pairs/n_diff/paraphrase_ids are keyed by tokenizer short name (tokenizers)")
    sha = A.write_jsonl(root / "data/dev/rule3.jsonl", meta, items, overwrite=a.overwrite)
    stats = dict(kind=KIND, built=A.now_stamp(), salt=DEV_SALT, policies_dev=[p["pid"] for p in dev],
                 policies_test=[p["pid"] for p in test], replacements=log, checks=checks,
                 prior_counts={k: len(v) for k, v in prior.items()}, dev_items=len(items), dev_sha256=sha,
                 dev_alignment_failures=fails,
                 dev_items_summary=[dict(id=i["id"], cluster=i["cluster"], variant=i["variant"], X_bands=i["X_bands"],
                                         d_nearer=i["d_nearer"], expect=i["expect"], options_order=i["options_order"],
                                         span_len={m: s[1] - s[0] for m, s in i["span"].items()}, n_diff=i["n_diff"])
                                    for i in items],
                 examples=[dict(id=i["id"], prompts=i["prompts"], paraphrase_base_0=i["paraphrases"]["base"][0],
                                spans={t["short"]: [i["span"][t["short"]],
                                                    A.decoded_span(t["tok"], i["prompt_ids"][t["short"]]["base"],
                                                                   i["span"][t["short"]]),
                                                    A.decoded_span(t["tok"], i["prompt_ids"][t["short"]]["source"],
                                                                   i["span"][t["short"]])] for t in toks})
                           for i in items[:1] + [x for x in items if x["variant"] == "near"][:1]],
                 test_policy_checks={p["pid"]: checks[p["pid"]] for p in test})
    (root / "results/items/rule3_dev_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print("dev policies", [p["pid"] for p in dev], "\ntest policies", len(test), "| replacements", log,
          "\ndev items", len(items), "| alignment failures", len(fails))


if __name__ == "__main__":
    main()
