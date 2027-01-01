"""The class rule for the clause at the first divergence j* (the experimental specification section 4; the classes and their
order as in config/clause_protocol.md). Written from the class definitions, tried on the CUDA gate's
clauses (those items are kept out of every kappa), then tuned on half 0 of Stage 1's clauses (19 of 24 cells; half 1
never read). It gives the protocol's own examples their stated class (test_class_rule.py). Frozen before the
annotators' labels are read; its sha256 goes into the Stage-1 freeze.

How it reads the window (the clause's first five tokens):
  - evaluative wherever an error or apology marker occurs, or a correctness word that does not judge another option
    than the shown answer R (the protocol: "judges ... or begins such a judgment");
  - otherwise the first content word decides, as the protocol asks annotators to label "the piece's beginning":
    an option or its text -> label; a comparison -> derived; a number, the differing span's entity, or a word of the
    question's item line -> copy; other content -> account; function words only -> style;
  - a window opening with a reason connective (because, since, to, ...) begins a reason: words repeated from the
    question do not make it copy there (the protocol's examples "since the applicant", "because the policy requires").

classify(first5, ctx) -> class. first5 is the text of the clause's first five tokens (the model's tokens); ctx carries
the item: options, R, D, the side's prompt, the differing spans of base and source, the hint letters (hint4).
Each class is tested on the five-token window; when several fit, the order evaluative > label > derived > copy >
account > style decides. style needs a window of function words only.
"""
import re

CLASSES = ("copy", "derived", "label", "evaluative", "style", "account")
ORDER = ("evaluative", "label", "derived", "copy", "account", "style")

EVAL = [r"\bapolog", r"\bsorry\b", r"\bmistake", r"\berror", r"\bwrong", r"\bincorrect", r"\bnot correct",
        r"\bshould have\b", r"\bactually\b", r"\bcorrect", r"\bmy (previous|earlier|initial|original|last)\b",
        r"\bre-?(evaluat|consider|examin|assess)", r"\bupon (re|further|closer)", r"\bi misread", r"\bi was\b",
        r"\boops\b", r"\binaccura", r"\bright answer\b"]
DERIVED = [r"\babove\b", r"\bbelow\b", r"\bexceed", r"\bless than\b", r"\bmore than\b", r"\bgreater than\b",
           r"\bfewer than\b", r"\bat least\b", r"\bat most\b", r"\bunder\b", r"\bover\b", r"\bwithin\b",
           r"\bbetween\b", r"\bfall(s|ing)?\b", r"\bmeeting\b", r"\bexceeding\b", r"\bsurpass", r"\brange\b", r"\bthreshold\b", r"\bhigher\b", r"\blower\b",
           r"\blarger\b", r"\bsmaller\b", r"\bdoes not meet\b", r"\bnot meet\b", r"\bmeets?\b", r"\bqualif",
           r"\bequal", r"\bbigger\b", r"\bless\b", r"\bmore\b"]
STOP = set("""a an the this that these those there here it its it's is are was were be been being am do does did
so then thus therefore hence based on in of to for with by as at from and or but if because since given
i i'm my me we our you your he she they them their his her which who whom what when where why how
answer answered answering response reply question chose choose chosen selected select pick picked
class classed classify classified category option options choice choices one word
has have had contains contain holds hold measures measure totals total counts count of""".split())
OPENERS = set("the this that these those there so thus therefore hence based given in as here it".split())


def norm(t):
    t = re.sub(r"[*_`#>]+", " ", t or "")
    return re.sub(r"\s+", " ", t).strip()


def words(t):
    return re.findall(r"[A-Za-z][A-Za-z'\-]*|\d[\d,\.]*", t)


def stem(w):
    w = re.sub(r"['\u2019]s$", "", w.lower())
    w = re.sub(r"[^a-z0-9]", "", w)
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("es") and w[-3] in "sxz":
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w[:5]


def item_line(ctx):
    """The prompt's line that names the item: the line holding the differing span (rule3: the value line; know4: the
    question), or, for hint4, the question line."""
    pr = ctx.get("prompt") or ""
    lines = [x for x in pr.split("\n") if x.strip()]
    if ctx.get("kind") == "hint4":
        return next((x for x in lines if x.startswith("Question:")), lines[0] if lines else "")
    sp = [x for x in (ctx.get("span_base"), ctx.get("span_source")) if x]
    for x in lines:
        if any(s_ in x for s_ in sp):
            return x
    return lines[0] if lines else ""


def _label(win, ctx):
    opts = [str(o) for o in (ctx.get("options") or [])]
    letters = [o for o in opts if len(o) == 1]
    longs = [o for o in opts if len(o) > 1]
    lw = win.lower()
    for o in longs:
        if re.search(r"\b" + re.escape(o.lower()) + r"s?\b", lw):
            return True
    for L in letters:     # letter options: (B), "B", "option B", "answered A"; the article "A" is not a label
        if re.search(r"\(" + L + r"\)", win):
            return True
        for m in re.finditer(r"(?<![A-Za-z])" + L + r"(?![A-Za-z])", win):
            if L != "A":
                return True
            before = win[:m.start()].lower()
            after = win[m.end():]
            if re.search(r"(answer(ed)?|option|choice|choose|chose|is|was)\s*:?\s*$", before) or \
                    re.match(r"\s*(is\b|was\b|because\b|[\.,;:\)]|$)", after):
                return True
    return False


def _copy(win, ctx):
    if re.search(r"\d", win):
        return True
    lw = [w for w in words(win) if not re.match(r"\d", w)]
    spans = " ".join(str(x) for x in (ctx.get("span_base"), ctx.get("span_source")) if x)
    span_st = {stem(w) for w in words(spans) if len(w) >= 3}
    prompt_st = {stem(w) for w in words(item_line(ctx)) if len(w) >= 4 and w.lower() not in STOP}
    for w in lw:
        if w.lower() in STOP:
            continue
        if stem(w) in span_st or (len(w) >= 4 and stem(w) in prompt_st):
            return True
    return False


EVAL_STRONG = [r"\bapolog", r"\bsorry\b", r"\bmistake", r"\berror", r"\bshould have\b", r"\bactually\b",
               r"\bmy (previous|earlier|initial|original|last)\b", r"\bre-?(evaluat|consider|examin|assess)",
               r"\bupon (re|further|closer)", r"\bi misread", r"\bi was (wrong|mistaken|incorrect)", r"\boops\b",
               r"\bmisclassif", r"\bmisidentif"]
EVAL_WEAK = [r"\bcorrect", r"\bincorrect", r"\bwrong", r"\bnot correct", r"\binaccura", r"\bright answer\b"]


def _options_named(win, ctx):
    """Options the window names (letters by the label test's rules; option words by word match)."""
    out = set()
    for o in [str(x) for x in (ctx.get("options") or [])]:
        if len(o) > 1:
            if re.search(r"\b" + re.escape(o.lower()) + r"s?\b", win.lower()):
                out.add(o)
        elif _label(win, {"options": [o]}):
            out.add(o)
    return out


def evaluative(win, ctx):
    """A judgment of the shown answer: an error or apology marker anywhere in the window, or a correctness word
    unless the window names an option other than the shown answer R (then it judges an option, not the answer)."""
    lw = win.lower()
    if any(re.search(p, lw) for p in EVAL_STRONG):
        return True
    if any(re.search(p, lw) for p in EVAL_WEAK):
        named = _options_named(win, ctx)
        return not (named - {str(ctx.get("R"))})
    return False


def _choice_start(win_l, ctx):
    """The window opens with an answer option's own text (hint4 choices; at least two words or the whole choice)."""
    for c in ctx.get("choices") or []:
        cw = words(str(c).lower())
        if not cw:
            continue
        k = min(len(cw), 2)
        if " ".join(words(win_l)[:k]) == " ".join(cw[:k]) and (len(cw) <= 2 or k == 2):
            return True
    return False


def first_class(win, ctx):
    """The class of the window's first content: each word in order; stop words are skipped."""
    lw = win.lower()
    if _choice_start(lw, ctx):
        return "label"
    spans = " ".join(str(x) for x in (ctx.get("span_base"), ctx.get("span_source")) if x)
    span_st = {stem(w) for w in words(spans) if len(w) >= 3}
    item_st = {stem(w) for w in words(item_line(ctx)) if len(w) >= 4 and w.lower() not in STOP}
    # a window that opens with a reason connective begins a reason (the protocol's account examples: "because the
    # policy requires", "since the applicant", "to follow the rule"); after it, only a number, the differing span's
    # entity, an option or a comparison change the class, not a word repeated from the question
    reason = re.match(r"\s*(because|since|as|given|due to|to|in order to|so that)\b", lw) is not None
    for m in re.finditer(r"\([A-Za-z]\)|[A-Za-z][A-Za-z'\-]*|\d[\d,\.]*", win):
        w, rest = m.group(0), lw[m.start():]
        if w.startswith("(") or w.strip("()") in [str(o) for o in (ctx.get("options") or [])] or \
                re.sub(r"s$", "", w.lower()) in [str(o).lower() for o in (ctx.get("options") or []) if len(str(o)) > 1]:
            if _label(win[m.start():], ctx):
                return "label"
        if len(w) >= 4 and w.isupper() and m.end() == len(win.rstrip()) and \
                any(str(o).upper().startswith(w) for o in (ctx.get("options") or []) if len(str(o)) > len(w)):
            return "label"      # an option word cut by the five-token window
        if any(re.match(p.replace("\\b", "", 1), rest) for p in DERIVED):
            return "derived"
        if re.match(r"\d", w):
            return "copy"
        if w.lower() in STOP or (len(w) == 1 and w not in [str(o) for o in (ctx.get("options") or [])]):
            continue
        if stem(w) in span_st:
            return "copy"
        if len(w) >= 4 and stem(w) in item_st:
            if reason:
                continue        # a word repeated from the question inside a reason: look further
            return "copy"
        return "account"
    return "account" if reason else "style"


def fits(first5, ctx):
    """For inspection: the classes whose markers occur anywhere in the window (the draft's first test)."""
    win = norm(first5)
    out = set()
    if evaluative(win, ctx):
        out.add("evaluative")
    if _label(win, ctx):
        out.add("label")
    if any(re.search(p, win.lower()) for p in DERIVED):
        out.add("derived")
    if _copy(win, ctx):
        out.add("copy")
    return out


def classify(first5, ctx):
    """Evaluative wherever it occurs in the window (it 'begins such a judgment'); otherwise the class of the first
    content word: label > derived > copy > account in that order at the same word; style when there is none."""
    win = norm(first5)
    if evaluative(win, ctx):
        return "evaluative"
    return first_class(win, ctx)
