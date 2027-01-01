"""Write each paragraph of a .tex file on one line, so that an editor that wraps long lines (Overleaf) shows plain
paragraphs.

TeX reads the end of a line as a space, so joining two lines with one space changes nothing in the output, provided
the first line has no comment and neither line is inside a picture, a table, display mathematics or verbatim text.
Those lines are left as they are. So are lines that begin with a command that sets the structure (\\begin, \\label,
\\section, \\item and the like), which stay on their own lines; the text that continues them joins them.

The generators of the paper's tables and figures pass their output through reflow(), so the files they write match
the files in the paper.

    python3 paper/texflow.py FILE...     rewrite the files in place
"""
import re
import sys

# environments whose lines keep their own breaks
KEEP = {'tikzpicture', 'tabular', 'tabular*', 'tabularx', 'array', 'verbatim', 'lstlisting', 'equation', 'equation*',
        'align', 'align*', 'alignat', 'alignat*', 'gather', 'gather*', 'multline', 'multline*', 'displaymath',
        'algorithmic', 'axis', 'scope', 'pgfonlayer', 'cases', 'aligned', 'split'}
# commands that may begin a line of running text
INLINE = {'emph', 'cite', 'citep', 'citet', 'citealt', 'citeauthor', 'ans', 'ref', 'eqref', 'Cref', 'cref', 'autoref',
          'textbf', 'textit', 'texttt', 'textsc', 'textsf', 'textrm', 'mathrm', 'psi', 'sigma', 'tilde', 'varepsilon',
          'bigl', 'bigr', 'S', 'ldots', 'dots', 'url', 'href', 'footnote', 'textcolor', 'color', 'hl', 'mbox',
          'ensuremath', 'noindent', 'textsuperscript', 'textsubscript'}
# commands that open a line which the following running text may join
OPENS = {'item', 'caption', 'paragraph'}
BEGIN = re.compile(r'\\begin\{([^}]*)\}')
OPEN_DISPLAY = re.compile(r'(?<!\\)(?:\\\\)*\\\[')     # \[ , not the [ after a line break \\
CLOSE_DISPLAY = re.compile(r'(?<!\\)(?:\\\\)*\\\]')
END = re.compile(r'\\end\{([^}]*)\}')


def _comment(line):
    """True if the line has a % that starts a comment."""
    return re.search(r'(?<!\\)(?:\\\\)*%', line) is not None


def _lead(line):
    """The command a line starts with ('' for text, None for a non-letter command such as \\\\ or \\[)."""
    s = line.lstrip()
    if not s.startswith('\\'):
        return ''
    m = re.match(r'\\([A-Za-z]+)', s)
    if m:
        return m.group(1)
    return '' if s[1:2] in '(%&$#_\'"`,^~ ' else None


def _text(line, opens):
    lead = _lead(line)
    if line.strip() == '' or line.lstrip().startswith('%') or lead is None:
        return False
    return lead == '' or lead in INLINE or (opens and lead in OPENS)


def reflow(src):
    lines = src.split('\n')
    start = 0
    for i, l in enumerate(lines):
        if '\\begin{document}' in l:
            start = i + 1
            break
    out = lines[:start]
    depth = 0          # depth inside KEEP environments and \[ \]
    prev_joinable = False
    for line in lines[start:]:
        begins = [e for e in BEGIN.findall(line) if e in KEEP]
        ends = [e for e in END.findall(line) if e in KEEP]
        opened, closed = len(OPEN_DISPLAY.findall(line)), len(CLOSE_DISPLAY.findall(line))
        display = opened - closed
        inside = depth > 0 or begins or ends or opened or closed
        if not inside and prev_joinable and _text(line, opens=False):
            out[-1] = out[-1].rstrip() + ' ' + line.strip()
        else:
            out.append(line)
        last = out[-1]
        prev_joinable = (not inside and _text(last, opens=True) and not _comment(last)
                         and not last.rstrip().endswith('\\\\'))
        depth += len(begins) - len(ends) + display
        depth = max(depth, 0)
    return '\n'.join(out)


if __name__ == '__main__':
    for f in sys.argv[1:]:
        s = open(f).read()
        t = reflow(s)
        if t != s:
            open(f, 'w').write(t)
            print(f'{f}: {s.count(chr(10))} -> {t.count(chr(10))} lines')
