import io, sys, tokenize
def loc(path):
    """Logical source lines: lines holding code, without blanks, comments and docstring-only lines."""
    lines = set()
    toks = list(tokenize.generate_tokens(io.StringIO(open(path).read()).readline))
    for i, t in enumerate(toks):
        if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            continue
        if t.type == tokenize.STRING and (i == 0 or toks[i-1].type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.NL)):
            continue
        for r in range(t.start[0], t.end[0] + 1):
            lines.add(r)
    return len(lines)
for p in sys.argv[1:]:
    print(p, loc(p))
