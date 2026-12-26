#!/usr/bin/env python3
"""
build_manuscript.py — builds docs/manuscript.pdf from docs/manuscript.tex with latexmk, and a
Word copy (docs/manuscript.docx) and a Markdown copy (docs/manuscript.md) of the
same source with pandoc.

manuscript.tex is the only source. For the copies, citations, cross references, section,
table, and figure numbers are written out as in the PDF, and the PNG figures are used.

Needs a LaTeX installation with REVTeX 4.2, latexmk with Perl, and pandoc.
Usage: python build_manuscript.py
"""
import argparse
import os
import re
import subprocess
import zipfile

DOCS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs'))
ROMAN = ('', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII')


def argument(s, i):
    """Text of the {...} group that starts at s[i], and the position after it."""
    depth = 0
    for j in range(i, len(s)):
        depth += {'{': 1, '}': -1}.get(s[j], 0) * (s[j - 1] != '\\')
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ValueError(s[i:i + 60])


def ranges(numbers):
    """[1, 2, 3, 5] -> '1-3,5' (en dash)."""
    n, out = sorted(numbers), []
    while n:
        k = 1
        while k < len(n) and n[k] == n[0] + k:
            k += 1
        out += [f'{n[0]}--{n[k - 1]}'] if k > 2 else [str(x) for x in n[:k]]
        n = n[k:]
    return out


def plain_latex(s, labels):
    """REVTeX source -> LaTeX that pandoc reads completely, with all numbers written out."""
    head, body = s.split(r'\begin{document}')
    body, bib = body.split(r'\begin{thebibliography}{99}')
    items = re.findall(r'\\bibitem\{(\w+)\}\s*(.*)', bib)
    number = {k: i for i, (k, _) in enumerate(items, 1)}
    body = body.replace(r'\pB', r'p--\textsuperscript{11}B').replace(r'\!', ' ')   # pandoc: empty base, empty integrand
    body = re.sub(r'\\bar\s*([A-Z])', r'\\overline{\1}', body)

    def cite(m):
        return ranges(number[k.strip()] for k in m.group(1).split(','))

    body = re.sub(r'\\cite\{([^}]*)\}', lambda m: r'\textsuperscript{' + ','.join(cite(m)) + '}', body)
    body = re.sub(r'Refs\.~\\onlinecite\{([^},]*)\} and \\onlinecite\{([^}]*)\}',
                  lambda m: f'Refs.~{number[m.group(1)]} and {number[m.group(2)]}', body)

    def inline(m):
        r = cite(m)
        return ', '.join(r[:-1]) + (', and ' if len(r) > 2 else ' and ' if len(r) > 1 else '') + r[-1]
    body = re.sub(r'\\onlinecite\{([^}]*)\}', inline, body)
    body = re.sub(r'\\label\{(eq:[^}]*)\}', lambda m: rf'\qquad({labels[m.group(1)]})', body)
    # equation numbers belong to the last line of split equations
    body = re.sub(r'\\end\{split\}\s*(\\qquad\(\w+\))', r'\1\\end{split}', body)
    body = re.sub(r'(\n\\qquad\(\w+\))', lambda m: m.group(1).strip(), body)
    body = re.sub(r'\\ref\{([^}]*)\}', lambda m: labels[m.group(1)].replace(r'\,', '~'), body)
    body = re.sub(r'\\begin\{multline\}(.*?)\\qquad(\(\w+\))(.*?)\\end\{multline\}',
                  lambda m: r'\begin{equation}\begin{split}' + m.group(1).replace(r'\\', r'\\&{}')
                  + m.group(3) + r'\qquad' + m.group(2) + r'\end{split}\end{equation}', body, flags=re.S)

    body = re.sub(r'\$\^\{?(-?)(\d+)\}?\$',                          # superscripts without a base
                  lambda m: r'\textsuperscript{' + ('\u2212' if m.group(1) else '') + m.group(2) + '}', body)

    # section numbers
    counter, out, i = [0, 0], [], 0
    appendix = False
    for m in re.finditer(r'\\(appendix\b|(?:sub)?section(\*?))', body):
        out.append(body[i:m.start()])
        i = m.end()
        if m.group(1).startswith('appendix'):
            appendix, counter = True, [0, 0]
            continue
        title, i = argument(body, i)
        if not m.group(2):
            if m.group(1).startswith('sub'):
                counter[1] += 1
                title = f'{chr(64 + counter[1])}. {title}'
            else:
                counter = [counter[0] + 1, 0]
                title = f'Appendix {chr(64 + counter[0])}: {title}' if appendix else f'{ROMAN[counter[0]]}. {title}'
        out.append('\\' + m.group(1).rstrip('*') + '{' + title + '}')
    body = ''.join(out) + body[i:]

    # floats
    for env, word in (('figure', 'FIG.'), ('table', 'TABLE')):
        def number_caption(m):
            block = m.group(0)
            n = labels[re.search(r'\\label\{([^}]*)\}', block).group(1)]
            return block.replace(r'\caption{', rf'\caption{{{word} {n}. ', 1)
        body = body.replace(f'{{{env}*}}', f'{{{env}}}')
        body = re.sub(rf'\\begin\{{{env}\}}.*?\\end\{{{env}\}}', number_caption, body, flags=re.S)

    def move_notes(m):                                               # table notes follow the table
        block, notes = m.group(0), []
        while n := re.search(r'\\footnotetext\[(\d)\]\{', block):
            text, j = argument(block, n.end() - 1)
            notes.append(rf'\textsuperscript{{{chr(96 + int(n.group(1)))}}}{text}')
            block = block[:n.start()] + block[j:]
        return block + ''.join(f'\n\n{x}\n' for x in notes)
    body = re.sub(r'\\begin\{table\}.*?\\end\{table\}', move_notes, body, flags=re.S)
    body = re.sub(r'\\footnotemark\[(\d)\]', lambda m: rf'\textsuperscript{{{chr(96 + int(m.group(1)))}}}', body)

    def second_rule(m):                                             # pandoc keeps only the rule below the header
        head, rule, rows = m.group(0).partition(r'\colrule')
        empty = ' & ' * len(re.findall(r'(?<!\\)&', rows.split(r'\\')[0])) + r' \\'
        return head + rule + rows.replace(r'\colrule', empty)
    body = re.sub(r'\\begin\{table\}.*?\\end\{table\}', second_rule, body, flags=re.S)
    body = body.replace(r'\begin{ruledtabular}', '').replace(r'\end{ruledtabular}', '').replace(r'\colrule', r'\hline')
    body = re.sub(r'\\cline\{[^}]*\}', '', body)
    body = re.sub(r'\{(fig\w+)\.pdf\}', r'{../figures/\1.png}', body)

    # front and back matter
    body = re.sub(r'\\thanks\{[^}]*\}|\\email\{\\mbox\{[^}]*\}\}|\\date\{[^}]*\}|\\label\{[^}]*\}', '', body)
    body = re.sub(r'\\author\{([^}]*(?:\{[^}]*\})?[^}]*)\}\s*\\affiliation\{(.*?)\}\n', r'\\author{\1 \\\\ \2}\n', body)
    body = re.sub(r'\\keywords\{([^}]*)\}\s*\\maketitle', r'\\maketitle\n\n\\textit{Keywords:} \1', body)
    body = body.replace(r'\begin{acknowledgments}', r'\section{Acknowledgments}').replace(r'\end{acknowledgments}', '')
    refs = '\n'.join(rf'\item {t}' for _, t in items)
    macros = '\n'.join(re.findall(r'\\newcommand.*', head))
    return ('\\documentclass{article}\n' + macros + '\n' + r'\begin{document}' + body
            + '\\section{References}\n\\begin{enumerate}\n' + refs + '\n\\end{enumerate}\n\\end{document}\n')


def for_word(s):
    """Split equations without alignment marks, which LibreOffice prints as "&"."""
    return re.sub(r'\\begin\{split\}(.*?)\\end\{split\}',
                  lambda m: r'\begin{gathered}' + re.sub(r'(?<!\\)&(\{\})?', '', m.group(1)) + r'\end{gathered}', s, flags=re.S)


def for_markdown(s):
    """Captions as paragraphs and no cells over several columns, so that pandoc writes no HTML,
    in which GitHub does not show formulas."""
    def float_(m):
        block = re.sub(r'\\multicolumn\{(\d+)\}\{c\}\{([^}]*(?:\{[^}]*\})?[^}]*)\}',
                       lambda c: c.group(2) + ' & ' * (int(c.group(1)) - 1), m.group(2))
        i = block.index(r'\caption{')
        text, j = argument(block, i + 8)
        if m.group(1) == 'table':
            return f'\n\n{text}\n\n' + r'\begin{table}' + block[:i] + block[j:] + r'\end{table}'
        return f'\n\n{block[:i].strip()}\n\n{text}\n\n'
    return re.sub(r'\\begin\{(table|figure)\}(.*?)\\end\{\1\}', float_, s, flags=re.S)


def format_word(path, width=9360):
    """Column widths in proportion to the longest cell, up to 36 characters (pandoc makes all
    columns equal), small type in wide tables, and a serif font that is installed everywhere."""
    with zipfile.ZipFile(path) as z:
        files = [(i, z.read(i)) for i in z.infolist()]

    def fit(m):
        t, n = m.group(0), m.group(0).count('<w:gridCol')
        size = [1] * n
        for row in re.findall(r'<w:tr>.*?</w:tr>', t, re.S):
            c = 0
            for cell in re.findall(r'<w:tc>.*?</w:tc>', row, re.S):
                span = int((re.findall(r'<w:gridSpan w:val="(\d+)"', cell) or [1])[0])
                if span == 1:
                    size[c] = max(size[c], min(36, len(''.join(re.findall(r'<[wm]:t[^>]*>([^<]*)', cell)))))
                c += span
        cols = ''.join(f'<w:gridCol w:w="{width * (k + 6) / (sum(size) + 6 * n):.0f}" />' for k in size)
        t = re.sub(r'<w:tblGrid>.*?</w:tblGrid>', f'<w:tblGrid>{cols}</w:tblGrid>', t, flags=re.S)
        if n > 8:
            small = '<w:rPr><w:sz w:val="15" /></w:rPr>'
            t = t.replace('<w:r><w:t', f'<w:r>{small}<w:t').replace('<m:r><m:t', f'<m:r>{small}<m:t')
            t = re.sub(r'(<m:r><m:rPr>.*?</m:rPr>)(<m:t)', rf'\1{small}\2', t)
            t = t.replace('<w:tblLook', '<w:tblCellMar><w:left w:w="40" w:type="dxa" /><w:right w:w="40" w:type="dxa" />'
                          '</w:tblCellMar><w:tblLook', 1)
        return t

    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for info, data in files:
            if info.filename == 'word/document.xml':
                data = re.sub(r'<w:tbl>.*?</w:tbl>', fit, data.decode('utf-8'), flags=re.S).encode('utf-8')
            elif info.filename.startswith('word/theme/'):
                data = re.sub(rb'(<a:latin typeface=")Aptos[^"]*"', rb'\1Times New Roman"', data)
            z.writestr(info, data)


def run(*command, **options):
    """Runs a program in docs/; its output is shown if it fails."""
    r = subprocess.run(command, cwd=DOCS, encoding='utf-8', errors='replace', capture_output=True, **options)
    if r.returncode:
        raise SystemExit(f'{command[0]}: exit code {r.returncode}\n{r.stdout}{r.stderr}')
    return r


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run('latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', '-quiet', 'manuscript.tex')
    with open(os.path.join(DOCS, 'manuscript.aux'), encoding='utf-8') as fh:
        labels = dict(re.findall(r'\\newlabel\{([^}]*)\}\{\{([^}]*)\}', fh.read()))
    with open(os.path.join(DOCS, 'manuscript.tex'), encoding='utf-8') as fh:
        text = plain_latex(fh.read(), labels)
    for out, options in (('manuscript.docx', []), ('manuscript.md', ['-t', 'gfm+tex_math_dollars', '--wrap=none'])):
        copy = for_word(text) if out.endswith('.docx') else for_markdown(text)
        r = run('pandoc', '-f', 'latex', '-s', '--resource-path=.', *options, '-o', out, input=copy)
        if out.endswith('.docx'):
            format_word(os.path.join(DOCS, out))
        print(f'  -> {out}' + (f'\n{r.stderr.strip()}' if r.stderr.strip() else ''))
    subprocess.run(['latexmk', '-c', '-quiet', 'manuscript.tex'], cwd=DOCS, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
