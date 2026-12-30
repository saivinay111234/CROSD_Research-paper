"""
Build a publication-grade Microsoft Word (.docx) version of the CRSOD research paper
from paper/main.tex + paper/references.bib using Pandoc (for native OMML Word equations
and citeproc bibliography) + python-docx (for journal typography, booktabs tables, and
clean embedded 300-DPI figures).
"""

import os
import re
import subprocess
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT = "/home/antigravity/rank_slice_ad"
PAPER_DIR = os.path.join(ROOT, "paper")
MAIN_TEX = os.path.join(PAPER_DIR, "main.tex")
TMP_TEX = os.path.join(PAPER_DIR, "main_docx.tex")
OUT_DOCX = os.path.join(PAPER_DIR, "CRSOD_paper.docx")


# Exact resolved reference map matching compiled CRSOD_paper.pdf
REF_MAP = {
    "sec:intro": "1",
    "sec:related": "2",
    "sec:method": "3",
    "sec:step1": "3.1",
    "sec:step2": "3.2",
    "sec:step3": "3.3",
    "sec:step4": "3.4",
    "sec:missing_explain": "3.5",
    "sec:theory": "4",
    "sec:experiments": "5",
    "sec:exp_setup": "5.1",
    "sec:exp_adbench": "5.2",
    "sec:exp_4types": "5.3",
    "sec:exp_robustness": "5.4",
    "sec:exp_contam_miss": "5.5",
    "sec:exp_ablation": "5.6",
    "sec:exp_scale": "5.7",
    "sec:exp_explain": "5.8",
    "sec:discussion": "6",
    "sec:conclusion": "7",
    "app:per_dataset": "A",
    "fig:concept": "1",
    "fig:adbench_overview": "2",
    "fig:four_types": "3",
    "fig:robustness": "4",
    "fig:ablations": "5",
    "fig:scale_explain": "6",
    "tab:positioning": "1",
    "tab:adbench47": "2",
    "tab:subgroups": "3",
    "tab:four_types": "4",
    "tab:synthetic6": "5",
    "tab:invariance": "6",
    "tab:contam_miss": "7",
    "tab:ablation": "8",
    "tab:scalability": "9",
    "tab:case_studies": "10",
    "tab:app_auroc": "11",
    "tab:app_auprc": "12",
    "alg:crsod": "1",
    "thm:invariance": "1",
    "thm:null_noise": "2",
    "thm:separation": "3",
    "thm:consistency": "4",
    "eq:rank_counts": "(3.1)",
    "eq:marg_tails": "(3.2)",
    "eq:s_marg": "(3.3)",
    "eq:xi_nm": "(3.4)",
    "eq:bonferroni": "(3.5)",
    "eq:edge_weights": "(3.6)",
    "eq:stone_scaling": "(3.7)",
    "eq:width": "(3.8)",
    "eq:c_hat_cont": "(3.9)",
    "eq:c_hat_disc": "(3.10)",
    "eq:delta_s": "(3.11)",
    "eq:s_cond": "(3.12)",
    "eq:crsod_total": "(3.13)",
    "eq:sym_attr": "(3.14)",
    "eq:jeffreys": "(4.3)",
    "eq:excess_sep": "(4.4)",
    "eq:mse_rate": "(4.5)",
}


def strip_resizebox(tex: str) -> str:
    """Remove \\resizebox{\\textwidth}{!}{% ... } wrappers preserving inner tabular."""
    marker = r"\resizebox{\textwidth}{!}{"
    out = []
    i = 0
    while i < len(tex):
        idx = tex.find(marker, i)
        if idx == -1:
            out.append(tex[i:])
            break
        out.append(tex[i:idx])
        j = idx + len(marker)
        depth = 1
        start_inner = j
        while j < len(tex) and depth > 0:
            if tex[j] == "{" and (j == 0 or tex[j - 1] != "\\"):
                depth += 1
            elif tex[j] == "}" and (j == 0 or tex[j - 1] != "\\"):
                depth -= 1
            j += 1
        inner = tex[start_inner : j - 1]
        inner = inner.lstrip("% \t\n")
        if inner.endswith("%"):
            inner = inner[:-1]
        out.append(inner)
        i = j
    return "".join(out)


def preprocess_latex() -> str:
    with open(MAIN_TEX, "r", encoding="utf-8") as f:
        tex = f.read()

    # 1. Expand \input{table_app_*} inline
    for tname in ["table_app_auroc", "table_app_auprc"]:
        tpath = os.path.join(PAPER_DIR, f"{tname}.tex")
        with open(tpath, "r", encoding="utf-8") as tf:
            tcontent = tf.read()
        tex = tex.replace(f"\\input{{{tname}}}", tcontent)

    # 2. Switch PDF figures to 300-DPI PNG figures for crisp Word embedding
    tex = re.sub(r"(\.\./figures/fig[0-9a-zA-Z_]+)\.pdf", r"\1.png", tex)

    # 3. Strip \resizebox wrappers
    tex = strip_resizebox(tex)

    # 4. Expand custom macros so pandoc math & text parse 100% cleanly
    macro_replacements = [
        (r"\crsod{}", "CRSOD"),
        (r"\crsod", "CRSOD"),
        (r"\texorpdfstring{High-$d$}{High-d}", "High-$d$"),
        (r"\KL", r"D_{\mathrm{KL}}"),
        (r"\bx", r"\mathbf{x}"),
        (r"\bX", r"\mathbf{X}"),
        (r"\bu", r"\mathbf{u}"),
        (r"\cS", r"\mathcal{S}"),
        (r"\cB", r"\mathcal{B}"),
        (r"\cP", r"\mathcal{P}"),
        (r"\cD", r"\mathcal{D}"),
        (r"\cE", r"\mathcal{E}"),
        (r"\Prob", r"\mathbb{P}"),
        (r"\Var", r"\mathrm{Var}"),
        (r"\ind", r"\mathbb{I}"),
    ]
    # Replace macros ONLY inside document body so preamble definitions don't get mangled
    doc_split = tex.split(r"\begin{document}")
    preamble, body = doc_split[0], doc_split[1]

    for old, new in macro_replacements:
        body = body.replace(old, new)
    # Word-boundary safe \R and \E replacements inside body
    body = re.sub(r"\\R(?![a-zA-Z])", r"\\mathbb{R}", body)
    body = re.sub(r"\\E(?![a-zA-Z])", r"\\mathbb{E}", body)

    # 5. Clean title block into standard LaTeX \title / \author / \date + \maketitle
    title_block_re = re.compile(
        r"\\thispagestyle\{plain\}.*?\\begin\{abstract\}", re.DOTALL
    )
    clean_title_header = (
        r"\title{Conditional Rank-Slice Outlier Detection: Parameter-Free, Monotone-Invariant "
        r"Tabular Anomaly Detection via Nonparametric Copula Surprise}" + "\n"
        r"\author{[Author Name(s)] --- [Department / Institution Name, City, Country]}" + "\n"
        r"\date{December 29, 2026}" + "\n"
        r"\maketitle" + "\n\n"
        r"\begin{abstract}"
    )
    body = title_block_re.sub(lambda _: clean_title_header, body, count=1)
    body = body.replace(r"\noindent\rule{\textwidth}{0.5pt}", "")

    # 6. Replace \begin{algorithm}...\end{algorithm} with a clean readable pseudocode block
    alg_re = re.compile(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", re.DOTALL)
    clean_alg = r"""
\paragraph{Algorithm 1: CRSOD — Conditional Rank-Slice Outlier Detection (Zero Hyperparameters).}
\textbf{Require:} Reference data $\mathbf{X} \in \mathbb{R}^{n \times d}$; query batch $\mathbf{X}_{\mathrm{q}} \in (\mathbb{R} \cup \{\mathrm{NaN}\})^{n_q \times d}$. \\
\textbf{Ensure:} Outlier scores $S_{\mathrm{CRSOD}}(\mathbf{X}_{\mathrm{q}})$ and exact marginal/edge attributions.

\textbf{Phase 1: Fit on Reference Data $\mathbf{X}$}
\begin{enumerate}
    \item Subsample $n_{\mathrm{ref}} \leftarrow \min(n, 10{,}000)$; drop constant columns ($\mathrm{std} \le 10^{-12}$); set $d_{\mathrm{cand}} \leftarrow \min(d, 200)$.
    \item For each feature $j = 1, \dots, d$: sort column $j$ (deterministic random tie-break) to obtain permutation $\pi_j$ and sorted values $x_{(\cdot),j}$; compute mid-ranks $u_{\cdot,j}$, upper ranks $r_{\cdot,j}$, atom masses $\hat{p}_{\cdot,j}$, and exact $\mu_r(j)$.
    \item Set $m \leftarrow \mathrm{clip}(\lfloor n_{\mathrm{ref}}^{1/3}\rfloor, 1, 10)$, $M \leftarrow \mathrm{clip}(\lfloor n_{\mathrm{ref}}^{2/3}\rfloor, 16, 256)$, and $r \leftarrow \mathrm{clip}(\lfloor \sqrt{M}\rfloor, 2, \lfloor M/2\rfloor)$.
    \item Compute $\xi_{n,m}(j \to k)$ via Eq.~(3.4) over the top-$d_{\mathrm{cand}}$ rank-rich features, and compute Bonferroni threshold $\tau_{n,d}$ via Eq.~(3.5).
    \item Retain top-$K$ ($K=5$) partners $\mathcal{P}(k)$ with $\xi_{n,m}(j \to k) > \tau_{n,d}$ and normalized weights $w_{j \to k}$ via Eq.~(3.6).
    \item Set $\mathcal{D} \leftarrow \{k : \mathcal{P}(k) \neq \emptyset\}$ and $\gamma \leftarrow \sqrt{d_{\mathrm{cand}}/|\mathcal{D}|}$ if $|\mathcal{D}| > 0$ else $0$.
    \item For all directed edges $(j \to k) \in \mathcal{E}$: precompute sorted target mid-ranks inside half-overlapping rank-slices $\mathcal{S}_{j,s}$ (size $M$, stride $\lfloor M/2\rfloor$) and exact tie-block slices $\mathcal{B}_j(v)$ (count $\ge M$), plus leave-one-out typical log-density $\log \tilde{c}_{k|j}$ via Eqs.~(3.9)--(3.10).
\end{enumerate}

\textbf{Phase 2: Score Query $\mathbf{x} \in \mathbf{X}_{\mathrm{q}}$}
\begin{enumerate}
    \item For $k = 1, \dots, d$: if $x_k$ is observed, binary-search $x_{(\cdot),k}$ to obtain $L_k(\mathbf{x}), R_k(\mathbf{x}), u_k(\mathbf{x}), \hat{p}_k(\mathbf{x})$, and $s^{\mathrm{marg}}_k(\mathbf{x})$ via Eq.~(3.3).
    \item For all $(j \to k) \in \mathcal{E}$ with $x_j, x_k$ observed: locate tie-block $\mathcal{B}_j(x_j)$ or nearest-center rank-slice $\mathcal{S}_{j,s^*}(\mathbf{x})$ via binary search; compute $\hat{c}_{k|j}(\mathbf{x})$ via Eq.~(3.9) (continuous) or Eq.~(3.10) (discrete atom) and $\Delta s^{\mathrm{cond}}_{k|j}(\mathbf{x})$ via Eq.~(3.11).
    \item Aggregate $S_{\mathrm{CRSOD}}(\mathbf{x})$ via Eq.~(3.13) (with native observed-set rescaling if any $x_j$ is $\mathrm{NaN}$) and return $S_{\mathrm{CRSOD}}(\mathbf{x})$, $\{s^{\mathrm{marg}}_k(\mathbf{x})\}$, and $\{\Delta s^{\mathrm{cond}}_{k|j}(\mathbf{x})\}$.
\end{enumerate}
"""
    body = alg_re.sub(lambda _: clean_alg, body)

    # 7. Format Theorem, Remark, Proof environments cleanly for Pandoc
    thm_counter = [0]
    def repl_thm(m):
        thm_counter[0] += 1
        title = m.group(1) or ""
        inner = m.group(2).strip()
        hdr = f"\\paragraph{{Theorem {thm_counter[0]} ({title}).}}" if title else f"\\paragraph{{Theorem {thm_counter[0]}.}}"
        return f"\n{hdr} \\emph{{{inner}}}\n"

    # Match theorem blocks cleanly
    body = re.sub(
        r"\\begin\{theorem\}(?:\[(.*?)\])?(.*?)\\end\{theorem\}",
        lambda m: f"\n\\textbf{{Theorem {thm_counter.__setitem__(0, thm_counter[0]+1) or thm_counter[0]}"
                  + (f" ({m.group(1)})" if m.group(1) else "")
                  + ".} " + m.group(2).strip() + "\n",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r"\\begin\{remark\}(.*?)\\end\{remark\}",
        lambda m: "\n\\textbf{Remark 1.} " + m.group(1).strip() + "\n",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r"\\begin\{proof\}(.*?)\\end\{proof\}",
        lambda m: "\n\\textit{Proof.} " + m.group(1).strip() + " $\\square$\n",
        body,
        flags=re.DOTALL,
    )

    # 8. Resolve \eqref{...} and \ref{...} and strip \label{...}
    body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: REF_MAP.get(m.group(1), m.group(1)), body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: REF_MAP.get(m.group(1), m.group(1)), body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)

    # 9. Clean longtable headers/footers and tricky tabular column specs so Pandoc builds ALL 12 Word tables cleanly
    body = re.sub(r"\\endfirsthead.*?\\endlastfoot", "", body, flags=re.DOTALL)
    body = body.replace(r"\end{tabular}%", r"\end{tabular}")
    body = re.sub(r"@\{\\hspace\{[^}]*\}\}", "", body)
    body = body.replace(r"@{}", "")

    # Expand *{k}{c} inside tabular / longtable column specs
    body = re.sub(
        r"\\begin\{(tabular|longtable)\}\{([^}]+)\}",
        lambda m: f"\\begin{{{m.group(1)}}}{{{re.sub(r'\\*\\{(\\d+)\\}\\{([lcr])\\}', lambda k: k.group(2) * int(k.group(1)), m.group(2))}}}",
        body,
    )

    # Remove \multicolumn note rows at bottom of tabulars and place them as clean notes after the table
    def move_table_footnote(m):
        note = m.group(1)
        return "\\end{tabular}\n\n\\noindent\\textit{Note:} " + note
    body = re.sub(
        r"\\multicolumn\{[0-9]+\}\{[^}]*\}\{\\scriptsize\s*(.*?)\}\s*\n\\end\{tabular\}",
        move_table_footnote,
        body,
        flags=re.DOTALL,
    )

    # Convert longtable to table+tabular cleanly for Pandoc
    def fix_longtable(m):
        colspec = m.group(1)
        content = m.group(2)
        cap_m = re.search(r"\\caption\{(.*?)\}\s*\\\\", content, flags=re.DOTALL)
        cap_txt = cap_m.group(1) if cap_m else ""
        content = re.sub(r"\\caption\{.*?\}\s*\\\\", "", content, flags=re.DOTALL)
        return (
            "\\begin{table}[ht]\n"
            f"\\caption{{{cap_txt}}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n"
            + content
            + "\n\\end{tabular}\n\\end{table}\n"
        )
    body = re.sub(
        r"\\begin\{longtable\}\{([^}]+)\}(.*?)\\end\{longtable\}",
        fix_longtable,
        body,
        flags=re.DOTALL,
    )

    # Remove multirow wrappers and trim-arg cmidrules/multicolumns in headers cleanly
    body = re.sub(r"\\multirow\{[0-9]+\}\{\*\}\{([^}]+)\}", r"\1", body)
    body = re.sub(r"\\cmidrule\([^)]*\)\{[^}]+\}", "", body)
    body = re.sub(r"\\cmidrule\{[^}]+\}", "", body)
    body = re.sub(r"\\multicolumn\{(\d+)\}\{[^}]*c[^}]*\}\{", r"\\multicolumn{\1}{c}{", body)
    # Clean custom spacing commands
    body = body.replace(r"\clearpage", "")
    body = body.replace(r"\bibliographystyle{plainnat}", "")
    body = body.replace(r"\bibliography{references}", "\n\\section*{References}\n")
    body = re.sub(r"\\fontsize\{[^}]+\}\{[^}]+\}\\selectfont", "", body)
    body = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]+\}", "", body)
    body = body.replace(r"\begingroup", "").replace(r"\endgroup", "")

    # Simple clean preamble for pandoc
    simple_preamble = r"""\documentclass[11pt]{article}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
"""
    full_tex = simple_preamble + "\n\\begin{document}\n" + body
    with open(TMP_TEX, "w", encoding="utf-8") as f:
        f.write(full_tex)
    return TMP_TEX


def set_cell_border(cell, **kwargs):
    """Apply clean booktabs XML borders to a python-docx table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        edge_data = kwargs.get(edge)
        if edge_data:
            tag = f"w:{edge}"
            el = tcBorders.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                tcBorders.append(el)
            for k, v in edge_data.items():
                el.set(qn(f"w:{k}"), str(v))


def shade_cell(cell, color_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)
    run.font.name = "Georgia"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def polish_docx(path: str):
    doc = docx.Document(path)

    # Page setup: clean academic 0.8-inch margins & header/footer
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.80)
        sec.right_margin = Inches(0.80)
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.text = "Conditional Rank-Slice Outlier Detection (CRSOD)"
        hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if hdr.runs:
            hdr.runs[0].font.name = "Georgia"
            hdr.runs[0].font.size = Pt(8.5)
            hdr.runs[0].font.italic = True
            hdr.runs[0].font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        add_page_number_footer(sec)

    # Base typography
    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(5)

    # Style headings & title cleanly
    for p in doc.paragraphs:
        sname = p.style.name if p.style else ""
        if sname == "Title":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(6)
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(16)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif sname in ("Author", "Date"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Georgia"
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        elif sname == "Heading 1":
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(13)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        elif sname == "Heading 2":
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(11.2)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif sname in ("Caption", "Image Caption", "Table Caption"):
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            for r in p.runs:
                r.font.name = "Georgia"
                r.font.size = Pt(9.0)
                r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

    # Ensure all embedded images scale cleanly to page width (6.65 inches)
    for shape in doc.inline_shapes:
        max_w = Inches(6.65)
        if shape.width > max_w or shape.width < Inches(5.0):
            ratio = shape.height / float(shape.width)
            shape.width = max_w
            shape.height = int(max_w * ratio)

    # Style all tables with crisp publication booktabs borders
    none_b = {"val": "none"}
    thick_b = {"val": "single", "sz": "10", "space": "0", "color": "1E293B"}
    med_b = {"val": "single", "sz": "6", "space": "0", "color": "475569"}
    thin_b = {"val": "single", "sz": "4", "space": "0", "color": "CBD5E1"}

    for tbl in doc.tables:
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = True
        n_rows = len(tbl.rows)
        n_cols = len(tbl.columns)
        # Smaller crisp font for wide 12-15 column tables (Table 2, Appendix 47-dataset tables)
        if n_cols >= 12:
            fsize = Pt(6.5)
        elif n_cols >= 9:
            fsize = Pt(7.5)
        else:
            fsize = Pt(8.5)

        for r_idx, row in enumerate(tbl.rows):
            is_header = (r_idx == 0)
            is_last = (r_idx == n_rows - 1)
            for c_idx, cell in enumerate(row.cells):
                # Clean borders: booktabs style
                top_b = thick_b if is_header else (none_b if r_idx > 1 else med_b)
                bot_b = thick_b if is_last else (med_b if is_header else thin_b if n_rows <= 20 else none_b)
                set_cell_border(cell, top=top_b, bottom=bot_b, left=none_b, right=none_b)
                if is_header:
                    shade_cell(cell, "EFF6FF")
                elif r_idx % 2 == 0 and n_rows > 15:
                    shade_cell(cell, "F8FAFC")
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(1.5)
                    p.paragraph_format.space_after = Pt(1.5)
                    p.paragraph_format.line_spacing = 1.02
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.name = "Calibri"
                        r.font.size = fsize
                        if is_header:
                            r.font.bold = True
                            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    doc.save(path)


def main():
    print("1. Preprocessing LaTeX manuscript for Word conversion...")
    tmp = preprocess_latex()

    print("2. Running Pandoc with citeproc + native OMML Word equations...")
    cmd = [
        "pandoc",
        tmp,
        "--from=latex",
        "--to=docx",
        "--citeproc",
        f"--bibliography={os.path.join(PAPER_DIR, 'references.bib')}",
        f"--resource-path={PAPER_DIR}",
        "--number-sections",
        "-o",
        OUT_DOCX,
    ]
    res = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True)
    if res.returncode != 0:
        print("Pandoc STDERR:\n", res.stderr)
        raise RuntimeError(f"Pandoc exited with {res.returncode}")
    if res.stderr.strip():
        print("Pandoc notices:\n", res.stderr[:1200])

    print("3. Polishing Word typography, booktabs tables, margins, and 300-DPI figures...")
    polish_docx(OUT_DOCX)

    # Clean up temp preprocessed tex
    if os.path.exists(TMP_TEX):
        os.remove(TMP_TEX)

    # Quick audit of generated .docx
    d = docx.Document(OUT_DOCX)
    full_txt = "\n".join(p.text for p in d.paragraphs)
    sz = os.path.getsize(OUT_DOCX)
    print(f"\n=== WORD (.docx) VERIFICATION ===")
    print(f"Output:     {OUT_DOCX} ({sz / 1024:.1f} KB)")
    print(f"Paragraphs: {len(d.paragraphs)}")
    print(f"Tables:     {len(d.tables)}")
    print(f"Figures:    {len(d.inline_shapes)}")
    print(f"Unresolved '??':        {full_txt.count('??')}")
    print(f"Stray '\\ref' / '\\cite': {full_txt.count(chr(92) + 'ref')} / {full_txt.count(chr(92) + 'cite')}")
    print(f"References present:     {'Chatterjee' in full_txt and 'ADBench' in full_txt}")


if __name__ == "__main__":
    main()
