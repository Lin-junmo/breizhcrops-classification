# 论文 LaTeX 工作区

本目录包含当前论文正文、参考文献、样式和正文引用的图件。当前章节为：引言、研究区与数据集、研究方法、实验结果与讨论、结论（`04` 已删除，`06` 已恢复）。

## 编译

在 `paper/` 目录运行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error \
  -outdir=build main.tex
```

输出为 `paper/build/main.pdf`；`build/` 不进入 Git。

## 目录

```text
main.tex
references.bib
chapters/   # 当前正文
figures/    # 正文实际引用的图
styles/     # 页面、字体和宏包设置
```

## 说明

- 文档类为 `ctexart`，使用 XeLaTeX 和 Fandol 字体；
- 参考文献使用 `biblatex + biber`；
- 当前 `main.tex` 末尾保留 `\nocite{breizhcrops2020}`，正式定稿可按真实引用决定是否保留；
- 论文图件由原实验流程生成，release 中只保留正文使用的图。
