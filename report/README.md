# LaTeX 报告

## 编译

在仓库根执行:

```bash
uv run python report/make_code_shots.py
cd report
latexmk -xelatex -interaction=nonstopmode main.tex
```

或使用 `report/Makefile`:

```bash
make -C report pdf
```

产物: `report/main.pdf`.

## 内容

| 文件 | 内容 |
|---|---|
| `main.tex` | 报告正文 |
| `make_code_shots.py` | 从源码行范围生成代码截图 |
| `figures/` | 训练曲线、Q 值、轨迹、对比图与代码截图 |

## 注意

- 中文排版使用 `ctexart` + Noto CJK 字体; 需要 `xelatex`.
- `make_code_shots.py` 使用 Pillow, 已列入开发依赖.
- 报告中的数值来自 `docs/experiments.md` 与 `experiments/logs/2026-11-28_matrix/`; 修改实验后应同步更新正文表格.
- 姓名与学号在 `main.tex` 的 `\author{}` 中填写.
