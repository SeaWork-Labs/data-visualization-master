#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

STYLES: Dict[str, Dict[str, Any]] = {
    "editorial": {"bg":"#F7F4EE","card":"#FFFDF8","text":"#262626","muted":"#77706A","accent":"#8B3A3A","grid":"#DED8CF","palette":["#7A4E48","#3E5966","#A7864C","#5E6B55"]},
    "business": {"bg":"#F5F7FA","card":"#FFFFFF","text":"#1F2937","muted":"#6B7280","accent":"#2563EB","grid":"#E5E7EB","palette":["#2563EB","#0F766E","#D97706","#7C3AED"]},
    "finance": {"bg":"#F2F4F1","card":"#FFFFFF","text":"#1F2937","muted":"#667085","accent":"#2F5D50","grid":"#D7DDD8","palette":["#2F5D50","#536878","#9A6A34","#6F7A4C"]},
    "executive": {"bg":"#F4F5F7","card":"#FFFFFF","text":"#111827","muted":"#6B7280","accent":"#111827","grid":"#E5E7EB","palette":["#111827","#4B5563","#9CA3AF","#2563EB"]},
    "academic": {"bg":"#FAFAF8","card":"#FFFFFF","text":"#1F2933","muted":"#667085","accent":"#28536B","grid":"#D9E0E5","palette":["#28536B","#527A8B","#7B5E57","#68805F"]},
    "minimal": {"bg":"#FFFFFF","card":"#FFFFFF","text":"#111111","muted":"#666666","accent":"#111111","grid":"#E9E9E9","palette":["#111111","#444444","#777777","#AAAAAA"]},
    "dark": {"bg":"#12161C","card":"#1C222B","text":"#EEF2F6","muted":"#A8B0BB","accent":"#7DD3FC","grid":"#38424F","palette":["#7DD3FC","#A7F3D0","#FDE68A","#C4B5FD"]},
    "dashboard": {"bg":"#EEF2F6","card":"#FFFFFF","text":"#172033","muted":"#6B7280","accent":"#4F46E5","grid":"#E2E8F0","palette":["#4F46E5","#0EA5E9","#10B981","#F59E0B"]},
    "warm": {"bg":"#FFF8F2","card":"#FFFDFB","text":"#3B302B","muted":"#7B6E66","accent":"#C45A2A","grid":"#EADACD","palette":["#C45A2A","#6B7C5C","#6C758E","#B48A3A"]},
    "monochrome": {"bg":"#F3F3F3","card":"#FFFFFF","text":"#171717","muted":"#666666","accent":"#171717","grid":"#D2D2D2","palette":["#171717","#444444","#777777","#AAAAAA"]},
    "public-sector": {"bg":"#F5F7F8","card":"#FFFFFF","text":"#23313B","muted":"#64727C","accent":"#245B73","grid":"#D7E0E5","palette":["#245B73","#5A7D8B","#7C6F4F","#66795C"]},
    "product": {"bg":"#F8F9FB","card":"#FFFFFF","text":"#202532","muted":"#717887","accent":"#5B4BFF","grid":"#E5E7EF","palette":["#5B4BFF","#0E9F9A","#F59E0B","#E84A7A"]},
    "scientific": {"bg":"#F8FAFC","card":"#FFFFFF","text":"#203040","muted":"#687786","accent":"#27607F","grid":"#D8E1E8","palette":["#27607F","#4A829B","#8A6B4E","#647C62"]},
}


def load_data(path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(p, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError("CSV 编码无法识别")
    if ext == ".tsv":
        return pd.read_csv(p, sep="\t")
    if ext == ".txt":
        return pd.read_csv(p, sep=None, engine="python")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p, sheet_name=sheet if sheet is not None else 0)
    if ext == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            obj = obj.get("data", [obj])
        return pd.DataFrame(obj)
    raise ValueError(f"不支持的输入格式: {ext}")


def infer_datetime_columns(df: pd.DataFrame) -> List[str]:
    found: List[str] = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found.append(c)
            continue
        if s.dtype == object:
            sample = s.dropna().head(200)
            if len(sample) >= 5:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.85:
                    found.append(c)
    return found


def is_identifier_like(name: str, s: pd.Series) -> bool:
    lower = str(name).lower()
    hints = ("id", "code", "编号", "编码", "订单号", "客户号", "商品号", "邮编", "序号")
    if any(h in lower for h in hints):
        return True
    n = s.nunique(dropna=True)
    return len(s) > 20 and n / max(len(s), 1) > 0.98


def profile(df: pd.DataFrame) -> Dict[str, Any]:
    dt = infer_datetime_columns(df)
    numeric = [c for c in df.select_dtypes(include=np.number).columns if not is_identifier_like(str(c), df[c])]
    ids = [c for c in df.columns if is_identifier_like(str(c), df[c])]
    categorical = [c for c in df.columns if c not in numeric and c not in dt and c not in ids]
    details: Dict[str, Any] = {}
    for c in df.columns:
        s = df[c]
        d: Dict[str, Any] = {
            "dtype": str(s.dtype),
            "missing_rate": round(float(s.isna().mean()), 4),
            "unique": int(s.nunique(dropna=True)),
        }
        if c in numeric:
            z = pd.to_numeric(s, errors="coerce").dropna()
            if len(z):
                d.update({"min": float(z.min()), "max": float(z.max()), "median": float(z.median())})
        details[str(c)] = d
    return {
        "rows": len(df), "columns": len(df.columns), "numeric": numeric,
        "categorical": categorical, "datetime": dt, "identifier_like": ids,
        "duplicate_rows": int(df.duplicated().sum()), "columns_detail": details,
    }


def quality_issues(df: pd.DataFrame) -> List[str]:
    issues: List[str] = []
    if df.empty:
        issues.append("数据为空")
    if pd.Index(df.columns).duplicated().any():
        issues.append("存在重复列名")
    if df.duplicated().sum() > 0:
        issues.append(f"存在 {int(df.duplicated().sum())} 行重复记录")
    for c in df.select_dtypes(include=np.number).columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if np.isinf(s.dropna().astype(float)).any():
            issues.append(f"字段 {c} 含 Infinity")
        name = str(c)
        if "%" in name and s.notna().any() and s.max() > 100:
            issues.append(f"字段 {c} 疑似百分比但存在超过 100 的值")
    for c in infer_datetime_columns(df):
        parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
        if parsed.notna().mean() < 0.95:
            issues.append(f"日期字段 {c} 存在较多无法解析的值")
    return issues


def pick(cols: List[str], hints: List[str]) -> Optional[str]:
    lowered = {str(c).lower(): c for c in cols}
    for h in hints:
        if h.lower() in lowered:
            return lowered[h.lower()]
    return cols[0] if cols else None


def infer_fields(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    p = profile(df)
    return {
        "category": pick(p["categorical"], ["地区", "区域", "产品", "产品名称", "类别", "部门", "渠道", "category", "name"]),
        "measure": pick(p["numeric"], ["销售额", "营收", "收入", "金额", "利润", "数量", "销量", "value", "revenue", "sales", "amount", "profit"]),
        "time": pick(p["datetime"], ["日期", "时间", "月份", "month", "date", "time"]),
    }


def aggregate(df: pd.DataFrame, category: str, measure: str, agg: str) -> pd.DataFrame:
    w = df[[category, measure]].copy()
    w[measure] = pd.to_numeric(w[measure], errors="coerce")
    w = w.dropna(subset=[category, measure])
    allowed = {"sum", "mean", "median", "min", "max", "count"}
    if agg not in allowed:
        raise ValueError(f"不支持的聚合: {agg}")
    if agg == "count":
        out = w.groupby(category, dropna=False)[measure].count().reset_index(name="value")
    else:
        out = w.groupby(category, dropna=False)[measure].agg(agg).reset_index(name="value")
    return out.sort_values("value", ascending=False)


def recommend(df: pd.DataFrame, task: str = "auto") -> List[Dict[str, Any]]:
    p = profile(df)
    f = infer_fields(df)
    recs: List[Dict[str, Any]] = []
    cat_n = int(df[f["category"]].nunique()) if f["category"] else 0
    long_label = bool(f["category"] and any(len(str(v)) > 8 for v in df[f["category"]].dropna().head(30)))

    def add(chart: str, score: int, task_name: str, reason: str, fields: Dict[str, Any], agg: Optional[str] = None):
        item: Dict[str, Any] = {"chart": chart, "score": score, "task": task_name, "reason": reason, "fields": fields}
        if agg:
            item["aggregation"] = agg
        recs.append(item)

    if f["time"] and f["measure"]:
        add("line", 96, "trend", "同时存在可解析时间轴和数值指标，折线图最直接表达连续变化", {"time": f["time"], "measure": f["measure"]})
    if f["category"] and f["measure"]:
        chart = "horizontal_bar" if cat_n > 10 or long_label else "bar"
        add(chart, 93, "ranking", "分类维度可与数值指标形成明确排序；类别较多或标签较长时采用横向条形图", {"category": f["category"], "measure": f["measure"]}, "sum")
    if len(p["numeric"]) >= 2:
        add("scatter", 85, "relationship", "至少存在两个连续数值字段，可用于观察关联、聚类和离群点", {"x": p["numeric"][0], "y": p["numeric"][1]})
    if len(p["numeric"]) >= 3:
        add("heatmap", 80, "relationship", "多个数值指标适合用相关矩阵检查整体关系结构", {"cols": p["numeric"][:8]})
    if f["measure"]:
        add("histogram", 78, "distribution", "用于观察集中趋势、偏态和异常区间", {"measure": f["measure"]})
    if f["category"] and f["measure"] and cat_n <= 8:
        add("donut", 60, "composition", "类别较少时可表达构成，但保留条形图作为精确比较入口", {"category": f["category"], "measure": f["measure"]}, "sum")
    add("table", 55, "validation", "保留可核查明细入口，便于回看原始记录", {})

    if task != "auto":
        mapping = {
            "trend": {"line", "area", "step"}, "ranking": {"bar", "horizontal_bar", "lollipop", "dot_plot"},
            "distribution": {"histogram", "box", "violin"}, "relationship": {"scatter", "heatmap"},
            "composition": {"donut", "pie", "stacked_bar", "percent_stacked"}, "validation": {"table"},
        }
        allowed = mapping.get(task)
        if allowed:
            filtered = [r for r in recs if r["chart"] in allowed]
            recs = filtered or recs
    return sorted(recs, key=lambda x: x["score"], reverse=True)[:6]


def render_one(df: pd.DataFrame, r: Dict[str, Any], theme: Dict[str, Any]) -> Tuple[go.Figure, int]:
    t = r["chart"]
    f = r["fields"]
    if t == "line":
        w = df[[f["time"], f["measure"]]].copy()
        w[f["measure"]] = pd.to_numeric(w[f["measure"]], errors="coerce")
        w[f["time"]] = pd.to_datetime(w[f["time"]], errors="coerce", format="mixed")
        w = w.dropna().sort_values(f["time"])
        fig = go.Figure(go.Scatter(x=w[f["time"]], y=w[f["measure"]], mode="lines+markers", name=f["measure"], line={"color": theme["accent"], "width": 3}))
        return fig, len(w)
    if t in {"bar", "horizontal_bar"}:
        w = aggregate(df, f["category"], f["measure"], r.get("aggregation", "sum")).head(30)
        if t == "horizontal_bar":
            fig = go.Figure(go.Bar(y=w[f["category"]].astype(str), x=w["value"], orientation="h", marker_color=theme["palette"][0]))
            fig.update_yaxes(autorange="reversed")
        else:
            fig = go.Figure(go.Bar(x=w[f["category"]].astype(str), y=w["value"], marker_color=theme["palette"][0]))
        return fig, len(w)
    if t == "scatter":
        w = df[[f["x"], f["y"]]].copy()
        for c in (f["x"], f["y"]):
            w[c] = pd.to_numeric(w[c], errors="coerce")
        w = w.dropna()
        fig = go.Figure(go.Scatter(x=w[f["x"]], y=w[f["y"]], mode="markers", marker={"color": theme["accent"], "size": 8, "opacity": 0.72}))
        return fig, len(w)
    if t == "histogram":
        s = pd.to_numeric(df[f["measure"]], errors="coerce").dropna()
        bins = max(10, min(30, int(math.sqrt(max(len(s), 1)))))
        fig = go.Figure(go.Histogram(x=s, nbinsx=bins, marker_color=theme["palette"][0]))
        return fig, len(s)
    if t == "heatmap":
        cols = f["cols"]
        corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale="RdBu", zmin=-1, zmax=1, text=np.round(corr.values, 2), texttemplate="%{text}"))
        return fig, int(corr.notna().sum().sum())
    if t == "donut":
        w = aggregate(df, f["category"], f["measure"], r.get("aggregation", "sum")).head(8)
        fig = go.Figure(go.Pie(labels=w[f["category"]].astype(str), values=w["value"], hole=0.55))
        return fig, len(w)
    if t == "table":
        w = df.head(50).copy()
        fig = go.Figure(go.Table(header={"values": [str(c) for c in w.columns]}, cells={"values": [w[c].astype(str).tolist() for c in w.columns]}))
        return fig, len(w)
    raise ValueError(f"运行器暂未实现图表: {t}")


def build_html(df: pd.DataFrame, recs: List[Dict[str, Any]], style: str, title: str, output: Path) -> None:
    theme = STYLES[style]
    sections: List[str] = []
    for r in recs:
        try:
            fig, points = render_one(df, r, theme)
            r["points"] = points
            fig.update_layout(height=420, margin={"l": 55, "r": 25, "t": 60, "b": 55}, paper_bgcolor=theme["card"], plot_bgcolor=theme["card"], font={"color": theme["text"]}, title=r["reason"], colorway=theme["palette"])
            fig.update_xaxes(gridcolor=theme["grid"], zeroline=False)
            fig.update_yaxes(gridcolor=theme["grid"], zeroline=False)
            frag = fig.to_html(include_plotlyjs=True if not sections else False, full_html=False, config={"displayModeBar": True, "responsive": True})
            sections.append(f'<section class="card"><div class="ctitle">{html.escape(r["chart"])}</div>{frag}</section>')
        except Exception as exc:
            r["warnings"] = [str(exc)]

    p = profile(df)
    cards = "".join([
        f'<div><span>行数</span><b>{len(df):,}</b></div>',
        f'<div><span>字段</span><b>{len(df.columns):,}</b></div>',
        f'<div><span>重复行</span><b>{int(df.duplicated().sum()):,}</b></div>',
        f'<div><span>数值字段</span><b>{len(p["numeric"]):,}</b></div>',
    ])
    html_doc = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>
body{{margin:0;background:{theme["bg"]};color:{theme["text"]};font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}.wrap{{max-width:1500px;margin:0 auto;padding:30px 24px}}h1{{margin:0 0 8px;font-size:30px}}.sub{{color:{theme["muted"]};margin-bottom:20px}}.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}}.kpis>div,.card{{background:{theme["card"]};border:1px solid {theme["grid"]};border-radius:14px}}.kpis>div{{padding:16px}}.kpis span{{display:block;color:{theme["muted"]};font-size:13px}}.kpis b{{display:block;font-size:24px;margin-top:4px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}.card{{padding:10px;overflow:hidden}}.ctitle{{font-weight:700;padding:8px}}@media(max-width:900px){{.grid{{grid-template-columns:1fr}}.kpis{{grid-template-columns:repeat(2,1fr)}}}}@media(max-width:560px){{.kpis{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap"><h1>{html.escape(title)}</h1><div class="sub">分析任务驱动 · 数据体检 · 图表决策 · 质量验收</div><div class="kpis">{cards}</div><main class="grid">{"".join(sections)}</main></div></body></html>'''
    output.write_text(html_doc, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="全域数据可视化大师")
    ap.add_argument("input")
    ap.add_argument("--mode", choices=["auto", "single"], default="auto")
    ap.add_argument("--task", default="auto")
    ap.add_argument("--chart")
    ap.add_argument("--category")
    ap.add_argument("--measure")
    ap.add_argument("--time")
    ap.add_argument("--x")
    ap.add_argument("--y")
    ap.add_argument("--agg", default="sum")
    ap.add_argument("--sheet")
    ap.add_argument("--style", choices=sorted(STYLES), default="executive")
    ap.add_argument("--title", default="数据洞察可视化")
    ap.add_argument("--output", default="out")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(args.input, args.sheet)
    issues = quality_issues(df)
    inferred = infer_fields(df)

    if args.mode == "auto":
        recs = recommend(df, args.task)
    else:
        chart = args.chart or "bar"
        fields: Dict[str, Any] = {}
        if chart in {"bar", "horizontal_bar", "donut"}:
            fields = {"category": args.category or inferred["category"], "measure": args.measure or inferred["measure"]}
        elif chart == "line":
            fields = {"time": args.time or inferred["time"], "measure": args.measure or inferred["measure"]}
        elif chart == "scatter":
            fields = {"x": args.x, "y": args.y}
        elif chart == "histogram":
            fields = {"measure": args.measure or inferred["measure"]}
        elif chart == "heatmap":
            fields = {"cols": profile(df)["numeric"][:8]}
        elif chart == "table":
            fields = {}
        else:
            raise ValueError(f"运行器暂未实现单图: {chart}")
        recs = [{"chart": chart, "score": 100, "task": args.task, "reason": "用户指定图表", "fields": fields, "aggregation": args.agg}]

    html_path = out / "visualization.html"
    build_html(df, recs, args.style, args.title, html_path)
    if args.report:
        report = {
            "profile": profile(df),
            "quality": issues,
            "charts": recs,
            "metrics": {"rows": len(df), "columns": len(df.columns)},
            "insights": [],
            "warnings": issues,
            "method": {"mode": args.mode, "task": args.task, "style": args.style},
        }
        (out / "analysis_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"success": True, "html": str(html_path), "style": args.style, "quality_issues": issues, "recommendations": recs}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
