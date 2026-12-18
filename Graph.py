import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, ctx, no_update

df = pd.read_csv("steam_clean.csv", parse_dates=["Release_Date"])
# clean.py keeps Strategy as its own genre (only 25 games), but the dashboard has 7 slots (Miller's Law)
df["Genre"] = df["Genre"].replace({"Strategy": "Other"})
TOTAL = len(df)

GENRES = ["Action", "Adventure", "RPG", "Indie", "Casual", "Simulation", "Other"]

# what "Other" is made of, so the reader knows it is a pool and not one coherent genre
if "Primary_Genre" in df.columns:
    _oc = df.loc[df["Genre"] == "Other", "Primary_Genre"].value_counts()
    OTHER_MIX = ", ".join(f"{k} ({v})" for k, v in _oc.head(4).items())
else:
    OTHER_MIX = "all remaining genres"

# optional game-name column for hover text (name differs between dataset versions)
NAME_COL = next((c for c in ["Name", "Game", "Title", "Game_Name"] if c in df.columns), None)

# color, symbol and dash for each genre, used in all charts and in the legend
GENRE_COLOR = {
    "Action": "#D55E00", "Adventure": "#0072B2", "RPG": "#9B3F7A", "Indie": "#007A5A",
    "Casual": "#B07A00", "Simulation": "#3A9BD5", "Other": "#595959",
}
GENRE_SYMBOL = {
    "Action": "circle", "Adventure": "square", "RPG": "diamond", "Indie": "triangle-up",
    "Casual": "triangle-down", "Simulation": "pentagon", "Other": "hexagon",
}
GENRE_DASH = {
    "Action": "solid", "Adventure": "dash", "RPG": "dot", "Indie": "dashdot",
    "Casual": "longdash", "Simulation": "longdashdot", "Other": "solid",
}
# text glyph for each marker symbol, so the genre filter pills double as a legend
GLYPH = {"circle": "\u25CF", "square": "\u25A0", "diamond": "\u25C6", "triangle-up": "\u25B2",
         "triangle-down": "\u25BC", "pentagon": "\u2B1F", "hexagon": "\u2B22"}
CONTEXT_GRAY = "#CFCFCF"
YEAR_COLOR = "#355C7D"

# Release years are pooled into three eras (reviewer feedback: yearly averages of a handful of games
# flip rankings by chance). The per-year bar chart below still lets people filter by single years.
_last = int(df["Release_Year"].max())
ERAS = ["\u22642015", "2016\u20132020", f"2021\u2013{_last}*"]
df["Era"] = pd.cut(df["Release_Year"], [0, 2015, 2020, 9999], labels=ERAS)
ERA_X = {e: i for i, e in enumerate(ERAS)}
# genres sit side by side inside each era ("dodged") so their intervals do not overlap
DODGE = dict(zip(GENRES, np.linspace(-0.3, 0.3, len(GENRES))))

MIN_N = 3        # groups with fewer games than this are hidden
SMALL_N = 30     # groups below this are drawn as hollow markers (wide, unreliable intervals)
METRICS = {
    "score": ("Average positive reviews (%)", "Review_Score_Pct", lambda v: f"{v:.1f}%"),
    "price": ("Average price (USD)", "Price_USD", lambda v: f"${v:.2f}"),
    "share": ("Share of games in view, by era (%)", None, lambda v: f"{v:.1f}%"),
}

genre_order = (df["Genre"].value_counts().reindex(GENRES).fillna(0)
               .sort_values(ascending=True).index.tolist())
years = list(range(int(df["Release_Year"].min()), int(df["Release_Year"].max()) + 1))
SCORE_MIN = max(0, int(df["Review_Score_Pct"].min()) - 3)

TREND_MARKER_SIZE = 10
POINT_SIZE = 9

# chart sizes (px)
HERO_H = 480
MINI_H = 270

FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#2b2b2b")
GRAPH_CONFIG = {"displayModeBar": True, "displaylogo": False, "modeBarButtons": [["toImage"]],
                "responsive": True,
                "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "steam_genre_view"}}
NO_BAR = {"displayModeBar": False, "responsive": True}

# one legend entry per genre: same color and marker as the chart, with the group size n
LEGEND = dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
              itemsizing="constant", itemclick=False, itemdoubleclick=False,
              font=dict(size=12), bgcolor="rgba(255,255,255,0)")


# ---------------------------------------------------------------- statistics helpers
try:
    from scipy import stats as _st
    def _tcrit(dof):
        return float(_st.t.ppf(0.975, dof))
except Exception:  # scipy missing: small table + a close approximation for larger samples
    _T = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}
    def _tcrit(dof):
        return _T.get(int(dof), 1.96 + 2.4 / max(int(dof), 1))

def _mean_ci(x):
    """Mean and 95% t-interval."""
    n = len(x)
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    h = _tcrit(n - 1) * sd / np.sqrt(n)
    return m, m - h, m + h

def _wilson(k, n, z=1.96):
    """Wilson 95% interval for a proportion k/n."""
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, centre - half, centre + half

def _r_ci(r, n):
    """95% CI for a correlation (Fisher z)."""
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return None
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))

def _corr(x, y):
    m = x.notna() & y.notna()
    x, y = x[m].astype(float), y[m].astype(float)
    if len(x) < 10 or x.nunique() < 2 or y.nunique() < 2:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    ci = _r_ci(r, len(x))
    return (r, ci[0], ci[1], len(x)) if ci else None

def _strength(r, lo, hi):
    if lo <= 0 <= hi:
        return "no reliable association"
    a = abs(r)
    return "very weak" if a < .1 else "weak" if a < .3 else "moderate"

def _genre_range(d, xcol):
    """Range of the within-genre correlation between xcol and review score (genres with >= 30 games)."""
    out = []
    for g, x in d.groupby("Genre"):
        if len(x) >= 30:
            c = _corr(x[xcol], x["Review_Score_Pct"])
            if c:
                out.append((g, c[0]))
    if len(out) < 2:
        return None
    lo, hi = min(out, key=lambda t: t[1]), max(out, key=lambda t: t[1])
    return f"Within genres (30+ games): r runs from {lo[1]:+.2f} ({lo[0]}) to {hi[1]:+.2f} ({hi[0]})"

def _era_stats(mask, metric):
    """One row per genre x era: n games, value (mean or share) and its 95% interval.
    The value is NaN (hidden) when the group is too small."""
    col = METRICS[metric][1]
    d = df[mask]
    rows = []
    for g in GENRES:
        dg = d[d["Genre"] == g]
        for e in ERAS:
            tot = int((d["Era"] == e).sum())
            x = dg[dg["Era"] == e]
            n = len(x)
            v = lo = hi = np.nan
            if col is None:
                if tot >= 10:
                    p, l, h = _wilson(n, tot)
                    v, lo, hi = p * 100, l * 100, h * 100
            elif n >= MIN_N:
                v, lo, hi = _mean_ci(x[col].to_numpy(float))
                lo = max(lo, 0.0)
                if metric == "score":
                    hi = min(hi, 100.0)
            rows.append(dict(Genre=g, Era=e, n=n, tot=tot, v=v, lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- selections and masks
def _sel_values(sel, key):
    if not sel or not sel.get("points"):
        return None
    return {p[key] for p in sel["points"] if key in p}

def _sel_pairs(sel):
    if not sel or not sel.get("points"):
        return None
    pairs = {tuple(p["customdata"][:2]) for p in sel["points"]
             if p.get("customdata") and isinstance(p["customdata"], (list, tuple))
             and len(p["customdata"]) == 2 and p["customdata"][0] in GENRES}
    return pairs or None

def _sel_games(sel):
    """Row ids of individually selected games (price vs. score scatter)."""
    if not sel or not sel.get("points"):
        return None
    ids = set()
    for p in sel["points"]:
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)):
            cd = cd[0] if cd else None
        try:
            ids.add(int(cd))
        except (TypeError, ValueError):
            pass
    return ids or None

# ctrl = games passing the filters; active = games also highlighted by chart selections
def compute_masks(sale, sc_sel, ge_sel, yr_sel, mode="time", shown=None):
    ctrl = pd.Series(True, index=df.index)
    if shown is not None:
        ctrl &= df["Genre"].isin(shown)
    sale = sale or []
    if "sale" in sale and "full" not in sale:
        ctrl &= df["On_Sale"]
    elif "full" in sale and "sale" not in sale:
        ctrl &= ~df["On_Sale"]
    elif not sale:
        ctrl &= False
    active = ctrl.copy()
    genres = _sel_values(ge_sel, "y")
    yrs = _sel_values(yr_sel, "x")
    if mode == "time":
        pairs = _sel_pairs(sc_sel)
        if pairs is not None:
            idx = pd.MultiIndex.from_arrays([df["Genre"], df["Era"].astype(str)])
            active &= pd.Series(idx.isin(list(pairs)), index=df.index)
    else:
        ids = _sel_games(sc_sel)
        if ids is not None:
            active &= pd.Series(df.index.isin(list(ids)), index=df.index)
    if genres is not None:
        active &= df["Genre"].isin(genres)
    if yrs is not None:
        active &= df["Release_Year"].isin({int(y) for y in yrs})
    return ctrl, active


# ---------------------------------------------------------------- charts
# Main chart (mode "time"): dot plot of genre means (or shares) per release era with 95% intervals.
# Filtered-out genres stay as light gray context dots; hollow dots mark small groups.
def trend_fig(ctrl, active, rev, metric, small=False, zoom=False, note=""):
    label, _, fmt = METRICS[metric]
    fig = go.Figure()
    s_ctrl, s_act = _era_stats(ctrl, metric), _era_stats(active, metric)

    for g in GENRES:
        if (ctrl & (df["Genre"] == g)).sum() != (active & (df["Genre"] == g)).sum():
            c = s_ctrl[s_ctrl["Genre"] == g]
            fig.add_trace(go.Scatter(x=[ERA_X[e] + DODGE[g] for e in c["Era"]], y=c["v"], mode="markers",
                                     hoverinfo="skip", showlegend=False,
                                     marker=dict(color=CONTEXT_GRAY, size=7)))

    for g in GENRES:
        a = s_act[s_act["Genre"] == g].set_index("Era").reindex(ERAS)
        n_all = int((active & (df["Genre"] == g)).sum())
        if n_all == 0:
            a[["v", "lo", "hi"]] = np.nan
        hover, symbols, lw, lc = [], [], [], []
        for e in ERAS:
            r = a.loc[e]
            hollow = bool(r["n"] < SMALL_N)
            symbols.append(GENRE_SYMBOL[g] + ("-open" if hollow else ""))
            lw.append(2 if hollow else 1)
            lc.append(GENRE_COLOR[g] if hollow else "white")
            if pd.isna(r["v"]):
                hover.append("")
                continue
            cnt = (f"{int(r['n'])} of {int(r['tot'])} games in this era" if metric == "share"
                   else f"{int(r['n'])} games")
            hover.append(f"<b>{g}</b>, {e}<br>{label}: {fmt(r['v'])} (95% CI {fmt(r['lo'])} to {fmt(r['hi'])})"
                         f"<br>{cnt}" + ("<br><i>small group: wide interval</i>" if hollow else ""))
        v = a["v"]
        fig.add_trace(go.Scatter(
            x=[ERA_X[e] + DODGE[g] for e in ERAS], y=v, mode="lines+markers",
            name=f"{g} (n={n_all:,})", legendgroup=g, connectgaps=False,
            customdata=[[g, e] for e in ERAS], text=hover, hoverinfo="text",
            error_y=dict(type="data", symmetric=False,
                         array=(a["hi"] - v).fillna(0).tolist(), arrayminus=(v - a["lo"]).fillna(0).tolist(),
                         color=GENRE_COLOR[g], thickness=1.6, width=4),
            line=dict(color=GENRE_COLOR[g], width=1.2, dash=GENRE_DASH[g]),
            marker=dict(symbol=symbols, size=TREND_MARKER_SIZE, color=GENRE_COLOR[g],
                        line=dict(width=lw, color=lc)),
        ))

    shown = s_act.dropna(subset=["v"])
    if len(shown):
        lo_v, hi_v = float(shown["lo"].min()), float(shown["hi"].max())
        pad = 0.06 * ((hi_v - lo_v) or 1.0)
        if metric == "score":
            yrange = [max(0, lo_v - pad), min(100, hi_v + pad)] if zoom else [0, 100]
        elif metric == "price":
            yrange = [0, hi_v + pad]
        else:
            yrange = [0, min(100, hi_v + pad)]
    else:
        yrange = None

    for xv in (0.5, 1.5):
        fig.add_vline(x=xv, line=dict(color="#ddd", width=1, dash="dot"))
    if not small:
        if zoom and metric == "score":
            fig.add_annotation(xref="paper", yref="paper", x=0.005, y=0.01, xanchor="left", yanchor="bottom",
                               text="\u26A0 y-axis does not start at 0", showarrow=False,
                               font=dict(size=12, color="#B00020"), bgcolor="rgba(255,255,255,0.85)")
        if note:
            fig.add_annotation(xref="paper", yref="paper", x=0, y=1, xanchor="left", yanchor="bottom",
                               yshift=34, text=note, showarrow=False, align="left",
                               font=dict(size=12, color="#2b2b2b"))
    ticktext = ERAS if small else [f"<b>{e}</b><br>{int((active & (df['Era'] == e)).sum()):,} games" for e in ERAS]
    fig.update_layout(
        font=FONT, margin=dict(l=44, r=14, t=8, b=34) if small else dict(l=56, r=20, t=96, b=64),
        height=MINI_H if small else HERO_H, paper_bgcolor="white",
        plot_bgcolor="white", dragmode="select", clickmode="event+select", hovermode="closest",
        uirevision=rev,
        xaxis=dict(title=None if small else f"Release era   (* includes the partial year {_last}: Jan\u2013Mar only)",
                   tickmode="array", tickvals=list(ERA_X.values()), ticktext=ticktext,
                   range=[-0.5, len(ERAS) - 0.5], gridcolor="#eee", zeroline=False, fixedrange=True),
        yaxis=dict(title=None if small else label, gridcolor="#eee", zeroline=False, range=yrange, fixedrange=True),
        showlegend=not small, legend=LEGEND,
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                      selector=dict(mode="lines+markers"))
    return fig

def _price_cut(d):
    """x-axis limit for the price scatter: the 99th percentile, so a few $100 games do not squash the rest."""
    if d.empty:
        return 70.0, 0
    xmax = max(10.0, float(np.ceil(d["Price_USD"].quantile(0.99) / 5) * 5))
    return xmax, int((d["Price_USD"] > xmax).sum())

# Main chart (mode "avg"): every game as one dot, price vs. review score, with a linear fit.
def avg_fig(ctrl, active, rev, small=False, note=""):
    fig = go.Figure()
    d_act = df[active]
    d_ctx = df[ctrl & ~active]
    if len(d_ctx):
        fig.add_trace(go.Scatter(x=d_ctx["Price_USD"], y=d_ctx["Review_Score_Pct"], mode="markers",
                                 hoverinfo="skip", showlegend=False,
                                 customdata=[[int(i)] for i in d_ctx.index],
                                 marker=dict(color=CONTEXT_GRAY, size=5, opacity=0.5)))
    for g in GENRES:
        d = d_act[d_act["Genre"] == g]
        if NAME_COL:
            names = d[NAME_COL].astype(str).tolist()
        else:
            names = [f"{g} game"] * len(d)
        hv = [f"<b>{nm}</b> ({g})<br>Price: ${p:.2f}<br>Positive reviews: {s:.0f}%<br>Total reviews: {int(t):,}"
              for nm, p, s, t in zip(names, d["Price_USD"], d["Review_Score_Pct"], d["Total_Reviews"])]
        fig.add_trace(go.Scatter(
            x=d["Price_USD"], y=d["Review_Score_Pct"], mode="markers", name=f"{g} (n={len(d):,})",
            legendgroup=g, customdata=[[int(i)] for i in d.index], hovertext=hv, hoverinfo="text",
            marker=dict(color=GENRE_COLOR[g], symbol=GENRE_SYMBOL[g], size=POINT_SIZE, opacity=0.9,
                        line=dict(width=0.5, color="white")),
        ))
    xmax, n_out = _price_cut(d_act)
    if len(d_act) >= 10 and d_act["Price_USD"].nunique() > 1:
        b, a0 = np.polyfit(d_act["Price_USD"].astype(float), d_act["Review_Score_Pct"].astype(float), 1)
        xs = np.array([0.0, xmax])
        fig.add_trace(go.Scatter(x=xs, y=a0 + b * xs, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="#222", width=2, dash="dash")))
    if not small:
        if note:
            fig.add_annotation(xref="paper", yref="paper", x=0, y=1, xanchor="left", yanchor="bottom",
                               yshift=34, text=note, showarrow=False, align="left",
                               font=dict(size=12, color="#2b2b2b"))
        if n_out:
            fig.add_annotation(xref="paper", yref="paper", x=1, y=0.01, xanchor="right", yanchor="bottom",
                               text=f"x-axis cut at ${xmax:.0f}: {n_out} pricier games not shown (they are in r)",
                               showarrow=False, font=dict(size=12, color="#595959"),
                               bgcolor="rgba(255,255,255,0.85)")
    fig.update_layout(
        font=FONT, margin=dict(l=48, r=12, t=8, b=40) if small else dict(l=56, r=20, t=110, b=48),
        height=MINI_H if small else HERO_H, paper_bgcolor="white",
        plot_bgcolor="white", dragmode="select", clickmode="event+select", hovermode="closest",
        uirevision=rev,
        xaxis=dict(title="Price (USD)", range=[-1.5, xmax], gridcolor="#eee", zeroline=False, tickprefix="$"),
        yaxis=dict(title="Positive reviews (%)", range=[SCORE_MIN, 102], gridcolor="#eee", zeroline=False),
        showlegend=not small, legend=LEGEND,
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.2)),
                      selector=dict(mode="markers"))
    return fig

def scatter_fig(ctrl, active, rev, mode="time", metric="score", small=False, zoom=False, note=""):
    return (trend_fig(ctrl, active, rev, metric, small, zoom, note) if mode == "time"
            else avg_fig(ctrl, active, rev, small, note))

def genre_fig(ctrl, active, rev, h=MINI_H):
    all_c = df[ctrl].groupby("Genre").size().reindex(genre_order).fillna(0)
    act_c = df[active].groupby("Genre").size().reindex(genre_order).fillna(0)
    fig = go.Figure()
    fig.add_bar(y=genre_order, x=all_c.values, orientation="h", marker_color=CONTEXT_GRAY,
                name="In view", hovertemplate="%{y}: %{x} games in current filter<extra></extra>")
    fig.add_bar(y=genre_order, x=act_c.values, orientation="h",
                marker_color=[GENRE_COLOR[g] for g in genre_order], name="Highlighted",
                text=[f"{int(v):,}" for v in act_c.values], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x} highlighted<extra></extra>")
    fig.update_layout(
        barmode="overlay", font=dict(FONT, size=12), height=h, margin=dict(l=82, r=40, t=4, b=40),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False, dragmode="select",
        clickmode="event+select", uirevision=rev, bargap=0.25,
        xaxis=dict(title="Number of games", gridcolor="#eee"),
        yaxis=dict(categoryorder="array", categoryarray=genre_order, dtick=1, automargin=True),
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    return fig

def year_fig(ctrl, active, rev, h=MINI_H):
    all_c = df[ctrl].groupby("Release_Year").size().reindex(years).fillna(0)
    act_c = df[active].groupby("Release_Year").size().reindex(years).fillna(0)
    fig = go.Figure()
    fig.add_bar(x=years, y=all_c.values, marker_color=CONTEXT_GRAY, name="In view",
                hovertemplate="%{x}: %{y} games in current filter<extra></extra>")
    fig.add_bar(x=years, y=act_c.values, marker_color=YEAR_COLOR, name="Highlighted",
                hovertemplate="%{x}: %{y} highlighted<extra></extra>")
    fig.update_layout(
        barmode="overlay", font=dict(FONT, size=12), height=h, margin=dict(l=44, r=10, t=4, b=40),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False, dragmode="select",
        clickmode="event+select", uirevision=rev, bargap=0.15,
        xaxis=dict(title=f"Release year ({_last} = partial)", gridcolor="#eee",
                   tickmode="array", tickvals=years[::2] if len(years) > 12 else years),
        yaxis=dict(title="Games", gridcolor="#eee"),
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    return fig


# ---------------------------------------------------------------- titles and in-chart answers
def _separation(active, metric):
    """In how many eras do the top and bottom genre have non-overlapping 95% intervals?"""
    s = _era_stats(active, metric).dropna(subset=["v"])
    m = sep = 0
    for _, grp in s.groupby("Era"):
        if len(grp) >= 3:
            m += 1
            top, bot = grp.loc[grp["v"].idxmax()], grp.loc[grp["v"].idxmin()]
            if top["lo"] > bot["hi"]:
                sep += 1
    return sep, m

def hero_insight(mode, metric, active):
    d = df[active]
    if d.empty:
        return "No games match the current filters", ""
    if mode == "time":
        if metric == "share":
            ic = d["Genre"].isin(["Indie", "Casual"]).groupby(d["Era"], observed=True).mean() * 100
            if len(ic) >= 2:
                return (f"Indie + Casual: {ic.iloc[0]:.0f}% of games in view released \u22642015 vs "
                        f"{ic.iloc[-1]:.0f}% since 2021"), ""
            return "Share of games by release era", ""
        what = "review score" if metric == "score" else "average price"
        sep, m = _separation(active, metric)
        if m == 0:
            return f"Average {what} by release era", ""
        if sep == 0:
            return f"Genre differences in {what} are within the noise: intervals overlap in all {m} eras", ""
        if sep == m:
            return f"Top and bottom genres differ reliably on {what} in all {m} eras", ""
        return (f"Top and bottom genres differ reliably on {what} in {sep} of {m} eras; "
                f"in the rest the intervals overlap"), ""
    c = _corr(d["Price_USD"], d["Review_Score_Pct"])
    if c is None:
        return "Price vs. review score, every game", ""
    r, lo, hi, n = c
    if lo <= 0 <= hi or abs(r) < 0.1:
        return f"Price and review score are essentially unrelated across {n:,} games (r = {r:+.2f})", ""
    if r < 0:
        return f"Pricier games tend to have lower review scores (r = {r:+.2f}, n = {n:,})", ""
    return f"Pricier games tend to have higher review scores (r = {r:+.2f}, n = {n:,})", ""

def chart_note(mode, metric, active):
    """The research-question answer, drawn on the chart as an annotation."""
    d = df[active]
    if len(d) < 30:
        return ""
    sc = d["Review_Score_Pct"]
    lines = []
    if mode == "avg":                                   # RQ3
        c = _corr(d["Price_USD"], sc)
        if c:
            lines.append(f"Price vs. score: r = {c[0]:+.2f} (95% CI {c[1]:+.2f} to {c[2]:+.2f}), {_strength(*c[:3])}")
        c2 = _corr(d["Log_Reviews"], sc)
        if c2:
            lines.append(f"Review count (log) vs. score: r = {c2[0]:+.2f} (95% CI {c2[1]:+.2f} to {c2[2]:+.2f}), "
                         f"{_strength(*c2[:3])}")
        rng = _genre_range(d, "Price_USD")
        if rng:
            lines.append(rng.replace("Within genres", "Price vs. score within genres"))
    elif metric == "score":                             # RQ1
        c = _corr(d["Release_Year"], sc)
        if c:
            lines.append(f"Release year vs. score, all {c[3]:,} games: r = {c[0]:+.2f} "
                         f"(95% CI {c[1]:+.2f} to {c[2]:+.2f}), {_strength(*c[:3])}")
        rng = _genre_range(d, "Release_Year")
        if rng:
            lines.append(rng.replace("Within genres", "Year vs. score within genres"))
    elif metric == "share":                             # RQ2
        ic = d["Genre"].isin(["Indie", "Casual"])
        a, b = sc[ic], sc[~ic]
        if len(a) > 2 and len(b) > 2:
            diff = a.mean() - b.mean()
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            lines.append(f"Mean review score, Indie + Casual {a.mean():.1f}% vs. other genres {b.mean():.1f}% "
                         f"(difference {diff:+.1f} pts, 95% CI {diff - 1.96 * se:+.1f} to {diff + 1.96 * se:+.1f})")
    return "<br>".join(lines)

def genre_insight(active):
    d = df[active]
    if d.empty:
        return "No games in view"
    vc = d["Genre"].value_counts()
    return f"{vc.index[0]} makes up {vc.iloc[0] / len(d) * 100:.0f}% of the games in view"

def year_insight(active):
    d = df[active]
    if d.empty:
        return "No games in view"
    share = (d["Release_Year"] >= _last - 2).mean() * 100
    return f"{share:.0f}% of the games in view were released in {_last - 2} or later"


# tabular alternative to every chart (screen readers, keyboard, print, "no hover-only info")
def table_df(mode, metric, active):
    if mode == "time":
        s = _era_stats(active, metric)
        s = s[s["v"].notna()]
        vname = {"score": "Avg positive reviews (%)", "price": "Avg price (USD)", "share": "Share of era (%)"}[metric]
        dec = 2 if metric == "price" else 1
        return pd.DataFrame({"Genre": s["Genre"], "Era": s["Era"], "Games": s["n"],
                             vname: s["v"].round(dec), "95% CI low": s["lo"].round(dec),
                             "95% CI high": s["hi"].round(dec)}).reset_index(drop=True)
    rows = []
    for g in GENRES:
        d = df[active & (df["Genre"] == g)]
        if len(d):
            rows.append({"Genre": g, "Games": len(d), "Avg price (USD)": round(d["Price_USD"].mean(), 2),
                         "Median price (USD)": round(d["Price_USD"].median(), 2),
                         "Avg positive reviews (%)": round(d["Review_Score_Pct"].mean(), 1),
                         "Median positive reviews (%)": round(d["Review_Score_Pct"].median(), 1)})
    return pd.DataFrame(rows, columns=["Genre", "Games", "Avg price (USD)", "Median price (USD)",
                                       "Avg positive reviews (%)", "Median positive reviews (%)"])

def html_table(t, mode, metric):
    def cell(v):
        return "\u2013" if pd.isna(v) else str(v)
    cap = (f"{METRICS[metric][0]} by genre and release era, with 95% confidence intervals "
           f"(cells with fewer than {MIN_N} games are omitted)"
           if mode == "time" else "Genre summary for the games in view (the chart plots every game individually)")
    return html.Table([
        html.Caption(cap),
        html.Thead(html.Tr([html.Th(c, scope="col") for c in t.columns])),
        html.Tbody([html.Tr([html.Th(r[c], scope="row") if c == "Genre" else html.Td(cell(r[c]))
                             for c in t.columns]) for _, r in t.iterrows()]),
    ], className="data-table")

def expand_btn(k):
    return html.Button("Expand", id=f"expand-{k}", n_clicks=0, className="btn small expand-btn",
                       title="Make this the main chart")

def kpi(id_, label):
    return html.Div([html.Span(id=id_, className="kpi-val"), html.Span(label, className="kpi-lab")], className="kpi")

# genre pills carry the genre's marker glyph in its color, so they work as a legend too
GENRE_OPTIONS = [{"label": html.Span([html.Span(GLYPH[GENRE_SYMBOL[g]], className="glyph",
                                                style={"color": GENRE_COLOR[g]}), g]), "value": g}
                 for g in GENRES]


app = Dash(__name__, title="Steam Top Sellers Explorer")
server = app.server

LAYOUT_CSS = """
<style>
/* ---------- base ---------- */
body { margin: 0; padding: 12px 16px; background: #f4f5f7; color: #2b2b2b;
       font-family: Inter, "Segoe UI", Helvetica, Arial, sans-serif; font-size: 13px; }
h1 { font-size: 20px; margin: 0; }
h3 { font-size: 15px; margin: 0 0 2px; line-height: 1.25; }
h4 { font-size: 13px; margin: 0 0 3px; }
p  { margin: 0; }
.sub { font-size: 12px; color: #595959; margin: 2px 0 6px; line-height: 1.35; }
.muted { color: #595959; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }

/* ---------- boxes (outlined cards) ---------- */
.card { background: #fff; border: 1px solid #c3c9d2; border-radius: 8px; padding: 10px 14px;
        box-sizing: border-box; min-width: 0; }
.card-head { margin-bottom: 4px; }

/* ---------- title row ---------- */
.title-block { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 16px; margin-bottom: 10px; }
.count { font-size: 13px; color: #595959; }
.count .big { font-weight: 700; font-size: 15px; color: #2b2b2b; }

/* ---------- Box 1: KPI strip + filter bar (compact, one row) ---------- */
.topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
          gap: 10px 24px; padding: 8px 14px; }
.kpis { display: flex; gap: 8px; }
.kpi { display: flex; flex-direction: column; justify-content: center; border: 1px solid #c3c9d2;
       border-radius: 6px; background: #fafbfc; padding: 3px 12px; min-width: 96px; }
.kpi-val { font-size: 17px; font-weight: 700; line-height: 1.15; }
.kpi-lab { font-size: 11px; color: #595959; line-height: 1.2; }

.filterbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 18px; margin: 0; padding: 0; }
.filter-group { display: flex; align-items: center; gap: 8px; }
.filter-group > label { font-size: 12px; font-weight: 600; color: #444; white-space: nowrap; }

/* genre pills: horizontal, each carries its marker glyph */
.genre-toggle { display: flex; flex-wrap: wrap; gap: 5px; }
.genre-toggle label.pill { display: inline-flex !important; align-items: center; gap: 4px;
       border: 1px solid #c3c9d2; border-radius: 999px; padding: 2px 9px; font-size: 12px;
       cursor: pointer; background: #fff; margin: 0; }
.genre-toggle label.pill:hover { background: #f0f2f5; }
.pill-input { margin: 0 4px 0 0; }
.glyph { margin-right: 3px; }

.checks { display: flex; gap: 10px; }
.checks label { display: inline-flex !important; align-items: center; gap: 3px; font-size: 12px; margin: 0; }

.btn { border: 1px solid #9aa3af; background: #fff; border-radius: 6px; padding: 5px 12px;
       font-size: 12px; cursor: pointer; font-family: inherit; }
.btn:hover { background: #f0f2f5; }
.btn.small { padding: 3px 10px; }

/* ---------- research-question bar: each button loads the chart that answers it ---------- */
.rqbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; margin-top: 12px; padding: 8px 14px; }
.rq-label { font-size: 12px; font-weight: 600; color: #444; }

/* ---------- main area: full width ---------- */
.main { margin-top: 12px; }
.left-col { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.left-col > * { flex: 0 0 auto; }

.mode-toggle { display: inline-block; }
.mode-toggle label { display: inline-flex !important; align-items: center; gap: 4px;
                     margin-right: 14px; font-size: 13px; }
#metric-wrap { margin: 2px 0 4px; }
.measure-label { font-size: 12px; font-weight: 600; margin-right: 4px; }

/* ---------- reading notes ---------- */
.notes { margin-top: 12px; }
.notes ul { margin: 4px 0 0; padding-left: 18px; font-size: 12px; color: #444; line-height: 1.45; }

/* ---------- data table ---------- */
.data-card { margin-top: 12px; }
.data-card summary { cursor: pointer; font-weight: 600; font-size: 13px; }
.table-wrap { overflow-x: auto; margin: 8px 0; }
.data-table { border-collapse: collapse; font-size: 12px; }
.data-table th, .data-table td { border: 1px solid #dde1e7; padding: 3px 8px; text-align: right; }
.data-table th[scope="row"], .data-table th[scope="col"]:first-child { text-align: left; }
.data-table caption { text-align: left; font-size: 12px; color: #595959; padding-bottom: 4px; }

/* ---------- swappable panels: one hero, two thumbnails ---------- */
.stage { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; align-items: start; }
.panel.is-hero { grid-column: 1 / -1; order: 0; animation: promote .3s ease; }
.panel.is-small { order: 1; padding: 8px 10px; overflow: visible; }
.panel-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
.panel-head .card-head { min-width: 0; }
.expand-btn { white-space: nowrap; flex: 0 0 auto; }
.is-hero .expand-btn { display: none; }
.is-small .hero-controls, .is-small .hero-sub { display: none; }
.is-small h3 { font-size: 13px; }
@keyframes promote { from { opacity: .35; transform: scale(.985); } to { opacity: 1; transform: scale(1); } }

/* stack on narrow screens */
@media (max-width: 1000px) {
  .stage { grid-template-columns: 1fr; }
}
</style>
"""

app.index_string = (
    "<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}"
    + LAYOUT_CSS +
    "</head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"
)

# TODO (reviewer #2, point 6): the talk/report still needs a related-work slide on game-review analytics
# and a sentence on what this project adds beyond the earlier Steam analysis. That is content, not code.

READING_NOTES = [
    "Data = current Steam top sellers, not every release: older games here are survivors, and recent "
    "counts reflect the list, not release volume.",
    f"Group sizes are very unequal (see n in the legend). Small groups get wide intervals and hollow dots. "
    f"'Other' pools Strategy and unrelated genres (largest parts: {OTHER_MIX}), so it is not one coherent genre.",
    "Correlations and intervals are descriptive, not causal; intervals that overlap mean the data cannot separate the groups.",
]

app.layout = html.Div([
    dcc.Store(id="focus", data="scatter"),
    html.Div([html.H1("Steam Top Sellers: how do genres compare on reviews, price and release year?"),
              html.Div(id="count", className="count")], className="title-block"),

    # Box 1: KPI strip + filter bar (genre legend, sale status) in one container
    html.Div([
        html.Div([kpi("kpi-score", "avg positive reviews"), kpi("kpi-price", "avg price"),
                  kpi("kpi-sale", "currently discounted")], className="kpis"),
        html.Div([
            html.Div([html.Label("Genres (click to toggle)"),
                      dcc.Checklist(id="genres", options=GENRE_OPTIONS, value=GENRES,
                                    className="genre-toggle",
                                    labelClassName="pill", inputClassName="pill-input")],
                     className="filter-group"),
            html.Div([html.Label("Sale status"),
                      dcc.Checklist(id="sale", value=["full", "sale"],
                                    options=[{"label": " Full price", "value": "full"},
                                             {"label": " Discounted", "value": "sale"}],
                                    className="checks")], className="filter-group"),
            html.Button("Reset filters & selections", id="reset", n_clicks=0, className="btn"),
        ], className="filterbar"),
    ], className="topbar card"),

    # research questions: each button loads the chart that answers it; the answer is in the chart title
    # and in the annotation on the chart, not in a separate text panel
    html.Div([
        html.Span("Research questions:", className="rq-label"),
        html.Button("RQ1  Is release year related to review score?", id="show-rq1", n_clicks=0, className="btn small"),
        html.Button("RQ2  Are Indie and Casual games gaining share?", id="show-rq2", n_clicks=0, className="btn small"),
        html.Button("RQ3  Are price or review count related to score?", id="show-rq3", n_clicks=0, className="btn small"),
    ], className="rqbar card"),

    html.Div(html.Div(html.Div([
        html.Div([
            html.Div([
                html.Div([html.H3(id="hero-title"), html.P(id="hero-sub", className="sub hero-sub")],
                         className="card-head"),
                expand_btn("scatter")], className="panel-head"),
            html.Div([
                dcc.RadioItems(id="mode", value="time", inline=True, className="mode-toggle",
                               options=[{"label": "Genre means by era", "value": "time"},
                                        {"label": "Every game: price vs. score", "value": "avg"}]),
                html.Div([html.Span("Measure: ", className="measure-label"),
                          dcc.RadioItems(id="metric", value="score", inline=True,
                                         className="mode-toggle", style={"display": "inline-block"},
                                         options=[{"label": "Review score", "value": "score"},
                                                  {"label": "Price", "value": "price"},
                                                  {"label": "Share of games", "value": "share"}]),
                          html.Div(dcc.Checklist(id="zoom", value=[], className="mode-toggle",
                                                 options=[{"label": " Zoom review-score axis (will not start at 0)",
                                                           "value": "zoom"}]),
                                   id="zoom-wrap", style={"display": "inline-block", "marginLeft": "14px"})],
                         id="metric-wrap"),
            ], className="hero-controls"),
            html.Div(dcc.Graph(id="scatter", config=GRAPH_CONFIG, style={"height": f"{HERO_H}px"}),
                     role="group", **{"aria-label": "Main chart", "aria-describedby": "sr-summary"}),
            html.P(id="sr-summary", className="sr-only", **{"aria-live": "polite"}),
        ], id="panel-scatter", className="card panel is-hero"),

        html.Div([
            html.Div([html.Div([html.H3(id="genre-title"),
                                html.P("Click bars to filter by genre.", className="sub")], className="card-head"),
                      expand_btn("genre")], className="panel-head"),
            dcc.Graph(id="genre", config=NO_BAR, style={"height": f"{MINI_H}px"}),
        ], id="panel-genre", className="card panel is-small"),

        html.Div([
            html.Div([html.Div([html.H3(id="year-title"),
                                html.P("Click bars to filter by year.", className="sub")], className="card-head"),
                      expand_btn("year")], className="panel-head"),
            dcc.Graph(id="year", config=NO_BAR, style={"height": f"{MINI_H}px"}),
        ], id="panel-year", className="card panel is-small"),
    ], className="stage"), className="left-col"), className="main"),

    html.Div([html.H4("How to read these charts"),
              html.Ul([html.Li(t) for t in READING_NOTES])], className="card notes"),

    html.Details([
        html.Summary("Data table for the main chart (accessible alternative, downloadable)"),
        html.Div(id="data-table-wrap", className="table-wrap"),
        html.Button("Download this table (CSV)", id="dl-btn", n_clicks=0, className="btn"),
        dcc.Download(id="dl"),
    ], className="card data-card"),
])

@app.callback(
    Output("scatter", "figure"), Output("genre", "figure"), Output("year", "figure"),
    Output("count", "children"), Output("hero-title", "children"), Output("hero-sub", "children"),
    Output("genre-title", "children"), Output("year-title", "children"),
    Output("kpi-score", "children"), Output("kpi-price", "children"), Output("kpi-sale", "children"),
    Output("sr-summary", "children"), Output("data-table-wrap", "children"),
    Output("scatter", "style"), Output("genre", "style"), Output("year", "style"),
    Input("scatter", "selectedData"), Input("genre", "selectedData"), Input("year", "selectedData"),
    Input("sale", "value"),
    Input("reset", "n_clicks"), Input("mode", "value"), Input("metric", "value"), Input("genres", "value"),
    Input("focus", "data"), Input("zoom", "value"),
)
def update(sc_sel, ge_sel, yr_sel, sale, n_reset, mode, metric, shown, focus, zoom):
    ctrl, active = compute_masks(sale, sc_sel, ge_sel, yr_sel, mode, shown)
    rev = f"r{n_reset}-{mode}-{metric}"
    n_act, n_ctrl = int(active.sum()), int(ctrl.sum())
    label = [html.Span(f"{n_act:,}", className="big"), f" of {TOTAL:,} games "]
    if n_ctrl != TOTAL:
        label.append(html.Span(f"  ({n_ctrl:,} match filters)", className="muted"))
    title, note = hero_insight(mode, metric, active)
    if mode == "time":
        if metric == "share":
            sub = ("Dots are each genre's share of the games in view within an era, with 95% intervals. "
                   "Action is the majority: untick it in the genre filter to compare the smaller genres.")
        else:
            sub = (f"Dots are genre means with 95% confidence intervals; intervals that do not overlap indicate a "
                   f"reliable difference. Hollow dots = fewer than {SMALL_N} games; groups under {MIN_N} are hidden.")
        sub += " Drag a box over dots, or click one, to select."
    else:
        sub = ("Each dot is one game, colored by genre; the dashed line is a linear fit across all games in view. "
               "Drag a box to select games." + note)
    d = df[active]
    k_score = f"{d['Review_Score_Pct'].mean():.1f}%" if len(d) else "\u2013"
    k_price = f"${d['Price_USD'].mean():.2f}" if len(d) else "\u2013"
    k_sale = f"{d['On_Sale'].mean() * 100:.0f}%" if len(d) else "\u2013"
    summary = f"{title}. {n_act:,} of {TOTAL:,} games in view. A data table with every value follows the charts."
    t = table_df(mode, metric, active)
    table = html_table(t, mode, metric) if len(t) else html.P("No data for the current filters.")
    hs = {k: (HERO_H if focus == k else MINI_H) for k in ("scatter", "genre", "year")}
    chart_txt = chart_note(mode, metric, active)
    return (scatter_fig(ctrl, active, rev, mode, metric, small=focus != "scatter",
                        zoom=bool(zoom), note=chart_txt),
            genre_fig(ctrl, active, rev, hs["genre"]),
            year_fig(ctrl, active, rev, hs["year"]), label, title, sub,
            genre_insight(active), year_insight(active), k_score, k_price, k_sale, summary, table,
            {"height": f"{hs['scatter']}px"}, {"height": f"{hs['genre']}px"}, {"height": f"{hs['year']}px"})

# the measure picker only applies to the era chart; the zoom option only applies to review score
@app.callback(Output("metric-wrap", "style"), Output("zoom-wrap", "style"),
              Input("mode", "value"), Input("metric", "value"))
def toggle_controls(mode, metric):
    hide = {"display": "none"}
    zoom_style = {"display": "inline-block", "marginLeft": "14px"}
    return ({} if mode == "time" else hide), (zoom_style if (mode == "time" and metric == "score") else hide)

# RQ buttons load their chart into the main slot; Expand buttons promote a thumbnail to the main slot
@app.callback(
    Output("mode", "value"), Output("metric", "value"), Output("focus", "data"),
    Input("show-rq1", "n_clicks"), Input("show-rq2", "n_clicks"), Input("show-rq3", "n_clicks"),
    Input("expand-scatter", "n_clicks"), Input("expand-genre", "n_clicks"), Input("expand-year", "n_clicks"),
    prevent_initial_call=True,
)
def switch_view(*_):
    t = ctx.triggered_id
    if t == "show-rq1":
        return "time", "score", "scatter"
    if t == "show-rq2":
        return "time", "share", "scatter"
    if t == "show-rq3":
        return "avg", "score", "scatter"
    return no_update, no_update, t.replace("expand-", "")

# the focused panel gets the hero class, the other two become thumbnails
@app.callback(
    Output("panel-scatter", "className"), Output("panel-genre", "className"), Output("panel-year", "className"),
    Input("focus", "data"),
)
def set_panels(focus):
    return tuple("card panel " + ("is-hero" if focus == k else "is-small") for k in ("scatter", "genre", "year"))

@app.callback(
    Output("scatter", "selectedData"), Output("genre", "selectedData"), Output("year", "selectedData"),
    Output("sale", "value"), Output("genres", "value"), Output("zoom", "value"),
    Input("reset", "n_clicks"), Input("mode", "value"), prevent_initial_call=True,
)
def reset(_, __):
    if ctx.triggered_id == "mode":
        return None, no_update, no_update, no_update, no_update, no_update
    return None, None, None, ["full", "sale"], GENRES, []

@app.callback(
    Output("dl", "data"), Input("dl-btn", "n_clicks"),
    State("scatter", "selectedData"), State("genre", "selectedData"), State("year", "selectedData"),
    State("sale", "value"), State("mode", "value"), State("metric", "value"),
    State("genres", "value"),
    prevent_initial_call=True,
)
def download(_, sc_sel, ge_sel, yr_sel, sale, mode, metric, shown):
    _, active = compute_masks(sale, sc_sel, ge_sel, yr_sel, mode, shown)
    return dcc.send_data_frame(table_df(mode, metric, active).to_csv, "steam_view.csv", index=False)

if __name__ == "__main__":
    app.run(debug=False, port=8050)
