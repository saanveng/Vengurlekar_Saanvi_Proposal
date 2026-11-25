import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, ctx, no_update

df = pd.read_csv("steam_clean.csv", parse_dates=["Release_Date"])
# clean.py keeps Strategy as its own genre (only 25 games), but the dashboard has 7 slots (Miller's Law)
df["Genre"] = df["Genre"].replace({"Strategy": "Other"})
TOTAL = len(df)

GENRES = ["Action", "Adventure", "RPG", "Indie", "Casual", "Simulation", "Other"]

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

# bucket years for the trend chart, and eras for the research questions
_last = int(df["Release_Year"].max())
def _bucket(y):
    return "\u22642015" if y <= 2015 else (f"{y}*" if y == _last else str(y))
BUCKETS = ["\u22642015"] + [(f"{y}*" if y == _last else str(y)) for y in range(2016, _last + 1)]
df["Year_Bucket"] = df["Release_Year"].map(_bucket)
ERAS = ["\u22642015", "2016\u20132020", f"2021\u2013{_last}*"]
df["Era"] = pd.cut(df["Release_Year"], [0, 2015, 2020, 9999], labels=ERAS)

BUCKET_X = list(range(len(BUCKETS)))
MIN_N = 3
METRICS = {
    "score": ("Average positive reviews (%)", "Review_Score_Pct", lambda v: f"{v:.1f}%"),
    "price": ("Average price (USD)", "Price_USD", lambda v: f"${v:.2f}"),
    "share": ("Share of games in view released that year (%)", None, lambda v: f"{v:.1f}%"),
}

genre_order = (df["Genre"].value_counts().reindex(GENRES).fillna(0)
               .sort_values(ascending=True).index.tolist())
years = list(range(int(df["Release_Year"].min()), int(df["Release_Year"].max()) + 1))
SCORE_MIN = max(0, int(df["Review_Score_Pct"].min()) - 3)

TREND_MARKER_SIZE = 10
AVG_MAX_SIZE = 50
AVG_MIN_SIZE = 16

# chart sizes (px): main chart is smaller than before (was 560) so the page needs less scrolling
HERO_H = 430
MINI_H = 270

FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#2b2b2b")
GRAPH_CONFIG = {"displayModeBar": True, "displaylogo": False, "modeBarButtons": [["toImage"]],
                "responsive": True,
                "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "steam_genre_view"}}
NO_BAR = {"displayModeBar": False, "responsive": True}

# one legend entry per genre: same color, marker and line style as the chart
LEGEND = dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
              itemsizing="constant", itemclick=False, itemdoubleclick=False,
              font=dict(size=12), bgcolor="rgba(255,255,255,0)")


def _sel_values(sel, key):
    if not sel or not sel.get("points"):
        return None
    return {p[key] for p in sel["points"] if key in p}

def _sel_pairs(sel):
    if not sel or not sel.get("points"):
        return None
    pairs = {tuple(p["customdata"][:2]) for p in sel["points"]
             if p.get("customdata") and len(p["customdata"]) == 2 and p["customdata"][0] in GENRES}
    return pairs or None

def _sel_genres(sel):
    if not sel or not sel.get("points"):
        return None
    gs = {p["customdata"][0] for p in sel["points"]
          if p.get("customdata") and len(p["customdata"]) == 1 and p["customdata"][0] in GENRES}
    return gs or None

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
            idx = pd.MultiIndex.from_arrays([df["Genre"], df["Year_Bucket"]])
            active &= pd.Series(idx.isin(list(pairs)), index=df.index)
    else:
        sg = _sel_genres(sc_sel)
        if sg is not None:
            genres = sg if genres is None else (genres & sg)
    if genres is not None:
        active &= df["Genre"].isin(genres)
    if yrs is not None:
        active &= df["Release_Year"].isin({int(y) for y in yrs})
    return ctrl, active

def _line_points(mask, genre, metric):
    d = df[mask & (df["Genre"] == genre)]
    col = METRICS[metric][1]
    n = d.groupby("Year_Bucket").size().reindex(BUCKETS).fillna(0)
    if col is None:   # share of ALL games in the mask for that year bucket
        tot = df[mask].groupby("Year_Bucket").size().reindex(BUCKETS)
        return (n / tot * 100).where(tot >= 10), n
    y = d.groupby("Year_Bucket")[col].mean().reindex(BUCKETS)
    return y.where(n >= MIN_N), n


# Main chart (mode "time"): selected metric by release year, one line per genre.
# Filtered-out genres stay as light gray context lines; the last year is shaded as partial.
def trend_fig(ctrl, active, rev, metric, small=False):
    label, _, fmt = METRICS[metric]
    fig = go.Figure()
    for g in GENRES:
        if (ctrl & (df["Genre"] == g)).sum() != (active & (df["Genre"] == g)).sum():
            y, _n = _line_points(ctrl, g, metric)
            fig.add_trace(go.Scatter(x=BUCKET_X, y=y, mode="lines", hoverinfo="skip",
                                     line=dict(color=CONTEXT_GRAY, width=1.5), showlegend=False))
    for g in GENRES:
        y, n = _line_points(active, g, metric)
        hover = [f"<b>{g}</b>, {b}<br>{label}: {fmt(v)}<br>{int(k)} games" if pd.notna(v) else ""
                 for b, v, k in zip(BUCKETS, y, n)]
        fig.add_trace(go.Scatter(
            x=BUCKET_X, y=y, mode="lines+markers", name=g, legendgroup=g, connectgaps=False,
            customdata=[[g, b] for b in BUCKETS], text=hover, hoverinfo="text",
            line=dict(color=GENRE_COLOR[g], width=2.6, dash=GENRE_DASH[g]),
            marker=dict(symbol=GENRE_SYMBOL[g], size=TREND_MARKER_SIZE, color=GENRE_COLOR[g],
                        line=dict(width=1, color="white")),
        ))
    # direct labels at line ends, with the value
    ends, all_y = [], []
    for g in GENRES:
        yv, _n = _line_points(active, g, metric)
        valid = yv.dropna()
        all_y += [float(v) for v in valid]
        if len(valid):
            ends.append([g, BUCKETS.index(valid.index[-1]), float(valid.iloc[-1])])
    if ends:
        span = (max(all_y) - min(all_y)) or 1.0
        gap = 0.06 * span
        ends.sort(key=lambda e: e[2])
        for i in range(1, len(ends)):
            if abs(ends[i][1] - ends[i - 1][1]) <= 1 and ends[i][2] - ends[i - 1][2] < gap:
                ends[i][2] = ends[i - 1][2] + gap
        for g, xi, yv in (ends if not small else []):
            true_v = float(_line_points(active, g, metric)[0].dropna().iloc[-1])
            fig.add_annotation(x=xi, y=yv, text=f"<b>{g}</b> {fmt(true_v)}", showarrow=False,
                               xanchor="left", xshift=10, font=dict(size=12, color=GENRE_COLOR[g]))
        lo, hi = min(all_y + [e[2] for e in ends]), max(all_y + [e[2] for e in ends])
        pad = 0.08 * ((hi - lo) or 1.0)
        yrange = [0, hi + pad] if metric != "score" else [lo - pad, hi + pad]
    else:
        yrange = None
    fig.add_vrect(x0=len(BUCKETS) - 1.5, x1=len(BUCKETS) - 0.5, fillcolor="#000", opacity=0.06,
                  line_width=0, layer="below", annotation_text=None if small else "Jan\u2013Mar only",
                  annotation_position="bottom left", annotation_font=dict(size=11, color="#595959"))
    fig.update_layout(
        font=FONT, margin=dict(l=44, r=14, t=8, b=34) if small else dict(l=56, r=130, t=50, b=50),
        height=MINI_H if small else HERO_H, paper_bgcolor="white",
        plot_bgcolor="white", dragmode="select", clickmode="event+select", hovermode="closest",
        uirevision=rev,
        xaxis=dict(title=None if small else "Release year   (\u22642015 pooled;  * = partial year)",
                   tickmode="array", tickvals=BUCKET_X, ticktext=BUCKETS,
                   range=[-0.5, len(BUCKETS) - 0.5], gridcolor="#eee", zeroline=False, fixedrange=True),
        yaxis=dict(title=None if small else label, gridcolor="#eee", zeroline=False, range=yrange, fixedrange=True),
        showlegend=not small, legend=LEGEND,
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                      selector=dict(mode="lines+markers"))
    return fig

# Main chart (mode "avg"): average price vs. average review score per genre, marker area = number of games.
def avg_fig(ctrl, active, rev, small=False):
    fig = go.Figure()
    stats = {}
    for g in GENRES:
        d = df[active & (df["Genre"] == g)]
        if len(d):
            stats[g] = dict(n=len(d), px=d["Price_USD"].mean(), py=d["Review_Score_Pct"].mean(),
                            mx=d["Price_USD"].median(), my=d["Review_Score_Pct"].median(),
                            sx=d["Price_USD"].std(ddof=0), sy=d["Review_Score_Pct"].std(ddof=0))
    max_n = max([s["n"] for s in stats.values()] or [1])
    sizeref = 2.0 * max_n / (AVG_MAX_SIZE ** 2)
    for g in GENRES:
        s = stats.get(g)
        xs, ys, sz, hv = ([s["px"]], [s["py"]], [s["n"]], [
            f"<b>{g} average</b> ({s['n']} games)"
            f"<br>Avg price: ${s['px']:.2f} (median ${s['mx']:.2f}, SD ${s['sx']:.2f})"
            f"<br>Avg positive reviews: {s['py']:.1f}% (median {s['my']:.0f}%, SD {s['sy']:.1f})"
        ]) if s else ([], [], [], [])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text", name=g, legendgroup=g,
            text=[g] if s else [], textposition="top center", textfont=dict(size=12, color=GENRE_COLOR[g]),
            customdata=[[g]] if s else None, hovertext=hv, hoverinfo="text",
            marker=dict(color=GENRE_COLOR[g], symbol=GENRE_SYMBOL[g], size=sz, sizemode="area",
                        sizeref=sizeref, sizemin=AVG_MIN_SIZE, opacity=0.95,
                        line=dict(width=1.5, color="white")),
        ))
    if not stats:
        xr, yr = [-2, 74], [SCORE_MIN, 102]
    else:
        pxs = [s["px"] for s in stats.values()]
        pys = [s["py"] for s in stats.values()]
        xr = [max(0, min(pxs) - 5), max(pxs) + 5]
        yr = [max(0, min(pys) - 4), min(102, max(pys) + 4)]
        if xr[1] - xr[0] < 12:
            xr[1] = xr[0] + 12
        if yr[1] - yr[0] < 8:
            yr[1] = yr[0] + 8
    fig.update_layout(
        font=FONT, margin=dict(l=48, r=12, t=8, b=40) if small else dict(l=56, r=15, t=50, b=48),
        height=MINI_H if small else HERO_H, paper_bgcolor="white",
        plot_bgcolor="white", dragmode="select", clickmode="event+select", hovermode="closest",
        uirevision=rev,
        xaxis=dict(title="Average price (USD)", range=xr, gridcolor="#eee", zeroline=False, tickprefix="$"),
        yaxis=dict(title="Average positive reviews (%)", range=yr, gridcolor="#eee", zeroline=False),
        showlegend=not small, legend=LEGEND,
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.35)))
    return fig

def scatter_fig(ctrl, active, rev, mode="time", metric="score", small=False):
    return (trend_fig(ctrl, active, rev, metric, small) if mode == "time"
            else avg_fig(ctrl, active, rev, small))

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

def _leaders(active, col):
    g = (df[active].groupby(["Year_Bucket", "Genre"])
         .agg(n=(col, "size"), v=(col, "mean")).reset_index())
    g = g[g["n"] >= MIN_N]
    tops, bots, m = [], [], 0
    for _, grp in g.groupby("Year_Bucket"):
        if len(grp) >= 3:
            m += 1
            tops.append(grp.loc[grp["v"].idxmax(), "Genre"])
            bots.append(grp.loc[grp["v"].idxmin(), "Genre"])
    if m < 3:
        return None
    lead, lag = pd.Series(tops).value_counts(), pd.Series(bots).value_counts()
    return lead.index[0], int(lead.iloc[0]), lag.index[0], int(lag.iloc[0]), m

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
            return "Share of games by release year", ""
        r = _leaders(active, "Review_Score_Pct" if metric == "score" else "Price_USD")
        fallback = {"score": "Average review score by release year", "price": "Average price by release year"}[metric]
        if r is None:
            return fallback, ""
        lead, k, lag, kk, m = r
        if metric == "score":
            return f"{lead} leads on review score in {k} of {m} year groups; {lag} trails in {kk}", ""
        return f"{lead} is the priciest genre in {k} of {m} year groups; {lag} is the cheapest in {kk}", ""
    g = d.groupby("Genre").agg(n=("AppID", "size"), p=("Price_USD", "mean"), s=("Review_Score_Pct", "mean"))
    g = g[g["n"] >= 10]
    if len(g) < 4:
        return "Price vs. review score: genre averages", ""
    r = float(np.corrcoef(g["p"], g["s"])[0, 1])
    note = f" Correlation across the {len(g)} genre averages: r = {r:.2f} (linear only, few points)."
    if r <= -0.3:
        return "Cheaper genres tend to earn higher review scores", note
    if r >= 0.3:
        return "Pricier genres tend to earn higher review scores", note
    return "Across genres, price and review score are only weakly related", note

def rq_answers(active):
    d = df[active]
    if len(d) < 30:
        return [html.P("Fewer than 30 games in view \u2013 loosen the filters to compute the answers.")]
    sc = d["Review_Score_Pct"]
    r1 = d["Release_Year"].corr(sc)
    strength = "very weak" if abs(r1) < .1 else "weak" if abs(r1) < .3 else "moderate"
    em = d.groupby("Era", observed=True)["Review_Score_Pct"].mean()
    ch = []
    for g in GENRES:
        ge = d[d.Genre == g].groupby("Era", observed=True)["Review_Score_Pct"].agg(["mean", "size"])
        ge = ge[ge["size"] >= 5]
        if len(ge) >= 2:
            ch.append((g, ge["mean"].iloc[-1] - ge["mean"].iloc[0]))
    ch.sort(key=lambda t: t[1])
    a1 = (f"r = {r1:+.2f} across {len(d):,} games ({strength} {'negative' if r1 < 0 else 'positive'}). "
          f"Mean score by era: " + ", ".join(f"{e} {v:.0f}%" for e, v in em.items()) + ". "
          "Change within genre, earliest to latest era (pts): " +
          ", ".join(f"{g} {c:+.1f}" for g, c in ch) + ".")
    ic = d["Genre"].isin(["Indie", "Casual"])
    if ic.any() and (~ic).any():
        sh = ic.groupby(d["Era"], observed=True).mean() * 100
        a2 = ("Indie and Casual share by era: " + ", ".join(f"{e} {v:.0f}%" for e, v in sh.items()) +
              f". Their mean score is {sc[ic].mean():.1f}% vs {sc[~ic].mean():.1f}% for the other genres.")
    else:
        a2 = "Indie or Casual games are not in view."
    rp, rr = d["Price_USD"].corr(sc), d["Log_Reviews"].corr(sc)
    byg = [(g, x["Log_Reviews"].corr(x["Review_Score_Pct"])) for g, x in d.groupby("Genre") if len(x) >= 30]
    byg = [t for t in byg if pd.notna(t[1])]
    a3 = f"Price vs score: r = {rp:+.2f}. Review count (log) vs score: r = {rr:+.2f}."
    if len(byg) >= 2:
        lo, hi = min(byg, key=lambda t: t[1]), max(byg, key=lambda t: t[1])
        a3 += f" By genre, review count vs score ranges from {lo[1]:+.2f} ({lo[0]}) to {hi[1]:+.2f} ({hi[0]})."
    qs = [("RQ1", "Is release year related to review score, and does that hold within each genre?", a1),
          ("RQ2", "Has the Indie and Casual share of top sellers changed across release eras, and do they score higher than other genres?", a2),
          ("RQ3", "Are price and review volume related to review score, and does this differ by genre?", a3)]
    return [html.Div([html.H4(f"{k}: {q}"), html.P(a)], className="rq-item") for k, q, a in qs] + [
        html.P("Data = current Steam top sellers, not every release: older games here are survivors, "
               "and recent counts reflect the list, not release volume. Correlations are descriptive.", className="sub")]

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
        t = pd.DataFrame({g: _line_points(active, g, metric)[0] for g in GENRES}).T
        t.columns = BUCKETS
        t = t.dropna(how="all").reset_index().rename(columns={"index": "Genre"})
        return t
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
    fmt = METRICS[metric][2]
    def cell(c, v):
        if pd.isna(v):
            return "\u2013"
        return fmt(v) if (mode == "time" and c != "Genre") else str(v)
    cap = (f"{METRICS[metric][0]} by genre and release year (\u2013 = fewer than {MIN_N} games)"
           if mode == "time" else "Genre averages for the games in view")
    return html.Table([
        html.Caption(cap),
        html.Thead(html.Tr([html.Th(c, scope="col") for c in t.columns])),
        html.Tbody([html.Tr([html.Th(r[c], scope="row") if c == "Genre" else html.Td(cell(c, r[c]))
                             for c in t.columns]) for _, r in t.iterrows()]),
    ], className="data-table")

def card(title, subtitle, *children, cls="", title_id=None):
    return html.Div([html.Div([html.H3(title, id=title_id), html.P(subtitle, className="sub")], className="card-head"),
                     *children], className=f"card {cls}")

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

# Layout CSS for the revised design (Fig. 1). It is injected after {%css%} so these rules win over
# any older .header / .main / .side-views rules from an assets/ stylesheet.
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

/* ---------- main area: left (~60%) beside research questions (~40%) ---------- */
.main { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
        gap: 12px; align-items: start; margin-top: 12px; }
.left-col { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.left-col > * { flex: 0 0 auto; }

.mode-toggle { display: inline-block; }
.mode-toggle label { display: inline-flex !important; align-items: center; gap: 4px;
                     margin-right: 14px; font-size: 13px; }
#metric-wrap { margin: 2px 0 4px; }
.measure-label { font-size: 12px; font-weight: 600; margin-right: 4px; }

/* two small linked charts, side by side, each in its own outlined box */
.side-views { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.side-views .card { padding: 8px 10px; overflow: visible; }
.side-views h3 { font-size: 13px; }

/* research-question panel: full height, one outlined box per question */
.rq { align-self: stretch; overflow-y: auto; }
.rq-buttons { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 8px; }
.rq-item { border: 1px solid #dde1e7; border-radius: 6px; background: #fafbfc;
           padding: 8px 10px; margin: 0 0 8px; font-size: 13px; line-height: 1.4; }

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
  .main { grid-template-columns: 1fr; }
  .stage { grid-template-columns: 1fr; }
}
</style>
"""

app.index_string = (
    "<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}"
    + LAYOUT_CSS +
    "</head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"
)

# Layout (Fig. 1): title row, then one box with KPI strip + filter bar, then the main chart (left)
# beside the research-question panel (right), with the two small linked charts under the main chart.
app.layout = html.Div([
    dcc.Store(id="focus", data="scatter"),
    # Title row (slim, outside the figure's boxes)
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

    html.Div([
        # Left column: three linked views. The focused one is large ("hero"), the other two are
        # thumbnails side by side below it. The Expand button on a thumbnail makes it the hero.
        html.Div(html.Div([
            html.Div([
                html.Div([html.Div([html.H3(id="hero-title"), html.P(id="hero-sub", className="sub hero-sub")],
                                   className="card-head"),
                          expand_btn("scatter")], className="panel-head"),
                html.Div([
                    dcc.RadioItems(id="mode", value="time", inline=True, className="mode-toggle",
                                   options=[{"label": "Trend over time", "value": "time"},
                                            {"label": "Genre averages (price vs. score)", "value": "avg"}]),
                    html.Div([html.Span("Measure: ", className="measure-label"),
                              dcc.RadioItems(id="metric", value="score", inline=True,
                                             className="mode-toggle", style={"display": "inline-block"},
                                             options=[{"label": "Review score", "value": "score"},
                                                      {"label": "Price", "value": "price"},
                                                      {"label": "Share of games", "value": "share"}])],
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
        ], className="stage"), className="left-col"),

        # Right column: research questions + live answers, full height
        html.Div([
            html.H3("Research questions, answered for the games in view"),
            html.Div([html.Button("Show RQ1 chart", id="show-rq1", n_clicks=0, className="btn small"),
                      html.Button("Show RQ2 chart", id="show-rq2", n_clicks=0, className="btn small"),
                      html.Button("Show RQ3 chart", id="show-rq3", n_clicks=0, className="btn small")],
                     className="rq-buttons"),
            html.Div(id="rq-panel"),
        ], className="card rq"),
    ], className="main"),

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
    Output("sr-summary", "children"), Output("data-table-wrap", "children"), Output("rq-panel", "children"),
    Output("scatter", "style"), Output("genre", "style"), Output("year", "style"),
    Input("scatter", "selectedData"), Input("genre", "selectedData"), Input("year", "selectedData"),
    Input("sale", "value"),
    Input("reset", "n_clicks"), Input("mode", "value"), Input("metric", "value"), Input("genres", "value"),
    Input("focus", "data"),
)
def update(sc_sel, ge_sel, yr_sel, sale, n_reset, mode, metric, shown, focus):
    ctrl, active = compute_masks(sale, sc_sel, ge_sel, yr_sel, mode, shown)
    rev = f"r{n_reset}-{mode}-{metric}"
    n_act, n_ctrl = int(active.sum()), int(ctrl.sum())
    label = [html.Span(f"{n_act:,}", className="big"), f" of {TOTAL:,} games "]
    if n_ctrl != TOTAL:
        label.append(html.Span(f"  ({n_ctrl:,} match filters)", className="muted"))
    title, note = hero_insight(mode, metric, active)
    if mode == "time":
        sub = (f"{METRICS[metric][0]} by release year. Averages from fewer than "
               f"{MIN_N} games are hidden. Drag a box over points, or click one, to select.")
        if metric == "share":
            sub += " Action is the majority: untick it in the genre filter to compare the smaller genres."
    else:
        sub = "One shape per genre at its average price and review score; size = number of games." + note
    d = df[active]
    k_score = f"{d['Review_Score_Pct'].mean():.1f}%" if len(d) else "\u2013"
    k_price = f"${d['Price_USD'].mean():.2f}" if len(d) else "\u2013"
    k_sale = f"{d['On_Sale'].mean() * 100:.0f}%" if len(d) else "\u2013"
    summary = f"{title}. {n_act:,} of {TOTAL:,} games in view. A data table with every value follows the charts."
    t = table_df(mode, metric, active)
    table = html_table(t, mode, metric) if len(t) else html.P("No data for the current filters.")
    hs = {k: (HERO_H if focus == k else MINI_H) for k in ("scatter", "genre", "year")}
    return (scatter_fig(ctrl, active, rev, mode, metric, small=focus != "scatter"),
            genre_fig(ctrl, active, rev, hs["genre"]),
            year_fig(ctrl, active, rev, hs["year"]), label, title, sub,
            genre_insight(active), year_insight(active), k_score, k_price, k_sale, summary, table,
            rq_answers(active),
            {"height": f"{hs['scatter']}px"}, {"height": f"{hs['genre']}px"}, {"height": f"{hs['year']}px"})

@app.callback(Output("metric-wrap", "style"), Input("mode", "value"))
def toggle_metric(mode):
    return {} if mode == "time" else {"display": "none"}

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
    Output("sale", "value"), Output("genres", "value"),
    Input("reset", "n_clicks"), Input("mode", "value"), prevent_initial_call=True,
)
def reset(_, __):
    if ctx.triggered_id == "mode":
        return None, no_update, no_update, no_update, no_update
    return None, None, None, ["full", "sale"], GENRES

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
