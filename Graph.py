import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, ctx, no_update


df = pd.read_csv("steam_clean.csv", parse_dates=["Release_Date"])
TOTAL = len(df)

# list of all the genres in the cleaned dataset, in order of increasing frequency (for bar chart y-axis)
GENRES = ["Action", "Adventure", "RPG", "Indie", "Casual", "Simulation", "Other"]

# list of all the colours used for the genres in the cleaned dataset, in the same order as GENRES
GENRE_COLOR = {
    "Action": "#CC671B", "Adventure": "#4055AE", "RPG": "#6A2A0B", "Indie": "#603777",
    "Casual": "#AB6437", "Simulation": "#7089F0", "Other": "#696969",
}

# list of all the shapes used for the genres in the cleaned dataset, in the same order as GENRES
GENRE_SYMBOL = {
    "Action": "circle", "Adventure": "square", "RPG": "diamond", "Indie": "triangle-up",
    "Casual": "triangle-down", "Simulation": "pentagon", "Other": "hexagon",
}
# default colours for the context and year bar charts
CONTEXT_GRAY = "#CFCFCF"   
YEAR_COLOR = "#355C7D"     

# Per the Dash documentation, the app layout must be defined at the top level of the script, not inside a function or callback. 
# This is because Dash needs to know the layout of the app before it can start serving requests. If you define the layout inside a function or callback, it will not be available when the app starts, and you will get an error.
_last = int(df["Release_Year"].max())
def _bucket(y):
    return "\u22642015" if y <= 2015 else (f"{y}*" if y == _last else str(y))
BUCKETS = ["\u22642015"] + [(f"{y}*" if y == _last else str(y)) for y in range(2016, _last + 1)]
df["Year_Bucket"] = df["Release_Year"].map(_bucket)

BUCKET_X = list(range(len(BUCKETS)))
MIN_N = 3   #average from fewer than 3 games are hidden.
METRICS = { 
    "score": ("Average positive reviews (%)", "Review_Score_Pct", lambda v: f"{v:.1f}%"),
    "price": ("Average price (USD)", "Price_USD", lambda v: f"${v:.2f}"),
    "count": ("Number of games", None, lambda v: f"{int(v)}"),
} # Key = metric name, Value = (label, column name, formatting function)
 
genre_order = (df["Genre"].value_counts().reindex(GENRES).fillna(0)
               .sort_values(ascending=True).index.tolist())   # Order of genres for consistent plotting
years = list(range(int(df["Release_Year"].min()), int(df["Release_Year"].max()) + 1))
SCORE_MIN = max(0, int(df["Review_Score_Pct"].min()) - 3) # Minimum score for consistent plotting
 

TREND_MARKER_SIZE = 10   
AVG_MAX_SIZE = 56        
AVG_MIN_SIZE = 18        
 
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color="#2b2b2b")
 
#  functions to extract selected values from the selection data returned by Dash callbacks
def _sel_values(sel, key):
    if not sel or not sel.get("points"):
        return None
    return {p[key] for p in sel["points"] if key in p}
 
#  functions to extract selected genre-year pairs from the selection data returned by Dash callbacks
def _sel_pairs(sel):
    if not sel or not sel.get("points"):
        return None
    pairs = {tuple(p["customdata"][:2]) for p in sel["points"]
             if p.get("customdata") and len(p["customdata"]) == 2 and p["customdata"][0] in GENRES}
    return pairs or None
 
#  functions to extract selected genres from the selection data returned by Dash callbacks
def _sel_genres(sel):
    if not sel or not sel.get("points"):
        return None
    gs = {p["customdata"][0] for p in sel["points"]
          if p.get("customdata") and len(p["customdata"]) == 1 and p["customdata"][0] in GENRES}
    return gs or None
 
#  functions to compute the masks for the selected data based on the current filters and selections
def compute_masks(sale, query, sc_sel, ge_sel, yr_sel, mode="time"):
    ctrl = pd.Series(True, index=df.index)
    sale = sale or []
    # The sale filter is a list of strings that can contain "sale" and/or "full". If both are present, we keep all games. 
    # If only "sale" is present, we keep only games that are on sale. If only "full" is present, we keep only games that are not on sale. If neither is present, we keep no games.
    if "sale" in sale and "full" not in sale:
        ctrl &= df["On_Sale"]
    elif "full" in sale and "sale" not in sale:
        ctrl &= ~df["On_Sale"]
    elif not sale:
        ctrl &= False
    if query and query.strip():
        ctrl &= df["Name"].str.contains(query.strip(), case=False, regex=False, na=False)

    # The active mask is a copy of the control mask, which is then further filtered based on the selected genres and years.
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
 
#  functions to compute the average price and review score for each genre in the active mask
def _line_points(mask, genre, metric):
    d = df[mask & (df["Genre"] == genre)]
    col = METRICS[metric][1]
    n = d.groupby("Year_Bucket").size().reindex(BUCKETS).fillna(0)
    if col is None:
        return n, n
    y = d.groupby("Year_Bucket")[col].mean().reindex(BUCKETS)
    return y.where(n >= MIN_N), n
 
#  functions to create the trend figure for the scatter plot
def trend_fig(ctrl, active, rev, metric):
    label, _, fmt = METRICS[metric]
    fig = go.Figure()
    # Add a light gray line for each genre in the control mask, to show the overall trend for that genre.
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
            line=dict(color=GENRE_COLOR[g], width=2.2),
            marker=dict(symbol=GENRE_SYMBOL[g], size=TREND_MARKER_SIZE, color=GENRE_COLOR[g],
                        line=dict(width=0)),
        ))
    # Add annotations for the last point of each genre line, to show the genre name and value.
    ends, all_y = [], []
    for g in GENRES:
        yv, _n = _line_points(active, g, metric)
        valid = yv.dropna()
        all_y += [float(v) for v in valid]
        if len(valid):
            ends.append([g, BUCKETS.index(valid.index[-1]), float(valid.iloc[-1])])
    # If there are any ends, sort them by y-value and adjust the y-values to avoid overlap. Then add annotations for each end point.
    if ends:
        span = (max(all_y) - min(all_y)) or 1.0
        gap = 0.06 * span
        ends.sort(key=lambda e: e[2])
        for i in range(1, len(ends)):          
            if abs(ends[i][1] - ends[i - 1][1]) <= 1 and ends[i][2] - ends[i - 1][2] < gap:
                ends[i][2] = ends[i - 1][2] + gap
        for g, xi, yv in ends:
            fig.add_annotation(x=xi, y=yv, text=g, showarrow=False, xanchor="left",
                               xshift=10, font=dict(size=12, color="#1f2933"))
        lo, hi = min(all_y + [e[2] for e in ends]), max(all_y + [e[2] for e in ends])
        pad = 0.08 * ((hi - lo) or 1.0)
        yrange = [0, hi + pad] if metric != "score" else [lo - pad, hi + pad]
    else:
        yrange = None
    fig.update_layout(
        font=FONT, margin=dict(l=55, r=100, t=8, b=56), height=560, paper_bgcolor="white",
        plot_bgcolor="white", dragmode="select", clickmode="event+select", hovermode="closest",
        uirevision=rev,
        xaxis=dict(title="Release year   (\u22642015 pooled;  * 2026 = Jan-Mar only)",
                   tickmode="array", tickvals=BUCKET_X, ticktext=BUCKETS,
                   range=[-0.5, len(BUCKETS) - 0.5], gridcolor="#eee", zeroline=False,
                   fixedrange=True),   
        yaxis=dict(title=label, gridcolor="#eee", zeroline=False, range=yrange, fixedrange=True),
        showlegend=False,
    )
    # Update the traces to show the selected points with full opacity and the unselected points with reduced opacity. This makes it easier to see which points are selected and which are not.
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                      selector=dict(mode="lines+markers"))
    return fig
 
# functions to create the average figure for the scatter plot 
def avg_fig(ctrl, active, rev):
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
            text=[g] if s else [], textposition="top center", textfont=dict(size=11, color="#1f2933"),
            customdata=[[g]] if s else None, hovertext=hv, hoverinfo="text",
            marker=dict(color=GENRE_COLOR[g], symbol=GENRE_SYMBOL[g], size=sz, sizemode="area",
                        sizeref=sizeref, sizemin=AVG_MIN_SIZE, opacity=0.95,
                        line=dict(width=0)),
        ))
    # If there are no stats, we set the x and y ranges to default values. 
    # Otherwise, we compute the x and y ranges based on the min and max values of the average price and review score for each genre. 
    # We also add some padding to the ranges to make sure that the points are not too close to the edges of the plot.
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
        font=FONT, margin=dict(l=55, r=15, t=8, b=48), height=560, paper_bgcolor="white",
        plot_bgcolor="white", dragmode="select", clickmode="event+select", hovermode="closest",
        uirevision=rev,
        xaxis=dict(title="Average price (USD)", range=xr, gridcolor="#eee", zeroline=False, tickprefix="$"),
        yaxis=dict(title="Average positive reviews (%)", range=yr, gridcolor="#eee", zeroline=False),
        showlegend=False,
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.35)))
    return fig
 
# functions to create the scatter plot figure based on the current mode and metric 
def scatter_fig(ctrl, active, rev, mode="time", metric="score"):
    return trend_fig(ctrl, active, rev, metric) if mode == "time" else avg_fig(ctrl, active, rev)
 
# functions to create the genre bar chart figure based on the current control and active masks 
def genre_fig(ctrl, active, rev):
    all_c = df[ctrl].groupby("Genre").size().reindex(genre_order).fillna(0)
    act_c = df[active].groupby("Genre").size().reindex(genre_order).fillna(0)
    fig = go.Figure()
    fig.add_bar(y=genre_order, x=all_c.values, orientation="h", marker_color=CONTEXT_GRAY,
                name="In view", hovertemplate="%{y}: %{x} games in current filter<extra></extra>")
    fig.add_bar(y=genre_order, x=act_c.values, orientation="h",
                marker_color=[GENRE_COLOR[g] for g in genre_order], name="Highlighted",
                hovertemplate="%{y}: %{x} highlighted<extra></extra>")
    fig.update_layout(
        barmode="overlay", font=FONT, height=290, margin=dict(l=85, r=15, t=6, b=36),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False, dragmode="select",
        clickmode="event+select", uirevision=rev, bargap=0.25,
        xaxis=dict(title="Number of games", gridcolor="#eee"),
        yaxis=dict(categoryorder="array", categoryarray=genre_order),
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    return fig
 
# functions to create the year bar chart figure based on the current control and active masks
def year_fig(ctrl, active, rev):
    all_c = df[ctrl].groupby("Release_Year").size().reindex(years).fillna(0)
    act_c = df[active].groupby("Release_Year").size().reindex(years).fillna(0)
    fig = go.Figure()
    fig.add_bar(x=years, y=all_c.values, marker_color=CONTEXT_GRAY, name="In view",
                hovertemplate="%{x}: %{y} games in current filter<extra></extra>")
    fig.add_bar(x=years, y=act_c.values, marker_color=YEAR_COLOR, name="Highlighted",
                hovertemplate="%{x}: %{y} highlighted<extra></extra>")
    fig.update_layout(
        barmode="overlay", font=FONT, height=290, margin=dict(l=50, r=15, t=6, b=44),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False, dragmode="select",
        clickmode="event+select", uirevision=rev, bargap=0.15,
        xaxis=dict(title="Release year (2026 = Jan-Mar only)", gridcolor="#eee",
                   tickmode="array", tickvals=years[::2] if len(years) > 12 else years),
        yaxis=dict(title="Games", gridcolor="#eee"),
    )
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    return fig
 
# functions to compute the leading and lagging genres for a given metric and active mask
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
 
#  functions to generate insights based on the current mode, metric, and active mask
def hero_insight(mode, metric, active):
    d = df[active]
    if d.empty:
        return "No games match the current filters", ""
    # If the mode is "time", we compute the year with the most releases and the leading and lagging genres for the given metric. If the mode is "avg", we compute the correlation between price and review score across genres.
    if mode == "time":
        if metric == "count":
            yc = d["Release_Year"].value_counts()
            y = int(yc.idxmax())
            partial = " (Jan-Mar only)" if y == _last else ""
            return f"{y} had the most releases: {int(yc.max())} of the {len(d)} games in view{partial}", ""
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
    # If there are fewer than 4 genres with at least 10 games, we return a generic insight. Otherwise, we compute the correlation between price and review score across genres and return an insight based on the correlation value.
    if len(g) < 4:
        return "Price vs. review score: genre averages", ""
    r = float(np.corrcoef(g["p"], g["s"])[0, 1])
    note = f" Correlation across the {len(g)} genre averages: r = {r:.2f}."
    if r <= -0.3:
        return "Cheaper genres tend to earn higher review scores", note
    if r >= 0.3:
        return "Pricier genres tend to earn higher review scores", note
    return "Across genres, price and review score are only weakly related", note
 
# functions to generate insights based on the current active mask 
def genre_insight(active):
    d = df[active]
    if d.empty:
        return "No games in view"
    vc = d["Genre"].value_counts()
    return f"{vc.index[0]} makes up {vc.iloc[0] / len(d) * 100:.0f}% of the games in view"
 
# functions to generate insights based on the current active mask 
def year_insight(active):
    d = df[active]
    if d.empty:
        return "No games in view"
    share = (d["Release_Year"] >= _last - 2).mean() * 100
    return f"{share:.0f}% of the games in view were released in {_last - 2} or later"
 
# functions to create a card component with a title, subtitle, and optional children components
def card(title, subtitle, *children, cls="", title_id=None):
    return html.Div([html.Div([html.H3(title, id=title_id), html.P(subtitle, className="sub")], className="card-head"),
                     *children], className=f"card {cls}")
 
# functions to create a Dash app with a layout and callbacks for interactivity
app = Dash(__name__, title="Steam Top Sellers Explorer")
server = app.server
# The app layout is defined as a Div containing a header, a main section with filters and visualizations, and a footer. 
# The header contains the title of the app and a count of the number of games in view. 

app.layout = html.Div([
    html.Header([
        html.Div([
            html.H1("Steam Top Sellers: how do genres compare on reviews, price and release year?"),
            
        ]),
        html.Div(id="count", className="count"),
    ], className="header"),
 
    html.Div([
        html.Div([
            html.H3("Filters"),
            html.Label("Search by name"), # The main section contains a sidebar with filters for searching by name and sale status, a hero section with a scatter plot and radio buttons for selecting the mode and metric, and side views with bar charts for genres and release years. 
            dcc.Input(id="query", type="text", placeholder="e.g. Elden", debounce=False,
                      className="text-input"),
            html.Label("Sale status"),
            dcc.Checklist(id="sale", value=["full", "sale"],
                          options=[{"label": " Full price", "value": "full"},
                                   {"label": " Discounted", "value": "sale"}],
                          className="checks"),
            html.Button("Reset all filters & selections", id="reset", n_clicks=0, className="btn"),
        ], className="card sidebar"),
 
        html.Div([
            html.Div([html.H3(id="hero-title"), html.P(id="hero-sub", className="sub")],
                     className="card-head"),
            dcc.RadioItems(id="mode", value="time", inline=True, className="mode-toggle",
                           options=[{"label": "Trend over time (lines by genre)", "value": "time"},
                                    {"label": "Genre averages (price vs. review score)", "value": "avg"}]),
            html.Div([html.Span("Measure: ", className="measure-label"),
                      dcc.RadioItems(id="metric", value="score", inline=True, className="mode-toggle",
                                     style={"display": "inline-block"},
                                     options=[{"label": "Avg review score", "value": "score"},
                                              {"label": "Avg price", "value": "price"},
                                              {"label": "Number of games", "value": "count"}])],
                     id="metric-wrap"),
            dcc.Graph(id="scatter", config={"displayModeBar": False}),   
        ], className="card hero"),
 
        html.Div([
            card("Games by genre", "Click or drag across bars to filter by genre.",
                 dcc.Graph(id="genre", config={"displayModeBar": False}), title_id="genre-title"),
            card("Games by release year", "Drag across years to filter by era.",
                 dcc.Graph(id="year", config={"displayModeBar": False}), title_id="year-title"),
        ], className="side-views"),
    ], className="main"),
 
])
 
# The app callback updates the scatter plot, genre bar chart, year bar chart, count of games in view, hero title and subtitle, genre title, and year title based on the selected data from the scatter plot, genre bar chart, year bar chart, sale status filter, search query, reset button clicks, mode selection, and metric selection.
@app.callback(
    Output("scatter", "figure"), Output("genre", "figure"), Output("year", "figure"),
    Output("count", "children"), Output("hero-title", "children"), Output("hero-sub", "children"),
    Output("genre-title", "children"), Output("year-title", "children"),
    Input("scatter", "selectedData"), Input("genre", "selectedData"), Input("year", "selectedData"),
    Input("sale", "value"), Input("query", "value"),
    Input("reset", "n_clicks"), Input("mode", "value"), Input("metric", "value"),
)
# The update function computes the control and active masks based on the current filters and selections, and then generates the scatter plot, genre bar chart, year bar chart, count of games in view, hero title and subtitle, genre title, and year title based on the computed masks. 
# It also returns the number of active and control games in view, and generates insights based on the current mode, metric, and active mask.
def update(sc_sel, ge_sel, yr_sel, sale, query, n_reset, mode, metric):
    ctrl, active = compute_masks(sale, query, sc_sel, ge_sel, yr_sel, mode)
    rev = f"r{n_reset}-{mode}-{metric}"   
    n_act = int(active.sum())
    n_ctrl = int(ctrl.sum())
    label = [html.Span(f"{n_act:,}", className="big"), f" of {TOTAL:,} games "]
    if n_ctrl != TOTAL:
        label.append(html.Span(f"  ({n_ctrl:,} match found)", className="muted"))
    title, note = hero_insight(mode, metric, active)
    if mode == "time":
        sub = (f"{METRICS[metric][0]} by release year, one line per genre. Averages from fewer than "
               "3 games are hidden. Drag a box over points, or click one, to select.")
    else:
        sub = "One shape per genre at its average price and review score; size = number of games." + note
    return (scatter_fig(ctrl, active, rev, mode, metric), genre_fig(ctrl, active, rev),
            year_fig(ctrl, active, rev), label, title, sub,
            genre_insight(active), year_insight(active))
 
#  The toggle_metric function is a callback that updates the style of the metric-wrap div based on the selected mode. 
# If the mode is "time", the metric-wrap div is displayed; otherwise, it is hidden.
@app.callback(Output("metric-wrap", "style"), Input("mode", "value"))
def toggle_metric(mode):
    return {} if mode == "time" else {"display": "none"}
 
# The reset function is a callback that resets the selected data for the scatter plot, genre bar chart, year bar chart, sale status filter, and search query when the reset button is clicked or when the mode is changed. 
@app.callback(
    Output("scatter", "selectedData"), Output("genre", "selectedData"), Output("year", "selectedData"),
    Output("sale", "value"), Output("query", "value"),
    Input("reset", "n_clicks"), Input("mode", "value"), prevent_initial_call=True,
)
def reset(_, __):
    if ctx.triggered_id == "mode":   
        return None, no_update, no_update, no_update, no_update
    return None, None, None, ["full", "sale"], ""
 
 
if __name__ == "__main__":
    app.run(debug=False, port=8050)
 