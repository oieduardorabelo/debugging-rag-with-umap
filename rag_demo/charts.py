"""Standalone Plotly view, including the question selector."""

from html import escape
from textwrap import wrap

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

GREEN = "#00845b"
BLUE = "#597aa4"
INK = "#193553"


def explore(focus, docs, questions, gold, orders, ranks, matrices, query_vectors):
    fig = make_subplots(
        rows=4,
        cols=1,
        row_heights=[0.28, 0.22, 0.22, 0.28],
        vertical_spacing=0.105,
        subplot_titles=[
            "01   Raw cosine distance · top 5 per method",
            "02   Same passages · different indexes",
            "03   Same raw passages · different queries",
            "04   Candidate rank · before and after reranking",
        ],
    )
    ranges, layouts = {}, {}
    for q, methods in orders.items():
        start = len(fig.data)
        vectors = query_vectors[q]
        raw = matrices["Raw"]
        dist = 1 - raw @ vectors[0]

        def tip(j):
            d = docs[j]
            return (
                "<b>"
                + d.id
                + (" · evidence" if j in gold[q] else "")
                + "</b><br>"
                + escape(d.metadata["section"][:54])
                + "<br>"
                + "<br>".join(wrap(escape(d.page_content[:280]), 52))
            )

        def add(trace, row):
            trace.visible = q == focus
            fig.add_trace(trace, row=row, col=1)

        def color(j):
            return GREEN if j in gold[q] else BLUE

        labels, points = [], []
        for i, (method, order) in enumerate(methods.items()):
            r = ranks.at[method, q]
            labels.append(method + "   ·   " + (f"#{r}" if r <= 20 else "miss"))
            points.extend(
                (j, i + (k - 2) * 0.105, f"{method} · #{k + 1}")
                for k, j in enumerate(order[:5])
            )
        labels.append("Known evidence")
        points.extend((j, len(methods), "Source") for j in gold[q])
        add(
            go.Scatter(
                x=[dist[j] for j, _, _ in points],
                y=[y for _, y, _ in points],
                mode="markers",
                marker=dict(
                    size=10,
                    color=[color(j) for j, _, _ in points],
                    line=dict(color="white", width=1),
                ),
                text=[s + "<br>" + tip(j) for j, _, s in points],
                hovertemplate="%{text}<br>Distance %{x:.3f}<extra></extra>",
            ),
            1,
        )

        union = sorted(
            {j for order in methods.values() for j in order[:5]} | set(gold[q]),
            key=lambda j: dist[j],
        )
        ticks = [("● " if j in gold[q] else "") + docs[j].id for j in union]
        for row, names, values in [
            (2, list(matrices), [1 - m[union] @ vectors[0] for m in matrices.values()]),
            (
                3,
                ["Original", "Draft", "Rewrite A", "Rewrite B", "Rewrite C"],
                1 - vectors @ raw[union].T,
            ),
        ]:
            add(
                go.Heatmap(
                    z=np.array(values).tolist(),
                    x=list(range(len(union))),
                    y=names,
                    coloraxis="coloraxis",
                    xgap=2,
                    ygap=2,
                    text=[[tip(j) for j in union] for _ in names],
                    hovertemplate="%{y} · %{z:.3f}<br>%{text}<extra></extra>",
                ),
                row,
            )
        after = methods["Reranked"]
        for i, j in sorted(
            enumerate(methods["Multi-query"]), key=lambda p: p[1] in gold[q]
        ):
            new = after.index(j) + 1
            add(
                go.Scatter(
                    x=[0, 1],
                    y=[i + 1, new],
                    mode="lines+markers",
                    line=dict(
                        width=3 if j in gold[q] else 1.3,
                        color=GREEN if j in gold[q] else "#a1b6cf",
                    ),
                    marker=dict(size=7),
                    text=f"#{i + 1} → #{new}<br>" + tip(j),
                    hovertemplate="%{text}<extra></extra>",
                ),
                4,
            )
        ranges[q] = (start, len(fig.data))
        layouts[q] = {
            "title.text": "<br>".join(wrap(questions.at[q, "question"], 68)),
            "yaxis.ticktext": labels,
        }
        for axis in ["xaxis2", "xaxis3"]:
            layouts[q][axis + ".tickvals"] = list(range(len(union)))
            layouts[q][axis + ".ticktext"] = ticks
            layouts[q][axis + ".range"] = [-0.5, len(union) - 0.5]

    buttons = [
        dict(
            label=q,
            method="update",
            args=[{"visible": [a <= i < b for i in range(len(fig.data))]}, layouts[q]],
        )
        for q, (a, b) in ranges.items()
    ]
    fig.update_layout(
        template="plotly_white",
        height=1480,
        showlegend=False,
        font=dict(family="Arial", color=INK),
        margin=dict(t=140, l=170, r=55, b=50),
        title=dict(x=0.02, y=0.992, font_size=16),
        updatemenus=[
            dict(
                buttons=buttons,
                active=list(ranges).index(focus),
                x=0,
                y=1.035,
                xanchor="left",
                yanchor="bottom",
            )
        ],
        coloraxis=dict(
            colorscale=[[0, "#123a69"], [0.5, "#58a9c5"], [1, "#f2f6f9"]],
            cmin=0,
            cmax=1,
            colorbar=dict(title="Distance", len=0.32, thickness=12),
        ),
    )
    fig.update_yaxes(
        row=1,
        col=1,
        tickmode="array",
        tickvals=list(range(len(labels))),
        range=[len(labels) - 0.5, -0.5],
    )
    for row in [2, 3]:
        fig.update_xaxes(
            row=row, col=1, tickmode="array", tickangle=-45, tickfont_size=10
        )
        fig.update_yaxes(row=row, col=1, autorange="reversed")
    fig.update_xaxes(
        row=4,
        col=1,
        tickvals=[0, 1],
        ticktext=["Multi-query", "Reranked"],
        range=[-0.05, 1.05],
    )
    fig.update_yaxes(row=4, col=1, range=[20.6, 0.4], dtick=1)
    for annotation in fig.layout.annotations:
        annotation.yshift = 8
    for key, val in layouts[focus].items():
        obj, field = key.split(".")
        fig.layout[obj][field] = val
    return fig


def embedding_map(focus, docs, questions, gold, orders, queries, xy, query_xy):
    """Change the selected points independently of the fixed UMAP geometry."""
    methods = list(orders[focus])
    fig = go.Figure()
    tips = [
        f"<b>{d.id}</b> · {escape(d.metadata['section'][:48])}<br>"
        + "<br>".join(wrap(escape(d.page_content[:230]), 52))
        for d in docs
    ]
    hover = "%{text}<extra></extra>"
    fig.add_scatter(
        x=xy[:, 0],
        y=xy[:, 1],
        mode="markers",
        name="Report",
        marker=dict(color="#bbc9d6", size=7),
        text=tips,
        hovertemplate=hover,
    )

    def selection(q):
        data = dict(x=[], y=[], text=[])

        def push(coords, labels):
            data["x"].append(coords[:, 0].tolist())
            data["y"].append(coords[:, 1].tolist())
            data["text"].append(labels)

        for method in methods:
            js = orders[q][method][:5]
            push(xy[js], [f"{method} · #{r}<br>{tips[j]}" for r, j in enumerate(js, 1)])
        push(xy[gold[q]], ["Evidence<br>" + tips[j] for j in gold[q]])
        for sl in (slice(1, 5), slice(0, 1)):
            push(
                query_xy[q][sl],
                ["<br>".join(wrap(escape(s), 52)) for s in queries[q][sl]],
            )
        return data

    styles = [("Top 5", "#165dcc", "circle", 13)] * len(methods) + [
        ("Evidence", GREEN, "circle-open", 22),
        ("Expansions", "#9944bc", "diamond", 12),
        ("Question", "#e65b12", "star", 21),
    ]
    initial = selection(focus)
    for i, (name, color, symbol, size) in enumerate(styles):
        fig.add_scatter(
            **{k: v[i] for k, v in initial.items()},
            mode="markers",
            name=name,
            visible=i == 0 or i >= len(methods),
            hovertemplate=hover,
            marker=dict(
                color=color,
                symbol=symbol,
                size=size,
                line=dict(width=2 if symbol == "circle-open" else 0),
            ),
        )

    def title(q):
        return "<br>".join(wrap(escape(questions.at[q, "question"]), 65))

    q_buttons = [
        dict(
            label=q,
            method="update",
            args=[
                selection(q),
                {"title.text": title(q)},
                list(range(1, len(styles) + 1)),
            ],
        )
        for q in questions.index
    ]
    m_buttons = [
        dict(
            label=m,
            method="restyle",
            args=[
                {"visible": [j == i for j in range(len(methods))]},
                list(range(1, len(methods) + 1)),
            ],
        )
        for i, m in enumerate(methods)
    ]
    coords = np.vstack([xy, *query_xy.values()])

    def axis(values):
        pad = np.ptp(values) * 0.05
        return dict(visible=False, range=[values.min() - pad, values.max() + pad])

    fig.update_layout(
        template="plotly_white",
        height=720,
        margin=dict(l=25, r=25, t=146, b=65),
        title=dict(text=title(focus), x=0.03, y=0.97, font_size=17),
        plot_bgcolor="#f6f9fc",
        font_color=INK,
        hovermode="closest",
        xaxis=axis(coords[:, 0]),
        yaxis=axis(coords[:, 1]),
        legend=dict(orientation="h", y=-0.05, itemclick=False, itemdoubleclick=False),
        updatemenus=[
            dict(
                buttons=q_buttons,
                active=list(questions.index).index(focus),
                x=0,
                y=1.02,
                xanchor="left",
                yanchor="bottom",
            ),
            dict(buttons=m_buttons, x=0.22, y=1.02, xanchor="left", yanchor="bottom"),
        ],
    )
    return fig
