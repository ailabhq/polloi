"""Vega-Lite specs for the Report's charts. Every drawn number and label is one the chart data
holds, and every tooltip shows the Report's own text for its point."""

from collections.abc import Sequence
from typing import Any

from polloi import forecast
from polloi.report.charts import Chart, Rule

Spec = dict[str, Any]
type Json = str | float | bool | None | list[Json] | dict[str, Json]

HALF = Rule(
    "always 50%", forecast.ALWAYS_HALF, f"always answering 50% scores {forecast.ALWAYS_HALF}"
)
"""Where the scorecard says always answering 50% scores, in its own words."""
DASHED_RULES = frozenset({"Reference", HALF.name})
"""Dashed: a Forecast's Reference beside the Panel's view's solid rule, and the scorecard's 50%
line."""
ROUND_TITLES = {
    "curve": "mean Shift",
    "event-control": "Event − Control",
    "churn": "churn",
    "spread": "spread ratio",
}
SOLID, DASHED = [1, 0], [6, 4]
LABEL_STEP = 14
ONE: Spec = {"values": [{}]}
"""A one-row dataset, so a rule or label at a fixed place draws once."""
SEPARATORS = str.maketrans("\u2028\u2029", "  ")
"""Vega-Lite compiles a label in a `datum` or a `sort` list into an expression, whose parser
rejects a line or paragraph separator, and SVG text draws neither, so the chart shows a space."""


def spec(chart: Chart) -> Spec:
    return {k: _spaced(v) for k, v in _drawn(chart).items()}


def _spaced(node: Json) -> Json:
    match node:
        case str():
            return node.translate(SEPARATORS)
        case dict():
            return {k: _spaced(v) for k, v in node.items()}
        case list():
            return [_spaced(v) for v in node]
        case _:
            return node


def _drawn(chart: Chart) -> Spec:
    match chart.kind:
        case "curve" | "event-control" | "churn" | "spread":
            return _rounds(chart)
        case "split":
            return _bars(chart, "option")
        case "family-split":
            return _family_split(chart)
        case "picks":
            return _picks(chart)
        case "forecast":
            return _chances(chart)
        case "shares":
            return _option_shares(chart)
        case "brier":
            return _brier(chart)
        case "section-score":
            return _section_score(chart)
        case "calibration" | "section-calibration":
            return _calibration(chart)


def _rows(chart: Chart) -> list[dict[str, Any]]:
    return [
        {"series": s.name, "x": p.x, "value": p.value, "text": p.text, "low": p.low, "high": p.high}
        for s in chart.series
        for p in s.points
    ]


def _tooltip(x_title: str) -> list[dict[str, str]]:
    return [
        {"field": "series", "title": "series"},
        {"field": "x", "title": x_title},
        {"field": "text", "title": "Report"},
    ]


def _colour(chart: Chart) -> dict[str, Any]:
    names = [s.name for s in chart.series]
    legend = {"orient": "top", "title": None} if len(names) > 1 else None
    return {"field": "series", "type": "nominal", "sort": names, "legend": legend}


def _single(body: Spec) -> Spec:
    return {"width": "container", "autosize": {"type": "fit-x", "contains": "padding"}, **body}


def _rule_layers(rules: Sequence[Rule], axis: str, end: float) -> list[Spec]:
    """Each rule across the chart at its value with its Report label beside it, labels stacked
    so rules close together stay readable. Each draws once, from a one-row dataset, under the
    chart's own marks."""
    across = "y" if axis == "x" else "x"
    layers: list[Spec] = []
    for i, rule in enumerate(rules):
        dash = DASHED if rule.name in DASHED_RULES else SOLID
        at = {axis: {"datum": rule.at, "type": "quantitative"}}
        flip = rule.at >= 0.75 * end
        layers += [
            {
                "data": ONE,
                "mark": {"type": "rule", "strokeDash": dash, "opacity": 0.7},
                "encoding": at,
            },
            {
                "data": ONE,
                "mark": {
                    "type": "text",
                    "align": "right" if flip else "left",
                    "baseline": "top",
                    "dx": -4 if flip else 4,
                },
                "encoding": {
                    **at,
                    across: {"value": 2 + LABEL_STEP * i},
                    "text": {"datum": rule.text},
                },
            },
        ]
    return layers


def _rounds(chart: Chart) -> Spec:
    """A line per series over rounds with its band shaded. On the curve, the run's track is
    solid and each Control's dashed, leaving the run's line the round before the Control's
    first, since a Control plays the run's own rounds until its Event's. A lone point's band
    is a bar, and an Event's round is shaded so its rule shows beside a Control's bar there."""
    rows = _rows(chart)
    names = [s.name for s in chart.series]
    run = {p.x: p for p in chart.series[0].points}
    bridges = [
        {"series": s.name, "x": before.x, "value": before.value}
        for s in chart.series[1:]
        if (before := run.get(int(s.points[0].x) - 1)) is not None
    ]
    rounds = range(min(int(r["x"]) for r in rows), max(int(r["x"]) for r in rows) + 1)
    x = {
        "field": "x",
        "type": "quantitative",
        "title": "round",
        "scale": {"domain": [rounds[0] - 0.5, rounds[-1] + 0.5], "nice": False},
        "axis": {"values": list(rounds), "format": "d"},
    }
    y = {"field": "value", "type": "quantitative", "title": ROUND_TITLES[chart.kind]}
    colour = _colour(chart)
    dash = {
        "field": "series",
        "type": "nominal",
        "scale": {"domain": names, "range": [SOLID, *[DASHED] * (len(names) - 1)]},
        "legend": None,
    }
    banded = [r for r in rows if r["low"] is not None]
    alone = {s.name for s in chart.series if len(s.points) == 1}
    layers = [
        {
            "data": ONE,
            "mark": {"type": "rect", "fill": "#888", "opacity": 0.12},
            "encoding": {
                "x": {"datum": rule.at - 0.5, "type": "quantitative"},
                "x2": {"datum": rule.at + 0.5},
            },
        }
        for rule in chart.rules
    ]
    layers += _rule_layers(chart.rules, "x", rounds[-1] + 0.5)
    if chart.kind in ("curve", "event-control"):
        layers.append(
            {
                "data": ONE,
                "mark": {"type": "rule", "opacity": 0.35},
                "encoding": {"y": {"datum": 0, "type": "quantitative"}},
            }
        )
    band = {"x": x, "y": {**y, "field": "low"}, "y2": {"field": "high"}, "color": colour}
    layers += [
        {
            "data": {"values": banded},
            "mark": {"type": "errorband", "opacity": 0.18},
            "encoding": band,
        },
        {
            "data": {"values": [r for r in banded if r["series"] in alone]},
            "mark": {"type": "errorbar", "ticks": True, "thickness": 2},
            "encoding": band,
        },
        {
            "data": {"values": rows + bridges},
            "mark": {"type": "line"},
            "encoding": {"x": x, "y": y, "color": colour, "strokeDash": dash},
        },
        {
            "mark": {"type": "point", "filled": True, "size": 50},
            "encoding": {"x": x, "y": y, "color": colour, "tooltip": _tooltip("round")},
        },
    ]
    height = 240 if chart.kind == "curve" else 150
    return _single({"height": height, "data": {"values": rows}, "layer": layers})


def _share(title: str) -> Spec:
    return {
        "field": "value",
        "type": "quantitative",
        "title": title,
        "scale": {"domain": [0, 100]},
        "axis": {"values": [0, 25, 50, 75, 100]},
    }


def _bars(chart: Chart, x_title: str) -> Spec:
    """One bar per option with the Report's share printed at its end."""
    y = {"field": "x", "type": "nominal", "title": None, "sort": None}
    return _single(
        {
            "data": {"values": _rows(chart)},
            "encoding": {"y": y, "x": _share("%")},
            "layer": [
                {"mark": "bar", "encoding": {"tooltip": _tooltip(x_title)}},
                {
                    "mark": {"type": "text", "align": "left", "dx": 4},
                    "encoding": {"text": {"field": "text"}},
                },
            ],
        }
    )


def _family_split(chart: Chart) -> Spec:
    """Each option's share in each family, the families side by side under each option."""
    return _single(
        {
            "data": {"values": _rows(chart)},
            "mark": "bar",
            "encoding": {
                "y": {"field": "x", "type": "nominal", "title": None, "sort": None},
                "yOffset": {"field": "series", "sort": [s.name for s in chart.series]},
                "x": _share("%"),
                "color": _colour(chart),
                "tooltip": _tooltip("option"),
            },
        }
    )


def _picks(chart: Chart) -> Spec:
    """Each family's Estimates by the variant they picked, beside each Estimate's lift."""
    lifts = {s.name for s in chart.series if s.name.endswith(" lift")}
    rows = _rows(chart)
    family = {"field": "x", "type": "nominal", "title": None, "sort": None}
    picks = [r for r in rows if r["series"] not in lifts]
    return {
        "hconcat": [
            {
                "width": 380,
                "data": {"values": picks},
                "mark": "bar",
                "encoding": {
                    "y": family,
                    "x": {
                        "field": "value",
                        "type": "quantitative",
                        "title": "Estimates picking",
                        "axis": {"tickMinStep": 1, "format": "d"},
                    },
                    "color": {"field": "series", "type": "nominal", "title": "pick"},
                    "tooltip": _tooltip("family"),
                },
            },
            {
                "width": 380,
                "data": {"values": [r for r in rows if r["series"] in lifts]},
                "mark": {"type": "point", "filled": True, "size": 60},
                "encoding": {
                    "y": family,
                    "x": {"field": "value", "type": "quantitative", "title": "lift (%)"},
                    "color": {"field": "series", "type": "nominal", "title": "lift"},
                    "tooltip": _tooltip("family"),
                },
            },
        ],
        "resolve": {"scale": {"color": "independent"}},
    }


def _chances(chart: Chart) -> Spec:
    """Each Estimate's chance of yes as a dot and each family's median as a tick, across the
    Panel's view and the Reference."""
    family = {"field": "x", "type": "nominal", "title": None, "sort": None}
    x = _share("chance of yes (%)")
    rows = _rows(chart)
    names = [s.name for s in chart.series]
    return _single(
        {
            "height": {"step": 34},
            "layer": [
                *_rule_layers(chart.rules, "x", 100),
                {
                    "data": {"values": [r for r in rows if r["series"] == names[0]]},
                    "mark": {"type": "point", "filled": True, "size": 60, "opacity": 0.7},
                    "encoding": {"y": family, "x": x, "tooltip": _tooltip("family")},
                },
                {
                    "data": {"values": [r for r in rows if r["series"] != names[0]]},
                    "mark": {"type": "tick", "thickness": 3, "size": 22},
                    "encoding": {"y": family, "x": x, "tooltip": _tooltip("family")},
                },
            ],
        }
    )


def _option_shares(chart: Chart) -> Spec:
    """A grey bar per option or range, in the order given, for the headline's share with the
    Report's text at its end, a tick for each family's share, and a diamond for the Reference."""
    rows = _rows(chart)
    names = [s.name for s in chart.series]
    headline, *others = names
    option = {
        "field": "x",
        "type": "nominal",
        "title": None,
        "sort": [p.x for p in chart.series[0].points],
    }
    x = _share("share (%)")
    colour = {
        "field": "series",
        "type": "nominal",
        "scale": {"domain": others},
        "legend": {"orient": "top", "title": None} if others else None,
    }
    encoding = {"y": option, "x": x, "tooltip": _tooltip("option")}
    return _single(
        {
            "height": {"step": 34},
            "layer": [
                {
                    "data": {"values": [r for r in rows if r["series"] == headline]},
                    "mark": {"type": "bar", "color": "#999", "opacity": 0.7},
                    "encoding": encoding,
                },
                {
                    "data": {"values": [r for r in rows if r["series"] == headline]},
                    "mark": {"type": "text", "align": "left", "dx": 4},
                    "encoding": {"y": option, "x": x, "text": {"field": "text"}},
                },
                {
                    "data": {
                        "values": [
                            r for r in rows if r["series"] in others and r["series"] != "Reference"
                        ]
                    },
                    "mark": {"type": "tick", "thickness": 3, "size": 22},
                    "encoding": {**encoding, "color": colour},
                },
                {
                    "data": {"values": [r for r in rows if r["series"] == "Reference"]},
                    "mark": {"type": "point", "shape": "diamond", "filled": True, "size": 170},
                    "encoding": {**encoding, "color": colour},
                },
            ],
        }
    )


def _brier(chart: Chart) -> Spec:
    """A bar per scorer for its Brier, a tick for the Panel's view's on the same Forecasts, and a
    dashed rule where always answering 50% scores."""
    return _score_bars(chart, [HALF], max([0.5, *(r["value"] for r in _rows(chart))]))


def _section_score(chart: Chart) -> Spec:
    """As `_brier` for a multi-outcome or numeric section, whose uniform row stands where always
    answering 50% does for yes/no, so it has no rule of its own."""
    return _score_bars(chart, [], max(r["value"] for r in _rows(chart)) or 1)


def _score_bars(chart: Chart, rules: Sequence[Rule], end: float) -> Spec:
    rows = _rows(chart)
    scorer = {"field": "x", "type": "nominal", "title": None, "sort": None}
    bars = chart.series[0].name
    x = {
        "field": "value",
        "type": "quantitative",
        "title": f"{bars} (0 is perfect)",
        "scale": {"domain": [0, end]},
    }
    encoding = {"y": scorer, "x": x, "color": _colour(chart), "tooltip": _tooltip("scorer")}
    return _single(
        {
            "height": {"step": 30},
            "layer": [
                *_rule_layers(rules, "x", end),
                {
                    "data": {"values": [r for r in rows if r["series"] == bars]},
                    "mark": {"type": "bar", "opacity": 0.8},
                    "encoding": encoding,
                },
                {
                    "data": {"values": [r for r in rows if r["series"] != bars]},
                    "mark": {"type": "tick", "thickness": 3, "size": 24},
                    "encoding": encoding,
                },
            ],
        }
    )


def _calibration(chart: Chart) -> Spec:
    """Each bucket's came-true share against its mean Panel's view, sized by its Forecasts, over
    the diagonal where the two are equal."""
    by = {s.name: {p.x: p for p in s.points} for s in chart.series}
    sectioned = chart.kind == "section-calibration"
    counts = {p.x: p for p in chart.series[0].points}
    mean = "mean share" if sectioned else "mean probability"
    means, came = (by.get(n, {}) for n in (mean, "came true"))
    rows = [
        {
            "x": x,
            "forecasts": counts[x].value,
            "mean": p.value,
            "mean_text": p.text,
            "came": came[x].value,
            "came_text": came[x].text,
        }
        for x, p in means.items()
        if x in came and x in counts
    ]
    tooltip = [
        {"field": "x", "title": f"{forecast.PANEL} share" if sectioned else forecast.PANEL},
        {"field": "forecasts", "title": chart.series[0].name},
        {"field": "mean_text", "title": mean},
        {"field": "came_text", "title": "came true"},
    ]
    return {
        "width": 320,
        "height": 320,
        "encoding": {
            "x": {**_share(f"{mean} (%)"), "field": "mean"},
            "y": {**_share("came true (%)"), "field": "came"},
        },
        "layer": [
            {
                "data": {"values": [{"mean": 0, "came": 0}, {"mean": 100, "came": 100}]},
                "mark": {"type": "line", "strokeDash": DASHED, "opacity": 0.5},
            },
            {
                "data": {"values": rows},
                "mark": {"type": "point", "filled": True, "opacity": 0.8},
                "encoding": {
                    "size": {
                        "field": "forecasts",
                        "type": "quantitative",
                        "title": chart.series[0].name,
                        "legend": {"format": "d", "tickMinStep": 1} if rows else None,
                    },
                    "tooltip": tooltip,
                },
            },
        ],
    }
