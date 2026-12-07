"""Main multi-page Dash application entry point."""

import dash
from dash import Dash, Input, Output, dcc, html

app = Dash(
    __name__,
    use_pages=True,
    suppress_callback_exceptions=True,
    title="Diabetes Analytics & ML Dashboard",
)
server = app.server

NAV_ITEMS = [
    {"label": "Overview", "path": "/"},
    {"label": "Patient Analysis", "path": "/patient-analysis"},
    {"label": "Model Performance", "path": "/model-performance"},
    {"label": "Diabetes Prediction", "path": "/prediction"},
]

app.layout = html.Div(
    [
        dcc.Location(id="url", refresh=False),
        html.Div(
            [
                html.Div(
                    [
                        html.H1("Diabetes Analytics Dashboard"),
                        html.P("BRFSS 2015 Health Indicators — EDA & Machine Learning Pipeline"),
                    ],
                    className="header-brand",
                ),
                html.Nav(id="top-nav-links", className="nav-links"),
            ],
            className="header",
        ),
        dash.page_container,
    ],
    className="main-container",
)


@app.callback(
    Output("top-nav-links", "children"),
    Input("url", "pathname"),
)
def update_nav_active(pathname: str | None):
    """Highlight the currently active page tab in the header."""
    current = pathname or "/"
    links = []
    for item in NAV_ITEMS:
        is_active = current == item["path"]
        cls = "nav-link active" if is_active else "nav-link"
        links.append(dcc.Link(item["label"], href=item["path"], className=cls))
    return links


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
