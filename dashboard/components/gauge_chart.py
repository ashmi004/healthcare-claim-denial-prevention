import plotly.graph_objects as go


def create_denial_gauge(
    denial_probability: float
):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",

            value=denial_probability * 100,

            title={
                "text": "Denial Risk"
            },

            gauge={

                "axis": {
                    "range": [0, 100]
                },

                "bar": {
                    "color": "#00c8d4"
                },

                "steps": [

                    {
                        "range": [0, 35],
                        "color": "#00d084"
                    },

                    {
                        "range": [35, 70],
                        "color": "#f5a623"
                    },

                    {
                        "range": [70, 100],
                        "color": "#ff3b55"
                    },
                ],
            },
        )
    )

    fig.update_layout(

        paper_bgcolor="#111c2e",

        font={
            "color": "white",
            "family": "Arial"
        },

        height=320,
    )

    return fig