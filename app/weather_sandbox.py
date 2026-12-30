"""Independent weather experiments for Start 1. No historical records are written here."""
from calendar import month_name
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gamma, norm
import streamlit as st

from ui import PALETTE, clean_plotly


@dataclass(frozen=True)
class Weather:
    mean: float
    sd: float
    wet: float
    depth: float
    cv: float

    @classmethod
    def fitted(cls, row):
        return cls(row["mean"], row["sd"], row["p_wet"],
                   row["shape"] * row["scale"], 1 / np.sqrt(row["shape"]))

    def rainfall(self):
        return gamma(1 / self.cv**2, scale=self.depth * self.cv**2)

    def expected(self, days):
        return days * self.wet * self.depth

    def simulate(self, month, days, draw):
        # Common random quantiles isolate the effect of moving one control.
        rng = np.random.default_rng([179, month, days, draw])
        temperature = self.mean + self.sd * rng.standard_normal(days)
        wet = rng.random(days) < self.wet
        rain = np.where(wet, self.rainfall().ppf(rng.random(days)), 0.)
        return temperature, rain


def distribution(sample, original, trial, rain):
    """Compare probability mass in equal bins, including the first bin at zero."""
    step = 2 if rain else 1
    lo = 0 if rain else np.floor(min(sample.min(), trial.ppf(.005)))
    hi = max(sample.max(), original.ppf(.975), trial.ppf(.975))
    edges = np.arange(lo, hi + step, step)
    centres = (edges[:-1] + edges[1:]) / 2
    unit = "mm" if rain else "°C"
    labels = [f"{a:g} to {b:g} {unit}" for a, b in zip(edges, edges[1:])]
    hover = "%{customdata}<br>%{y:.1f}%<extra>%{fullData.name}</extra>"
    fig = go.Figure()
    fig.add_bar(x=centres, y=np.histogram(sample, edges)[0]*100/len(sample), name="Observed",
                customdata=labels, hovertemplate=hover, marker_color="#4686b4", opacity=.65)
    for fit, label, colour, dash in [(original, "Original", "#e77932", "solid"),
                                     (trial, "Trial", "#16a47b", "dash")]:
        fig.add_scatter(x=centres, y=100*np.diff(fit.cdf(edges)), mode="lines", name=label,
                        customdata=labels, hovertemplate=hover,
                        line=dict(color=colour, width=3, dash=dash))
    fig.update_layout(xaxis_title="Wet-day rain (mm)" if rain else "Temperature (°C)",
                      yaxis_title="Wet days (%)" if rain else "Days (%)",
                      yaxis_rangemode="tozero", hovermode="x unified",
                      legend=dict(orientation="h", y=1.03, yanchor="bottom", font_size=11))
    return clean_plotly(fig, 290)


def daily_figure(temperature, rain):
    x = np.arange(1, len(rain)+1)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.09)
    fig.add_scatter(x=x, y=temperature, row=1, col=1, mode="lines+markers",
                    line_color="#e77932", hovertemplate="Day %{x} · %{y:.1f} °C<extra></extra>")
    fig.add_bar(x=x, y=rain, row=2, col=1, marker_color="#4686b4",
                hovertemplate="Day %{x} · %{y:.2f} mm<extra></extra>")
    fig.update_yaxes(title_text="Temp (°C)", row=1, col=1)
    fig.update_yaxes(title_text="Rain (mm)", range=[0, max(1., rain.max()*1.1)], row=2, col=1)
    fig.update_xaxes(title_text="Day of the month", tick0=1, dtick=3, row=2, col=1)
    fig.update_layout(showlegend=False)
    return clean_plotly(fig, 325)


def reset(prefix, defaults):
    for name, value in defaults.items():
        st.session_state[prefix + name] = value
    st.session_state[prefix + "draw"] = 0


def advance(key):
    st.session_state[key] += 1


# Older Streamlit installations can still run the page as a whole.
@getattr(st, "fragment", lambda fn: fn)
def weather_lab(sample, row, month, days):
    original = Weather.fitted(row)
    prefix = f"weather_trial_{month}_"
    draw_key = prefix + "draw"
    st.session_state.setdefault(draw_key, 0)
    defaults = dict(mean=round(float(original.mean), 1), sd=round(float(original.sd), 1),
                    wet=round(float(original.wet*100), 1), depth=round(float(original.depth), 1),
                    spread=100)
    st.markdown(f"**Can {month_name[month]} have fewer rainy days but just as much rain?**")
    st.write("Change a setting and watch the dashed green line. This experiment uses the selected "
             "month and its length. It leaves the historical record, test and download untouched.")
    st.button("Restore original settings", key=prefix+"reset", on_click=reset, args=(prefix, defaults))

    def control(col, name, label, low, high, step, exact, **kwargs):
        value = col.slider(label, low, high, defaults[name], step, key=prefix+name, **kwargs)
        # Keep the original fit exact at the displayed starting position.
        return exact if value == defaults[name] else value

    left, right = st.columns(2, gap="medium")
    left.markdown("**Daily temperature**")
    mean = control(left, "mean", "Average temperature (°C)", -5., 40., .1, original.mean)
    sd = control(left, "sd", "Temperature variability (°C)", .5, 9., .1, original.sd,
                 help="A larger standard deviation spreads daily temperatures farther from the average.")
    left.caption("Try warming the month by 2 °C. Then widen the spread without moving the average.")
    left.plotly_chart(distribution(sample.temp.dropna(), norm(original.mean, original.sd),
                                  norm(mean, sd), False), use_container_width=True,
                      config={"displayModeBar": False})
    right.markdown("**Rainfall**")
    wet = control(right, "wet", "Chance of a rainy day (%)", 0., 100., .1, original.wet*100)
    depth = control(right, "depth", "Average rain per wet day (mm)", .1, 25., .1, original.depth)
    spread = control(right, "spread", "Rainfall variability (% of original)", 40, 180, 5, 100,
                     help="This scales the wet-day standard deviation relative to the wet-day mean. "
                          "Higher values allow a wider range of daily amounts.")
    trial = Weather(mean, sd, wet/100, depth, original.cv*spread/100)
    right.plotly_chart(distribution(sample.rain[sample.rain > 0], original.rainfall(),
                                   trial.rainfall(), True), use_container_width=True,
                       config={"displayModeBar": False})
    st.caption("Bars show recorded days across all years. Lines show the percentage expected in each "
               "interval. At first the two lines overlap. The rain chart includes wet days only, "
               "so changing their frequency leaves its shape unchanged.")
    st.markdown("**Challenge · Keep the monthly total**")
    st.write("Reduce the chance of rain by at least 20% relative to the original, increase rain per "
             "wet day and stay within 5% of the original expected total.")
    baseline = original.expected(days)
    expected = trial.expected(days)
    change = 100*(expected/baseline-1)
    a, b, c = st.columns(3)
    a.metric("Original expectation", f"{baseline:.1f} mm")
    b.metric("Trial expectation", f"{expected:.1f} mm", f"{change:+.1f}%", delta_color="off")
    c.metric("Expected wet days", f"{days*trial.wet:.1f} of {days}")
    limit = original.wet * 80
    if wet > limit:
        st.info(f"Start by moving the rain chance from {original.wet:.1%} to "
                f"{np.floor(limit*10)/10:.1f}% or less. Then adjust the amount per wet day.")
    elif wet == 0:
        st.info("With no wet days, even a large wet-day amount gives zero rain. Raise the chance above zero.")
    elif abs(change) <= 5 + 1e-10 and depth > original.depth:
        st.success("Challenge met. Fewer wet days now bring more rain each time. "
                   "Could the same monthly total tell you how intense the heaviest half hour was?")
    elif change < 0:
        st.info("The expected total is low. Increase the amount per wet day or move the chance closer to the target.")
    else:
        st.info("The expected total is high. Reduce the amount per wet day.")
    with st.expander("How does the model work?"):
        st.write(f"Expected rainfall = {days} days × {trial.wet:.1%} chance of rain × "
                 f"{depth:.2f} mm per wet day ≈ **{expected:.1f} mm**. "
                 "The expected total is an average over many possible months.")
        st.write("The model draws daily temperatures from a normal distribution and positive rain amounts "
                 "from a gamma distribution. It draws days independently. It can miss heatwaves, storm "
                 "sequences and links between temperature and rainfall. Daily amounts cannot establish "
                 "storm intensity within the day.")

    st.markdown("**One possible month**")
    st.button("Generate a new month", key=prefix+"generate", on_click=advance, args=(draw_key,))
    draw = st.session_state[draw_key]
    temperature, rain = trial.simulate(month, days, draw)
    st.write(f"Simulated {month_name[month]} · example {draw+1} · **{np.count_nonzero(rain)} wet days** "
             f"· **{rain.sum():.1f} mm** of rain · **{temperature.mean():.1f} °C** on average.")
    st.plotly_chart(daily_figure(temperature, rain), use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Moving a slider reuses the same random draws. Generate another month to see how much "
               "the outcome can vary with identical settings.")
