"""Interactive matplotlib + ipywidgets labs for Start 11 (sediment yield)."""

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import sediment_budget as sb
from .observed_erosion import load_site


def _toy_route(supplies, caps, retention_pct):
    rows = []
    incoming = 0.0
    for i, (local, tc) in enumerate(zip(supplies, caps), start=1):
        available = incoming + local
        outgoing = min(available, tc)
        deposit = available - outgoing
        net_loss = local - deposit
        rows.append(
            dict(
                cell=f"Cell {i}",
                incoming=incoming,
                local=local,
                available=available,
                capacity=tc,
                deposit=deposit,
                net_loss=net_loss,
                outgoing=outgoing,
                status="Transport-limited" if deposit > 1e-9 else "Detachment-limited",
            )
        )
        incoming = outgoing
    delivered = incoming
    stored = delivered * retention_pct / 100.0
    exported = delivered - stored
    gross = float(sum(supplies))
    sdr = 100.0 * exported / gross if gross > 0 else 0.0
    return pd.DataFrame(rows), dict(
        gross=gross,
        deposition=float(sum(r["deposit"] for r in rows)),
        delivered=delivered,
        storage=stored,
        exported=exported,
        sdr=sdr,
    )


def toy_poe_lab():
    """Three-cell hillslope lab with prediction check and live matplotlib plots."""
    guess = w.RadioButtons(
        options=[
            "Cell 1 (upper slope)",
            "Cell 2 (mid-slope)",
            "Cell 3 (footslope)",
            "No cell deposits sediment",
        ],
        index=None,
        description="Prediction:",
        layout=w.Layout(width="95%"),
    )
    lock_btn = w.Button(description="Check prediction", button_style="primary", icon="check")
    verdict = w.HTML()

    s1 = w.FloatSlider(description="Supply 1", min=0, max=80, step=5, value=40, continuous_update=False)
    s2 = w.FloatSlider(description="Supply 2", min=0, max=80, step=5, value=40, continuous_update=False)
    s3 = w.FloatSlider(description="Supply 3", min=0, max=80, step=5, value=20, continuous_update=False)
    c1 = w.FloatSlider(description="TC 1", min=0, max=120, step=5, value=50, continuous_update=False)
    c2 = w.FloatSlider(description="TC 2", min=0, max=120, step=5, value=55, continuous_update=False)
    c3 = w.FloatSlider(description="TC 3", min=0, max=120, step=5, value=60, continuous_update=False)
    ret = w.IntSlider(description="Storage %", min=0, max=100, step=5, value=25, continuous_update=False)
    explain = w.HTML()

    def _draw(sup1, sup2, sup3, cap1, cap2, cap3, hold):
        df, summary = _toy_route([sup1, sup2, sup3], [cap1, cap2, cap3], hold)
        x = np.arange(len(df))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")

        b_in = ax1.bar(x, df["incoming"], color="#5c9ead", width=0.58, label="Incoming")
        b_loc = ax1.bar(x, df["local"], bottom=df["incoming"], color="#09695e", width=0.58, label="Local supply")
        ax1.plot(x, df["capacity"], "o--", color="#c65216", lw=2.2, ms=8, label="Transport capacity (TC)")
        for i, row in df.iterrows():
            if row["deposit"] > 1e-9:
                ax1.annotate(
                    f"dep {row['deposit']:.0f}",
                    xy=(i, row["available"]),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    color="#b82e1d",
                    fontweight="bold",
                )
        ax1.set(
            xticks=x,
            xticklabels=df["cell"],
            ylabel="Mass (t/yr)",
            title="Available load vs transport capacity",
            ylim=(0, max(10.0, float(max(df["available"].max(), df["capacity"].max())) * 1.24)),
        )
        ax1.legend(fontsize=8.5, loc="upper left")
        ax1.spines[["top", "right"]].set_visible(False)

        labels = df["cell"].tolist() + ["Outlet yield"]
        vals = df["net_loss"].tolist() + [summary["exported"]]
        colors = ["#b82e1d" if v > 0 else "#2b6cb0" for v in df["net_loss"]] + ["#215581"]
        bars = ax2.bar(np.arange(len(labels)), vals, color=colors, width=0.58)
        ax2.axhline(0, color="#3b4d5a", lw=0.9)
        ax2.bar_label(bars, fmt="%+.1f", padding=3, fontsize=8.5)
        lo = min(0.0, min(vals)) * 1.22
        hi = max(10.0, max(vals)) * 1.22
        ax2.set(
            xticks=np.arange(len(labels)),
            xticklabels=labels,
            ylabel="t/yr (+ loss, − gain)",
            title="Signed net loss and outlet yield",
            ylim=(lo, hi),
        )
        ax2.spines[["top", "right"]].set_visible(False)
        plt.show()
        plt.close(fig)

        dep_cells = df.loc[df["deposit"] > 1e-9, "cell"].tolist()
        neg_cells = df.loc[df["net_loss"] < -1e-9, "cell"].tolist()
        explain.value = (
            f"<b>Budget check:</b> Gross <b>{summary['gross']:.1f}</b> | "
            f"Hillslope deposition <b>{summary['deposition']:.1f}</b> | "
            f"Channel storage <b>{summary['storage']:.1f}</b> | "
            f"Outlet yield <b>{summary['exported']:.1f} t/yr</b> (<b>SDR {summary['sdr']:.1f}%</b>). "
            + (
                f"Deposition in <b>{', '.join(dep_cells)}</b> (available &gt; TC). "
                if dep_cells
                else "Every cell stays detachment-limited (available ≤ TC). "
            )
            + (
                f"<b>{', '.join(neg_cells)}</b> flip to net gain (−)."
                if neg_cells
                else ""
            )
        )

    def _check(_):
        if guess.value is None:
            verdict.value = "<span style='color:#8e3410'>Select a prediction first.</span>"
            return
        df, _ = _toy_route([40, 40, 20], [50, 55, 60], 25)
        first = df.loc[df["deposit"] > 1e-9, "cell"].iloc[0]
        if guess.value.startswith(first):
            verdict.value = (
                "<span style='color:#08554b'><b>Correct.</b> Cell 1 passes (40 ≤ 50), "
                "but Cell 2 receives 40 + 40 = 80 t/yr against TC = 55 t/yr, so 25 t/yr deposit there first.</span>"
            )
        else:
            verdict.value = (
                f"<span style='color:#8e3410'><b>Try again.</b> Under the defaults, <b>{first}</b> deposits first "
                "(available 80 &gt; TC 55). Move the sliders to test how TC shifts the first depositional cell.</span>"
            )

    lock_btn.on_click(_check)
    out = w.interactive_output(
        _draw,
        dict(sup1=s1, sup2=s2, sup3=s3, cap1=c1, cap2=c2, cap3=c3, hold=ret),
    )
    pred_box = w.VBox(
        [
            w.HTML("<b>Predict first:</b> with Supply 40/40/20 and TC 50/55/60 t/yr, which cell deposits sediment first?"),
            guess,
            w.HBox([lock_btn, verdict]),
        ],
        layout=w.Layout(border="1px solid #d2e3df", padding="8px 12px", border_radius="8px", margin="0 0 8px 0"),
    )
    display(pred_box, w.VBox([w.HBox([s1, s2, s3]), w.HBox([c1, c2, c3]), ret]), out, explain)
    return dict(guess=guess, supplies=(s1, s2, s3), caps=(c1, c2, c3), retention=ret)


def _sdr_curve(data, retention_pct):
    ks = [0, 2, 5, 10, 15, 20, 30, 40, 60, 80, 100]
    sdrs = [100.0 * sb.route(data, capacity=k, retention=retention_pct).summary["SDR"] for k in ks]
    return ks, sdrs


def budget_poe_lab(data):
    """Catchment sediment budget and SDR response curve with prediction check."""
    sdr_guess = w.IntSlider(description="Pred. SDR %", min=0, max=100, step=5, value=50, continuous_update=False)
    stor_guess = w.RadioButtons(
        options=[
            "No — channel storage acts only after hillslope routing",
            "Yes — higher storage pushes deposition back upslope",
        ],
        index=None,
        description="Net map?",
        layout=w.Layout(width="95%"),
    )
    check_btn = w.Button(description="Check prediction", button_style="primary", icon="check")
    verdict = w.HTML()

    capacity = w.FloatSlider(description="TC₀ (t/yr)", min=0, max=100, step=1, value=20, continuous_update=False)
    retention = w.IntSlider(description="Storage (%)", min=0, max=100, step=5, value=0, continuous_update=False)
    explain = w.HTML()
    high = float(max(1.0, np.nanpercentile(data.gross, 98)))
    sdr_cache = {}

    def _draw(k, hold):
        run = sb.route(data, capacity=float(k), retention=int(hold))
        d = run.summary
        hold_key = int(hold)
        if hold_key not in sdr_cache:
            sdr_cache[hold_key] = _sdr_curve(data, hold_key)
        ks, sdrs = sdr_cache[hold_key]

        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
        im0 = axes[0, 0].imshow(data.gross, cmap="YlOrRd", vmin=0, vmax=high, interpolation="nearest")
        axes[0, 0].set_title("Gross source (t/ha/yr)")
        axes[0, 0].set_axis_off()
        fig.colorbar(im0, ax=axes[0, 0], shrink=0.82, extend="max", label="t/ha/yr")

        im1 = axes[0, 1].imshow(run.net, cmap="RdBu_r", vmin=-high, vmax=high, interpolation="nearest")
        axes[0, 1].set_title("Net hillslope loss · blue gains, red loses")
        axes[0, 1].set_axis_off()
        fig.colorbar(im1, ax=axes[0, 1], shrink=0.82, extend="both", label="t/ha/yr")

        b = axes[1, 0]
        vals = [d["deposition"], d["channel_storage"], d["yield_t_yr"]]
        bars = b.barh(["Hillslope\ndeposition", "Channel\nstorage", "Outlet\nyield"], vals, color=["#cd9151", "#937651", "#215581"])
        b.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
        b.set(xlabel="Mass (t/yr)", title="Where does the gross source go?", xlim=(0, max(1.0, d["gross"] * 1.22)))
        b.spines[["top", "right"]].set_visible(False)

        c = axes[1, 1]
        c.plot(ks, sdrs, color="#176675", lw=2.3, label=f"Storage = {hold_key}%")
        c.scatter([k], [100.0 * d["SDR"]], color="#c65216", s=75, zorder=4, edgecolor="white", label=f"Current: {100 * d['SDR']:.1f}%")
        c.set(xlabel="TC₀ (t/yr)", ylabel="SDR (%)", ylim=(0, 105), title="SDR response to transport capacity")
        c.legend(fontsize=8.5, loc="lower right")
        c.spines[["top", "right"]].set_visible(False)
        plt.show()
        plt.close(fig)

        n_active = int(data.active.sum())
        n_dep = int(np.sum(data.active & (run.deposition > 1e-6)))
        n_sink = int(np.sum(data.active & (run.net < -1e-6)))
        explain.value = (
            f"<b>{data.site}:</b> Gross <b>{d['gross']:.1f}</b> | "
            f"Net hillslope <b>{d['net_hillslope']:.1f}</b> | Outlet <b>{d['yield_t_yr']:.1f} t/yr</b> | "
            f"<b>SDR {100 * d['SDR']:.1f}%</b> | Specific yield <b>{d['specific_yield']:.2f} t/ha/yr</b> | "
            f"Balance <code>{d['balance_error']:.1e}</code> t/yr.<br>"
            f"Active hillslopes ({n_active:,} cells): <b>{n_dep:,}</b> deposit sediment ({100*n_dep/n_active:.1f}%) "
            f"and <b>{n_sink:,}</b> flip to net gain (−) ({100*n_sink/n_active:.1f}%)."
        )

    def _check(_):
        if stor_guess.value is None:
            verdict.value = "<span style='color:#8e3410'>Answer both prediction prompts first.</span>"
            return
        ref_sdr = 100.0 * sb.route(data, capacity=20.0, retention=0).summary["SDR"]
        gap = abs(sdr_guess.value - ref_sdr)
        stor_ok = stor_guess.value.startswith("No")
        verdict.value = (
            f"<span style='color:{'#08554b' if stor_ok else '#8e3410'}'>"
            f"<b>SDR at TC₀=20, Storage=0%:</b> {ref_sdr:.1f}% (your estimate: {sdr_guess.value}%, difference: {gap:.1f} pp). "
            + (
                "<b>Storage:</b> correct — reach-scale retention acts only after hillslope delivery, leaving the Net map unchanged."
                if stor_ok
                else "<b>Storage:</b> drag Storage % below and confirm that the Net map stays identical while outlet yield falls."
            )
            + "</span>"
        )

    check_btn.on_click(_check)
    out = w.interactive_output(_draw, dict(k=capacity, hold=retention))
    pred_box = w.VBox(
        [
            w.HTML("<b>Predict first:</b> at <code>TC₀ = 20 t/yr</code> and <code>Storage = 0%</code>, estimate the catchment SDR and whether channel storage changes the hillslope Net map."),
            w.HBox([sdr_guess, stor_guess]),
            w.HBox([check_btn, verdict]),
        ],
        layout=w.Layout(border="1px solid #d2e3df", padding="8px 12px", border_radius="8px", margin="0 0 8px 0"),
    )
    display(pred_box, w.HBox([capacity, retention]), out, explain)
    return capacity, retention


def path_explorer(data, run, k0=20.0, hold=0):
    """Interactive matplotlib D8 path tracer with layer selector and longitudinal profile."""
    downstream = dict(zip(data.u.tolist(), data.v.tolist()))
    high = float(max(1.0, np.nanpercentile(data.gross, 98)))
    tc_hi = float(max(1.0, np.nanpercentile(run.tc, 95))) if np.isfinite(run.tc).any() else 10.0

    tables = load_site(data.folder).tables
    frn_points = []
    for key in ("Pu", "Cs"):
        if key not in tables:
            continue
        frame = tables[key]
        for row in frame.itertuples():
            if data.active[row.row, row.col]:
                frn_points.append((f"{key} · {row.ID} (Z={row.Z:.1f})", int(np.ravel_multi_index((row.row, row.col), data.inside.shape)), row.row, row.col))

    options = [
        ("Highest gross source", int(np.nanargmax(data.gross))),
        ("Most deposition on a source cell", int(np.nanargmax(np.where(data.active, run.deposition, np.nan)))),
    ]
    if np.nanmin(run.net) < 0:
        options.append(("Largest net gain", int(np.nanargmin(run.net))))
    options.extend((label, idx) for label, idx, _, _ in frn_points)

    layer_menu = w.ToggleButtons(
        options=[("Net loss", "net"), ("Gross", "gross"), ("Deposition", "dep"), ("Capacity (TC)", "tc")],
        value="net",
        description="Layer:",
    )
    start_menu = w.Dropdown(options=options, description="Start at:", layout=w.Layout(width="420px"))
    show_frn = w.Checkbox(value=False, description="Show FRN sites")
    summary_html = w.HTML()

    layer_specs = {
        "net": (run.net, "RdBu_r", -high, high, "Net loss (t/ha/yr)", "both"),
        "gross": (data.gross, "YlOrRd", 0, high, "Gross source (t/ha/yr)", "max"),
        "dep": (run.deposition, "Blues", 0, high, "Deposition (t/ha/yr)", "max"),
        "tc": (run.tc, "viridis", 0, tc_hi, "Transport capacity (t/yr)", "max"),
    }

    def _draw(layer_key, start_idx, frn_on):
        path = [int(start_idx)]
        guard = 0
        while path[-1] != data.outlet and path[-1] in downstream and guard < 10000:
            path.append(downstream[path[-1]])
            guard += 1
        pr, pc = np.unravel_index(path, data.inside.shape)

        # Build longitudinal profile over hillslope segment + first 3 channel cells
        steps, avail_list, tc_list, dep_mask = [], [], [], []
        chan_seen = 0
        for step, (r, c) in enumerate(zip(pr, pc)):
            is_hill = bool(data.hills[r, c])
            if not is_hill:
                chan_seen += 1
            if chan_seen > 3 and len(steps) > 5:
                break
            local = float(np.nan_to_num(data.gross[r, c]) * data.ha) if is_hill else 0.0
            avail = float(run.incoming[r, c] + local)
            tc_val = float(run.tc[r, c]) if is_hill else np.nan
            dep_val = float(np.nan_to_num(run.deposition[r, c])) if is_hill else 0.0
            steps.append(step)
            avail_list.append(avail)
            tc_list.append(tc_val)
            dep_mask.append(dep_val > 1e-6)

        arr, cmap, vmin, vmax, label, extend = layer_specs[layer_key]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
        im = ax1.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax1.plot(pc, pr, color="#ff7a00", lw=2.2, label="D8 path")
        ax1.scatter(pc[0], pr[0], facecolors="none", edgecolors="#003b89", s=95, lw=2, zorder=4, label="Start")
        ax1.scatter(pc[-1], pr[-1], marker="*", s=120, color="black", zorder=5, label="Outlet")
        if frn_on and frn_points:
            fr = [r for _, _, r, _ in frn_points]
            fc = [c for _, _, _, c in frn_points]
            ax1.scatter(fc, fr, s=26, color="#7b360c", edgecolor="white", lw=0.7, zorder=4, label="FRN sites")
        ax1.set_title(f"{data.site} · TC₀ = {k0:g} t/yr, Storage = {hold}%")
        ax1.set_axis_off()
        ax1.legend(fontsize=8, loc="lower left")
        fig.colorbar(im, ax=ax1, label=label, shrink=0.82, extend=extend)

        steps_arr = np.array(steps)
        avail_arr = np.array(avail_list)
        tc_arr = np.array(tc_list)
        dep_arr = np.array(dep_mask)
        ax2.plot(steps_arr, avail_arr, color="#09695e", lw=2.0, label="Available (incoming + local)")
        ax2.plot(steps_arr, tc_arr, "--", color="#c65216", lw=2.0, label="Transport capacity (TC)")
        if dep_arr.any():
            ax2.scatter(steps_arr[dep_arr], avail_arr[dep_arr], color="#b82e1d", s=40, zorder=4, label="Deposition occurs")
        ax2.set(
            xlabel="Downstream step along D8 path",
            ylabel="Mass (t/yr)",
            title="Where does available load exceed TC?",
        )
        ax2.legend(fontsize=8)
        ax2.spines[["top", "right"]].set_visible(False)
        plt.show()
        plt.close(fig)

        r0, c0 = int(pr[0]), int(pc[0])
        is_h = bool(data.hills[r0, c0])
        gross0 = float(data.gross[r0, c0]) if np.isfinite(data.gross[r0, c0]) else np.nan
        dep0 = float(run.deposition[r0, c0]) if np.isfinite(run.deposition[r0, c0]) else np.nan
        net0 = float(run.net[r0, c0]) if np.isfinite(run.net[r0, c0]) else np.nan
        tc0 = float(run.tc[r0, c0]) if is_h else np.nan
        regime = "Transport-limited" if (is_h and dep0 > 1e-6) else ("Detachment-limited" if is_h else "Channel / outlet")
        summary_html.value = (
            f"<b>Start cell ({r0}, {c0}) — {regime}</b> | "
            f"Area {data.area[r0, c0]:.3f} ha | Gradient {data.gradient[r0, c0]*100:.1f}% | "
            f"Gross {gross0:.2f} | Dep {dep0:.2f} | Net <b>{net0:+.2f} t/ha/yr</b> | "
            f"TC {tc0:.2f} t/yr | Path length {len(path)-1} steps"
        )

        ledger = pd.DataFrame(
            dict(
                row=pr,
                col=pc,
                area_ha=data.area[pr, pc],
                incoming=run.incoming[pr, pc],
                local=np.nan_to_num(data.gross[pr, pc]) * data.ha,
                capacity=run.tc[pr, pc],
                deposit=np.nan_to_num(run.deposition[pr, pc]) * data.ha,
                outgoing=run.flux[pr, pc],
                channel_storage=0.0,
            )
        )
        ledger.loc[len(path) - 1, "channel_storage"] = run.summary["channel_storage"]
        assert np.allclose(
            ledger["incoming"] + ledger["local"],
            ledger["deposit"] + ledger["outgoing"] + ledger["channel_storage"],
        )
        display(ledger.head(8).round(3))

    out = w.interactive_output(_draw, dict(layer_key=layer_menu, start_idx=start_menu, frn_on=show_frn))
    display(w.VBox([layer_menu, w.HBox([start_menu, show_frn])]), out, summary_html)
    return layer_menu, start_menu, show_frn


def frn_poe_lab(data):
    """FRN tracer comparison with prediction check, live TC0 slider and matplotlib plots."""
    tables = {k: v for k, v in load_site(data.folder).tables.items() if k in ("Pu", "Cs")}
    guess = w.RadioButtons(
        options=[
            "Gross RUSLE can match depositional points by tuning K or C",
            "Only routed net loss can produce negative values for depositional points",
        ],
        index=None,
        description="Prediction:",
        layout=w.Layout(width="95%"),
    )
    check_btn = w.Button(description="Check prediction", button_style="primary", icon="check")
    verdict = w.HTML()

    tracer = w.Dropdown(description="Tracer", options=list(tables))
    sign = w.Dropdown(
        description="Z meaning",
        options=[
            ("Unverified (inspect raw)", 0),
            ("Positive = net loss (hypothesis)", 1),
            ("Positive = net gain (hypothesis)", -1),
        ],
    )
    tc0 = w.FloatSlider(description="TC₀ (t/yr)", min=0, max=100, step=1, value=20, continuous_update=False)
    explain = w.HTML()

    def _draw(tracer_key, conv, k):
        sites = tables[tracer_key]
        rc = (sites.row.to_numpy(), sites.col.to_numpy())
        ok = data.active[rc]
        view = sites.loc[ok, ["ID", "row", "col", "Z"]].copy().reset_index(drop=True)
        run = sb.route(data, capacity=float(k), retention=0)
        view["Gross"] = data.gross[rc][ok]
        view["Deposition"] = run.deposition[rc][ok]
        view["Net loss"] = run.net[rc][ok]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
        if conv == 0:
            colors = np.where(view["Net loss"] < 0, "#2b6cb0", "#c65216")
            ax1.scatter(view["Gross"], view["Net loss"], c=colors, s=55, edgecolor="white", lw=0.7, zorder=3)
            hi = max(1.0, float(view["Gross"].max())) * 1.08
            ax1.plot([0, hi], [0, hi], "--", color="grey", lw=1.2, label="Net = Gross")
            ax1.axhline(0, color="#3b4d5a", lw=0.8)
            ax1.set(
                xlabel="Gross RUSLE loss (t/ha/yr)",
                ylabel="Modelled net loss (t/ha/yr)",
                title=f"{data.site} · {tracer_key} (Z unverified, TC₀ = {k:g})",
            )
            ax1.legend(fontsize=8.5)
            n_neg = int((view["Net loss"] < 0).sum())
            explain.value = (
                f"<b>{len(view)} of {len(sites)} {tracer_key} sites</b> lie on active hillslopes. "
                f"At <code>TC₀ = {k:g} t/yr</code>, <b>{n_neg}</b> show net gain (−) in blue. "
                "Verify sign convention, support and period of <code>Z</code> before scoring errors."
            )
        else:
            obs = conv * view["Z"]
            for label, col, color in [("Gross (RUSLE)", "Gross", "#cd9151"), ("Net (routed)", "Net loss", "#09695e")]:
                ax1.scatter(obs, view[col], label=label, color=color, s=50, edgecolor="white", lw=0.7, zorder=3)
            lo = min(float(obs.min()), float(view["Net loss"].min()), 0.0)
            hi = max(float(obs.max()), float(view["Gross"].max()), 1.0) * 1.08
            ax1.plot([lo, hi], [lo, hi], "--", color="grey", lw=1.2, label="1:1 line")
            ax1.axhline(0, color="#3b4d5a", lw=0.8)
            ax1.axvline(0, color="#3b4d5a", lw=0.8)
            ax1.set(
                xlabel="Assumed FRN net loss (t/ha/yr)",
                ylabel="Modelled rate (t/ha/yr)",
                title=f"Illustrative only · {tracer_key} (TC₀ = {k:g})",
            )
            ax1.legend(fontsize=8.5)
            g_rmse = float(np.sqrt(np.mean((view["Gross"] - obs) ** 2)))
            n_rmse = float(np.sqrt(np.mean((view["Net loss"] - obs) ** 2)))
            explain.value = (
                f"<b>Illustrative comparison only (not a calibration):</b> "
                f"Gross RMSE <b>{g_rmse:.1f}</b> vs Net RMSE <b>{n_rmse:.1f} t/ha/yr</b>. "
                "Slide <code>TC₀</code> to see how deposition shifts sites vertically, "
                "and toggle <b>Z meaning</b> to verify the sign effect."
            )
        ax1.spines[["top", "right"]].set_visible(False)

        order = np.argsort(view["Net loss"].to_numpy())
        y_pos = np.arange(len(view))
        ax2.barh(y_pos - 0.18, view["Gross"].to_numpy()[order], height=0.36, color="#cd9151", label="Gross")
        net_sorted = view["Net loss"].to_numpy()[order]
        ax2.barh(
            y_pos + 0.18,
            net_sorted,
            height=0.36,
            color=np.where(net_sorted < 0, "#2b6cb0", "#09695e"),
            label="Net (+ loss, − gain)",
        )
        ax2.axvline(0, color="#3b4d5a", lw=0.9)
        ax2.set(
            yticks=y_pos,
            yticklabels=view["ID"].to_numpy()[order],
            xlabel="Rate (t/ha/yr)",
            title="Gross vs net at each FRN site",
        )
        ax2.tick_params(axis="y", labelsize=7.5)
        ax2.legend(fontsize=8, loc="lower right")
        ax2.spines[["top", "right"]].set_visible(False)
        plt.show()
        plt.close(fig)
        display(view.round(2))

    def _check(_):
        if guess.value is None:
            verdict.value = "<span style='color:#8e3410'>Select a prediction first.</span>"
            return
        if guess.value.startswith("Only routed"):
            verdict.value = (
                "<span style='color:#08554b'><b>Correct.</b> RUSLE produces A ≥ 0 everywhere; tuning K or C can only rescale loss, never create deposition.</span>"
            )
        else:
            verdict.value = (
                "<span style='color:#8e3410'><b>Try again.</b> Because R, K, LS, C and P are all non-negative, gross RUSLE can never predict net gain (&lt; 0).</span>"
            )

    check_btn.on_click(_check)
    out = w.interactive_output(_draw, dict(tracer_key=tracer, conv=sign, k=tc0))
    pred_box = w.VBox(
        [
            w.HTML("<b>Predict first:</b> when comparing against FRN point estimates that include deposition, which model output can represent both erosion and deposition?"),
            guess,
            w.HBox([check_btn, verdict]),
        ],
        layout=w.Layout(border="1px solid #d2e3df", padding="8px 12px", border_radius="8px", margin="0 0 8px 0"),
    )
    display(pred_box, w.HBox([tracer, sign, tc0]), out, explain)
    return tracer, sign, tc0
