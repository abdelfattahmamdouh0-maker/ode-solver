import csv, io, math
import flet as ft
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import core as c

SOLVERS = {"Euler's Method": c.solve_euler, "Modified Euler (Heun's)": c.solve_modified_euler,
           "Runge-Kutta (RK4)": c.solve_rk4, "Milne's P-C": c.solve_milne,
           "Adams-Bashforth": c.solve_adams, "Taylor's Method": None, "Picard's Iteration": None}
CATALOGS = {c.MODE_FIRST: c.EXAMPLES_FIRST, c.MODE_HIGHER: c.EXAMPLES_HIGHER, c.MODE_SYSTEM: c.EXAMPLES_SYSTEM}


def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{v:.7g}"
    if isinstance(v, c.sp.Basic):
        return c.sympy_to_unicode(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        return ", ".join(fmt(a) for a in v)
    return str(v)


def table(head, rows, size=50):
    grid = ft.DataTable(column_spacing=18, columns=[ft.DataColumn(label=ft.Text(h)) for h in head], rows=[])
    info = ft.Text()
    pos = [0]

    def fill():
        grid.rows = [ft.DataRow(cells=[ft.DataCell(ft.Text(fmt(v), selectable=True)) for v in r])
                     for r in rows[pos[0]:pos[0] + size]]
        info.value = f"{pos[0] + 1}-{min(pos[0] + size, len(rows))} / {len(rows)}"

    def move(step):
        def handler(e):
            if 0 <= pos[0] + step < len(rows):
                pos[0] += step
                fill()
                e.page.update()
        return handler

    fill()
    nav = ft.Row([ft.Button("Previous", on_click=move(-size)), info, ft.Button("Next", on_click=move(size))],
                 visible=len(rows) > size)
    return ft.Column([ft.Row([grid], scroll=ft.ScrollMode.AUTO), nav])


def png(fig):
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=160)
    return b.getvalue()


def plots(curves, names, ref=None, field=None):
    """curves: {label: (xs, Ys)}. Returns a list of PNG images."""
    m = len(names)
    fig = Figure(figsize=(6, 3.4 * m))
    for j, name in enumerate(names):
        ax = fig.add_subplot(m, 1, j + 1)
        for label, (xs, Ys) in curves.items():
            st = c.COMPARISON_STYLES.get(label, {"color": "black", "linestyle": "-"})
            ax.plot(xs, Ys[:, j], color=st["color"], linestyle=st["linestyle"], label=label)
        ax.set_title(f"{name}(x)")
        ax.grid(alpha=0.4)
        ax.legend(fontsize=8)
    out = [png(fig)]
    if m > 1:
        fig = Figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d" if m == 3 else None)
        if field and m == 2 and all(c.x_sym not in e.free_symbols for e in field):
            F = c.build_system_func(field, c.dep_vars_for_dim(2))
            Ys = next(iter(curves.values()))[1]
            Ys = Ys[np.all(np.isfinite(Ys), axis=1)]
            G = np.meshgrid(*[np.linspace(Ys[:, j].min() - 0.5, Ys[:, j].max() + 0.5, 16) for j in (0, 1)])
            V = np.array([F(0, p) for p in zip(G[0].ravel(), G[1].ravel())])
            V /= np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-12)[:, None]
            ax.quiver(G[0].ravel(), G[1].ravel(), V[:, 0], V[:, 1], color="gray", alpha=0.5)
        for label, (xs, Ys) in curves.items():
            ax.plot(*[Ys[:, j] for j in range(3 if m == 3 else 2)], label=label)
        ax.set_title("Phase trajectory" + (" (projection)" if m == 4 else ""))
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.legend(fontsize=8)
        out.append(png(fig))
    if ref is not None:
        fig = Figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        for label, (xs, Ys) in curves.items():
            if label == "Reference":
                continue
            err = np.max(np.abs(Ys - ref), axis=1)
            st = c.COMPARISON_STYLES[label]
            ax.semilogy(xs, np.where(err > 0, err, np.nan), color=st["color"], label=label)
        ax.set_title("Absolute error vs reference")
        ax.grid(alpha=0.4)
        if ax.lines:
            ax.legend(fontsize=8)
        out.append(png(fig))
    return out


def main(page: ft.Page):
    page.title = "ODE Solver — Abdelfattah"
    page.theme_mode = ft.ThemeMode.DARK
    page.scroll = ft.ScrollMode.AUTO

    def dropdown(label, values, value, on_select=None):
        return ft.Dropdown(label=label, value=value, expand=True, on_select=on_select,
                           options=[ft.DropdownOption(key=v) for v in values])

    mode = dropdown("Mode", list(CATALOGS), c.MODE_FIRST, lambda e: rebuild())
    size = dropdown("Order / number of equations", ["2", "3", "4"], "2", lambda e: rebuild())
    example = dropdown("Examples", [], None, lambda e: load())
    method = dropdown("Method", list(SOLVERS), "Runge-Kutta (RK4)")
    x0 = ft.TextField(label="x0", value="0", expand=True)
    xend = ft.TextField(label="x_end", value="2", expand=True)
    n = ft.TextField(label="Steps n", value="40", expand=True)
    k = ft.TextField(label="Taylor order (k)", value="4")
    pk = ft.TextField(label="Picard iterations (k)", value="3")
    eqs, ics = ft.Column(), ft.Column()
    checks = [ft.Checkbox(label=m, value=i < 3) for i, m in enumerate(SOLVERS)]
    out = ft.Column()

    def set_all(value):
        def handler(e):
            for box in checks:
                box.value = value
            page.update()
        return handler

    def dim():
        return 1 if mode.value == c.MODE_FIRST else int(size.value)

    def rebuild():
        d = dim()
        names = c.dep_vars_for_dim(d)
        size.visible = d > 1
        if mode.value == c.MODE_HIGHER:
            labels = [f"y^({d}) =  (use y, y', y'')"]
            inits = [c.deriv_display_name(j) for j in range(d)]
        else:
            labels = [f"{v}' =" for v in names]
            inits = names
        eqs.controls = [ft.TextField(label=t, autocorrect=False) for t in labels]
        ics.controls = [ft.TextField(label=f"{v}(x0)", value="1" if i == 0 else "0") for i, v in enumerate(inits)]
        example.options = [ft.DropdownOption(key=key) for key in CATALOGS[mode.value]]
        example.value = None
        page.update()

    def load():
        key = example.value
        ex = CATALOGS[mode.value][key]
        if mode.value != c.MODE_FIRST:
            size.value = str(ex.get("order", ex.get("dim")))
        rebuild()
        example.value = key
        texts = ex.get("eqs") or [ex.get("f", ex.get("rhs"))]
        y0 = ex["y0"] if isinstance(ex["y0"], list) else [ex["y0"]]
        for field, t in zip(eqs.controls, texts):
            field.value = t
        for field, v in zip(ics.controls, y0):
            field.value = str(v)
        x0.value, xend.value, n.value = str(ex["x0"]), str(ex["x_end"]), str(ex["n"])
        page.update()

    def read():
        d = dim()
        names = c.dep_vars_for_dim(d)
        texts = [(f.value or "").strip() for f in eqs.controls]
        if mode.value == c.MODE_HIGHER:
            rhs = c.safe_sympify_system(c.normalize_higher_order_expr(texts[0], d), names)
            f = [c.DEP_SYMS[v] for v in names[1:]] + [rhs]
            shown = [c.deriv_display_name(j) for j in range(d)]
        else:
            f = [c.safe_sympify_system(t, names) for t in texts]
            shown = names
        y0 = [float(t.value) for t in ics.controls]
        a, b, steps, order = float(x0.value), float(xend.value), int(n.value), int(k.value)
        F = c.build_system_func(f, names)
        if not np.all(np.isfinite(F(a, y0))):
            raise ValueError("Equation is undefined at x0.")
        return names, shown, f, F, a, y0, b, steps, order

    def solve(m, names, shown, f, F, a, y0, b, steps, order):
        if m == "Taylor's Method":
            return c.solve_taylor(f, names, a, y0, b, steps, order)
        if m == "Picard's Iteration":
            return c.solve_picard(f, names, a, y0, int(pk.value), np.linspace(a, b, steps + 1))
        return SOLVERS[m](F, a, y0, b, steps)

    def export(filename, data):
        async def save(e):
            await ft.FilePicker().save_file(file_name=filename, src_bytes=data)
        return ft.Button(f"Save {filename}", on_click=save)

    def results(head, rows, images, extra):
        text = io.StringIO()
        csv.writer(text).writerows([head] + [[fmt(v) for v in r] for r in rows])
        out.controls = extra + [table(head, rows), export("table.csv", text.getvalue().encode("utf-8-sig"))]
        for i, img in enumerate(images):
            out.controls += [ft.Image(src=img), export(f"plot{i + 1}.png", img)]

    def compute():
        args = read()
        names, shown = args[0], args[1]
        m = method.value
        xs, Ys, det = solve(m, *args)
        extra = []
        if mode.value == c.MODE_HIGHER:
            chain = ",  ".join(f"{v}' = {c.sympy_to_unicode(e)}" for v, e in zip(names, args[2]))
            extra.append(ft.Text(f"Auto-reduction:  {chain}"))
        extra += [ft.Text(f"{a}: {b}", selectable=True) for a, b in c.METHOD_FORMULAS[m]]
        if isinstance(det, dict):
            for j, v in enumerate(shown):
                expr = det["symbolic_exprs" if m == "Taylor's Method" else "final_exprs"][j]
                extra.append(ft.Text(f"{v}(x) = {expr}", selectable=True, weight=ft.FontWeight.BOLD))
            if m == "Taylor's Method":
                rows = [[v, d["i"], d["deriv_expr"], d["at_x0y0"]] for v, g in zip(shown, det["deriv_details"]) for d in g]
                extra.append(table(["var", "order", "derivative", "value"], rows))
            else:
                rows = [[h["i"]] + h["exprs"] for h in det["details"]]
                extra.append(table(["iter"] + shown, rows))
                if det.get("stopped_at_integral"):
                    extra.append(ft.Text("Stopped: the next integral has no closed form."))
        else:
            steps = []
            for d in det:
                base = {key: v for key, v in d.items() if key != "correction_steps"}
                steps.append(base)
            keys = list(dict.fromkeys(key for d in steps for key in d))
            extra += [ft.Text("Step details"), table(keys, [[d.get(key, "") for key in keys] for d in steps])]
            if m == "Modified Euler (Heun's)":
                rows = [[d["i"], s["k"], s["slope_corr"], s["mean_slope"], s["Y_corr"]] for d in det for s in d["correction_steps"]]
                extra += [ft.Text("Corrector iterations"), table(["step", "k", "slope", "mean", "Y"], rows)]
        rows = [[i, x] + list(Ys[i]) for i, x in enumerate(xs)]
        results(["i", "x"] + shown, rows, plots({m: (xs, Ys)}, shown, field=args[2]), extra)

    def compare():
        args = read()
        names, shown, f, F, a, y0, b, steps, order = args
        chosen = [box.label for box in checks if box.value]
        if not chosen:
            raise ValueError("Select at least one method.")
        sols = {m: solve(m, *args)[:2] for m in chosen}
        xs = np.linspace(a, b, steps + 1)
        ref, note, Yr, exact = c.build_reference_solution(f, F, names, shown, a, y0, b, xs)
        stats = []
        for m, (_, Y) in sols.items():
            for j, v in enumerate(shown):
                e = np.abs(Y[:, j] - Yr[:, j])
                e = e[np.isfinite(e)]
                if e.size:
                    stats.append([m, v, f"{np.sqrt(np.mean(e**2)):.4e}", f"{e.mean():.4e}", f"{e.max():.4e}", f"{e.size}/{len(xs)}"])
                else:
                    stats.append([m, v, "NaN", "NaN", "NaN", f"0/{len(xs)}"])
        head = ["Method", "Var", "RMSE", "MAE", "MaxAbs", "Valid"]

        async def copy(e):
            await ft.Clipboard().set("\n".join(" | ".join(r) for r in [head] + stats))

        extra = [ft.Text(f"{ref}\n{note}\n" + "\n".join(exact or []), selectable=True),
                 table(head, stats), ft.Button("Copy statistics", on_click=copy)]
        cols = ["i", "x"] + [f"{m} ({v})" for m in [*sols, "Ref"] for v in shown]
        rows = [[i, x] + [val for _, Y in sols.values() for val in Y[i]] + list(Yr[i]) for i, x in enumerate(xs)]
        curves = {"Reference": (xs, Yr), **sols}
        results(cols, rows, plots(curves, shown, Yr, f), extra)

    def run(job):
        def work():
            out.controls = [ft.ProgressRing()]
            page.update()
            try:
                job()
            except Exception as ex:
                out.controls = [ft.Text(f"Error: {ex}", color=ft.Colors.RED)]
            page.update()
        return lambda e: page.run_thread(work)

    main_view = ft.SafeArea(visible=False, content=ft.Column([
        ft.Text("ODE Solver Suite", size=28, weight=ft.FontWeight.BOLD, color="#32DAF8"),
        ft.Text("Abdelfattah"),
        ft.Row([mode]), ft.Row([size]), ft.Row([example]), eqs, ics,
        ft.Text("Supports + - * / ^, sin, cos, exp, log, ln, sqrt, abs, pi, e"),
        ft.Row([x0, xend, n]), k, pk, ft.Row([method]),
        ft.Button("Compute", on_click=run(compute)),
        ft.ExpansionTile(title=ft.Text("Methods to compare"), controls=checks + [ft.Row([ft.Button("Select all", on_click=set_all(True)), ft.Button("Clear all", on_click=set_all(False))])]),
        ft.Button("Compare", on_click=run(compare)),
        out]))

    def show(started):
        def handler(e):
            main_view.visible, welcome.visible = started, not started
            page.update()
        return handler

    welcome = ft.SafeArea(content=ft.Column(horizontal_alignment=ft.CrossAxisAlignment.CENTER, controls=[
        ft.Image(src="icon.png", width=160, height=160),
        ft.Text("ODE Solver Suite", size=34, weight=ft.FontWeight.BOLD, color="#32DAF8"),
        ft.Text("First-Order  •  Higher-Order  •  Systems of ODEs"),
        ft.Button("Start", on_click=show(True)),
        ft.Text("Abdelfattah", size=20)]))
    main_view.content.controls.append(ft.Button("Back", on_click=show(False)))
    page.horizontal_alignment = ft.CrossAxisAlignment.STRETCH
    page.add(welcome, main_view)
    rebuild()


ft.run(main)
