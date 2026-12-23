import ast
import csv
import math
import re
from fractions import Fraction

import numpy as np
import sympy as sp

# =============================================================================
# Theme & Typography
# =============================================================================
TITLE_CYAN = "#32DAF8"
LABEL_GRAY = "#BDBDBD"
TEXT_WHITE = "#FFFFFF"
BUTTON_CYAN = "#03E0FD"
BUTTON_HOVER = "#05C8E3"
BUTTON_TEXT_DARK = "#101010"
BUTTON_GRAY = "#48BEF4"
BUTTON_GRAY_HOVER = "#386075"
APP_BG = "#0F1724"
CARD_BG = "#1E293B"
INPUT_BG = "#18303A"
ERROR_RED = "#FF5252"
SUCCESS_GREEN = "#2FFC39"
SAVE_BUTTON_COLOR = "#1BF1DB"
SAVE_BUTTON_HOVER = "#14C5B3"

font_button_bold = ("Segoe UI", 17, "bold")
font_welcome_big = ("Segoe UI", 48, "bold")
font_welcome_sub = ("Segoe UI", 22)
font_section = ("Segoe UI", 22, "bold")
font_label = ("Segoe UI", 15, "bold")
font_hint = ("Segoe UI", 12)
font_entry = ("Consolas", 19)
font_mono = ("Consolas", 13)
font_table_header = ("Calibri", 14, "bold")
font_table_row = ("Consolas", 13)

COMPONENT_COLORS = ["#1E88E5", "#E53935", "#43A047", "#FB8C00"]

MODE_FIRST = "1st-Order ODE"
MODE_HIGHER = "Higher-Order ODE"
MODE_SYSTEM = "System of ODEs"

# Independent variable is 'x'. Dependent variables for dim = 1..4.
ALL_DEP_NAMES = ("y", "z", "w", "u")
x_sym, t_sym = sp.symbols("x t")
DEP_SYMS = {name: sp.Symbol(name) for name in ALL_DEP_NAMES}

# =============================================================================
# Symbolic Math Configuration & Helpers
# =============================================================================
ALLOWED_CONSTANTS = {
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
}

ALLOWED_FUNCS = {
    "Abs": sp.Abs, "abs": sp.Abs, "sign": sp.sign,
    "sqrt": sp.sqrt, "cbrt": sp.cbrt, "exp": sp.exp,
    "log": sp.log, "ln": sp.log,
    "log10": lambda x: sp.log(x, 10),
    "log2": lambda x: sp.log(x, 2),
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "acot": sp.acot, "asec": sp.asec, "acsc": sp.acsc,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "coth": sp.coth, "sech": sp.sech, "csch": sp.csch,
    "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh,
    "floor": sp.floor, "ceiling": sp.ceiling, "ceil": sp.ceiling,
    "factorial": sp.factorial, "gamma": sp.gamma,
}

ALLOWED_SYMPY_LOCALS = {**ALLOWED_CONSTANTS, **ALLOWED_FUNCS}

_ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Constant, ast.Name,
    ast.Load, ast.Call,
)

SUPERSCRIPTS = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "+": "⁺", "-": "⁻", "(": "⁽", ")": "⁾",
    "n": "ⁿ", "i": "ⁱ", "k": "ᵏ", "x": "ˣ", "y": "ʸ",
}


def dep_vars_for_dim(dim):
    return list(ALL_DEP_NAMES[:dim])


def deriv_display_name(j):
    """Display label for the j-th state variable of a higher-order ODE."""
    return ("y", "y′", "y″", "y‴")[j]


def to_exact_sym(val):
    if isinstance(val, sp.Expr):
        return val
    if isinstance(val, (int, np.integer)):
        return sp.Integer(int(val))
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value encountered: {val}")
    try:
        frac = Fraction(str(fval))
        return sp.Rational(frac.numerator, frac.denominator)
    except (ValueError, OverflowError):
        return sp.Float(fval)


def format_sympy_expression(expr):
    try:
        s = sp.sstr(expr, full_prec=False, order="lex")
    except Exception:
        s = str(expr)
    s = s.replace("\n", " ").replace("\r", " ").replace("**", "^")
    return re.sub(r"\s+", " ", s).strip()


def sympy_to_unicode(expr):
    s = format_sympy_expression(expr)

    def repl(match):
        base = match.group(1)
        power = match.group(2)
        if all(ch in SUPERSCRIPTS for ch in power):
            return base + "".join(SUPERSCRIPTS[ch] for ch in power)
        return match.group(0)

    s = re.sub(r"([a-zA-Z0-9\)])\^(\([^)]*\)|[a-zA-Z0-9\+\-]+)", repl, s)
    s = s.replace("*", "·")
    s = re.sub(r"(?<![eE\^\(])-(?=\s*[\w\(])", " − ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^−\s+", "−", s)
    s = re.sub(r"\(\s+−\s+", "(−", s)
    return s


def _coeff_to_term(coeff, x_part):
    coeff_s = sp.simplify(coeff)
    is_neg = False
    if coeff_s.is_number and coeff_s.is_real:
        try:
            if coeff_s < 0:
                is_neg = True
                coeff_s = -coeff_s
        except TypeError:
            pass
    elif isinstance(coeff_s, sp.Mul):
        args = coeff_s.args
        if args and args[0].is_number and args[0].is_real and args[0] < 0:
            is_neg = True
            coeff_s = -coeff_s

    mag_str = sympy_to_unicode(coeff_s)
    if x_part is None:
        return ("-" if is_neg else "+", mag_str)
    if coeff_s == 1:
        term = x_part
    elif isinstance(coeff_s, sp.Add):
        term = f"({mag_str})·{x_part}"
    else:
        term = f"{mag_str}·{x_part}"
    return ("-" if is_neg else "+", term)


def build_taylor_series(y0, derivs, x0):
    y0_sym = to_exact_sym(y0)
    x0_sym = to_exact_sym(x0)

    signed_terms = []
    if y0_sym != 0:
        signed_terms.append(_coeff_to_term(y0_sym, None))

    for d in derivs:
        order = d["i"]
        coeff = sp.simplify(d["at_x0y0"] / sp.factorial(order))
        if coeff == 0:
            continue
        if x0_sym == 0:
            base = "x"
        elif x0_sym.is_real and x0_sym < 0:
            base = f"(x + {sympy_to_unicode(-x0_sym)})"
        else:
            base = f"(x − {sympy_to_unicode(x0_sym)})"
        if order == 1:
            x_part = base
        else:
            sup = "".join(SUPERSCRIPTS.get(c, c) for c in str(order))
            x_part = f"{base}{sup}"
        signed_terms.append(_coeff_to_term(coeff, x_part))

    if not signed_terms:
        return "0"

    first_sign, first_term = signed_terms[0]
    parts = [f"−{first_term}" if first_sign == "-" else first_term]
    for sign, term in signed_terms[1:]:
        parts.append(f" − {term}" if sign == "-" else f" + {term}")
    return "".join(parts)


def normalize_higher_order_expr(raw_s, order):
    """
    Convert a higher-order ODE RHS written with y', y'', y''' (or y1/y2/y3, yp/ypp/yppp)
    into the last equation of the equivalent first-order system in variables (y, z, w, u).
    """
    if not raw_s or not raw_s.strip():
        raise ValueError("Empty expression.")
    s = raw_s.strip()
    # Normalize Unicode primes and minus / power symbols
    s = s.replace("‴", "'''").replace("″", "''").replace("′", "'")
    s = s.replace("−", "-").replace("^", "**")

    # Reject derivatives of order >= ODE order
    for m in re.finditer(r"\by('+)", s):
        k = len(m.group(1))
        if k >= order:
            raise ValueError(
                f"RHS cannot contain derivative order {k} (y{m.group(1)}) for an ODE of order {order}."
            )
    for k in range(order, 5):
        if re.search(rf"\b(y{k}|y{'p' * k})\b", s):
            raise ValueError(
                f"RHS cannot contain derivative order {k} for an ODE of order {order}."
            )

    # Replace primes highest-to-lowest (3 -> u, 2 -> w, 1 -> z)
    if order >= 4:
        s = re.sub(r"\by'''", "u", s)
        s = re.sub(r"\b(?:y3|yppp)\b", "u", s)
    if order >= 3:
        s = re.sub(r"\by''", "w", s)
        s = re.sub(r"\b(?:y2|ypp)\b", "w", s)
    if order >= 2:
        s = re.sub(r"\by'", "z", s)
        s = re.sub(r"\b(?:y1|yp)\b", "z", s)

    if "'" in s:
        raise ValueError("Unsupported prime notation found. Use y', y'', y''' (or y1, y2, y3).")
    return s


def _validate_ast(tree, allowed_vars):
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed syntax element: {type(node).__name__}")
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool) or not isinstance(node.value, (int, float))
        ):
            raise ValueError("Only numeric constants are allowed.")
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError("Invalid identifier starting with '_'.")
            if node.id not in allowed_vars and node.id not in ALLOWED_SYMPY_LOCALS:
                allowed_list = ", ".join(sorted(allowed_vars))
                raise ValueError(
                    f"Unknown symbol '{node.id}'. Allowed variables: {allowed_list}."
                )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                func_name = getattr(node.func, "id", type(node.func).__name__)
                raise ValueError(f"Function '{func_name}' is not allowed.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in expressions.")
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise ValueError("Starred arguments are not supported.")


def safe_sympify_system(s, var_names):
    if not s or not s.strip():
        raise ValueError("Empty expression.")
    cleaned = s.strip().replace("^", "**").replace("−", "-")
    if "__" in cleaned:
        raise ValueError("Invalid substring '__' not allowed.")
    allowed_vars = {"x"} | set(var_names)
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid syntax: {e.msg}")
    _validate_ast(tree, allowed_vars)
    local_map = {**ALLOWED_SYMPY_LOCALS, **{name: DEP_SYMS[name] for name in var_names}, "x": x_sym}
    try:
        expr = sp.sympify(cleaned, locals=local_map)
    except Exception as e:
        raise ValueError(f"Could not parse expression: {e}")
    bad = [str(sym) for sym in expr.free_symbols if str(sym) not in allowed_vars]
    if bad:
        raise ValueError(f"Disallowed variables found: {', '.join(sorted(bad))}")
    return expr


def build_system_func(f_exprs, var_names):
    dep_syms = [DEP_SYMS[name] for name in var_names]
    arg_syms = (x_sym, *dep_syms)
    compiled = [sp.lambdify(arg_syms, expr, modules=["numpy", "math"]) for expr in f_exprs]

    def F_vec(x_val, Y_vec):
        out = np.empty(len(compiled), dtype=float)
        args = [float(x_val)] + [float(v) for v in Y_vec]
        if any(not math.isfinite(a) for a in args):
            out[:] = np.nan
            return out
        with np.errstate(all="ignore"):
            for j, fn in enumerate(compiled):
                try:
                    val = fn(*args)
                    if isinstance(val, (complex, np.complexfloating)):
                        if abs(val.imag) > 1e-9:
                            out[j] = np.nan
                            continue
                        val = val.real
                    fval = float(val)
                    out[j] = fval if math.isfinite(fval) else np.nan
                except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                    out[j] = np.nan
        return out

    return F_vec


def eval_expr_on_grid(expr, var_sym, xs):
    xs = np.asarray(xs, dtype=float)
    func = sp.lambdify(var_sym, expr, modules=["numpy", "math"])
    out = np.empty_like(xs, dtype=float)
    with np.errstate(all="ignore"):
        for i, xi in enumerate(xs):
            try:
                val = func(float(xi))
                if isinstance(val, (complex, np.complexfloating)):
                    if abs(val.imag) > 1e-9:
                        out[i] = np.nan
                        continue
                    val = val.real
                fval = float(val)
                out[i] = fval if math.isfinite(fval) else np.nan
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                out[i] = np.nan
    return out


def _validate_system_inputs(x0, y0_vec, x_end, n, min_n=1, method_name="Method"):
    if not math.isfinite(x0) or not math.isfinite(x_end):
        raise ValueError("x₀ and x_end must be finite real numbers.")
    if any(not math.isfinite(float(v)) for v in y0_vec):
        raise ValueError("All initial values must be finite real numbers.")
    if x_end <= x0:
        raise ValueError("x_end must be greater than x₀.")
    if not isinstance(n, (int, np.integer)) or n < min_n:
        raise ValueError(f"{method_name} requires n >= {min_n}.")


def _fmt_scalar_or_vec(vec, prec=6):
    arr = np.asarray(vec, dtype=float)
    if arr.size == 1:
        fv = float(arr.item())
        return f"{fv:.{prec}f}" if math.isfinite(fv) else "NaN"
    parts = [f"{float(v):.{prec}f}" if math.isfinite(float(v)) else "NaN" for v in arr]
    return "(" + ", ".join(parts) + ")"


# =============================================================================
# Unified Vector Numerical & Semi-Analytical Solvers (dim = 1..4)
# Y has shape (n + 1, m)
# =============================================================================
def rk4_step_vec(F, x, Y, h):
    k1 = h * F(x, Y)
    k2 = h * F(x + 0.5 * h, Y + 0.5 * k1)
    k3 = h * F(x + 0.5 * h, Y + 0.5 * k2)
    k4 = h * F(x + h, Y + k3)
    return Y + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def solve_euler(F, x0, y0_vec, x_end, n):
    y0_arr = np.asarray(y0_vec, dtype=float)
    _validate_system_inputs(x0, y0_arr, x_end, n, min_n=1, method_name="Euler's Method")
    m = len(y0_arr)
    xs = np.linspace(x0, x_end, n + 1)
    Ys = np.full((n + 1, m), np.nan, dtype=float)
    Ys[0] = y0_arr
    h = (x_end - x0) / n
    details = []
    for i in range(n):
        xi = float(xs[i])
        yi = Ys[i].copy()
        slopes = F(xi, yi)
        y_next = yi + h * slopes if (np.all(np.isfinite(yi)) and np.all(np.isfinite(slopes))) else np.full(m, np.nan)
        Ys[i + 1] = y_next
        details.append({"i": i, "x": xi, "Y": yi, "slopes": slopes, "Y_next": y_next})
    return xs, Ys, details


def solve_modified_euler(F, x0, y0_vec, x_end, n, max_iter=20, tol=1e-6):
    y0_arr = np.asarray(y0_vec, dtype=float)
    _validate_system_inputs(x0, y0_arr, x_end, n, min_n=1, method_name="Modified Euler (Heun's)")
    m = len(y0_arr)
    xs = np.linspace(x0, x_end, n + 1)
    Ys = np.full((n + 1, m), np.nan, dtype=float)
    Ys[0] = y0_arr
    h = (x_end - x0) / n
    details = []
    for i in range(n):
        x_i = float(xs[i])
        x_next = float(xs[i + 1])
        y_i = Ys[i].copy()
        slope_i = F(x_i, y_i)
        y_pred = y_i + h * slope_i if (np.all(np.isfinite(y_i)) and np.all(np.isfinite(slope_i))) else np.full(m, np.nan)
        y_corr = y_pred.copy()
        corr_steps = []
        if np.all(np.isfinite(y_pred)):
            for k in range(max_iter):
                y_prev = y_corr.copy()
                slope_corr = F(x_next, y_prev)
                if not np.all(np.isfinite(slope_corr)):
                    y_corr = np.full(m, np.nan)
                    corr_steps.append({
                        "k": k + 1, "x_next": x_next,
                        "slope_corr": slope_corr, "mean_slope": np.full(m, np.nan),
                        "Y_corr": y_corr.copy(),
                    })
                    break
                mean_slope = 0.5 * (slope_i + slope_corr)
                y_corr = y_i + h * mean_slope
                corr_steps.append({
                    "k": k + 1, "x_next": x_next,
                    "slope_corr": slope_corr, "mean_slope": mean_slope,
                    "Y_corr": y_corr.copy(),
                })
                if not np.all(np.isfinite(y_corr)) or float(np.max(np.abs(y_corr - y_prev))) < tol:
                    break
        Ys[i + 1] = y_corr
        details.append({
            "i": i + 1, "x": x_i, "x_next": x_next,
            "Y_start": y_i, "slope_start": slope_i,
            "Y_pred": y_pred, "correction_steps": corr_steps,
            "Y_final": y_corr.copy(),
        })
    return xs, Ys, details


def solve_rk4(F, x0, y0_vec, x_end, n):
    y0_arr = np.asarray(y0_vec, dtype=float)
    _validate_system_inputs(x0, y0_arr, x_end, n, min_n=1, method_name="Runge-Kutta (RK4)")
    m = len(y0_arr)
    xs = np.linspace(x0, x_end, n + 1)
    Ys = np.full((n + 1, m), np.nan, dtype=float)
    Ys[0] = y0_arr
    h = (x_end - x0) / n
    details = []
    for i in range(n):
        x = float(xs[i])
        y = Ys[i].copy()
        if not np.all(np.isfinite(y)):
            nan_v = np.full(m, np.nan)
            details.append({
                "i": i + 1, "x": x, "Y": y,
                "k1": nan_v, "k2": nan_v, "k3": nan_v, "k4": nan_v, "inc": nan_v,
            })
            continue
        k1 = h * F(x, y)
        k2 = h * F(x + 0.5 * h, y + 0.5 * k1)
        k3 = h * F(x + 0.5 * h, y + 0.5 * k2)
        k4 = h * F(x + h, y + k3)
        inc = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        Ys[i + 1] = y + inc
        details.append({
            "i": i + 1, "x": x, "Y": y,
            "k1": k1, "k2": k2, "k3": k3, "k4": k4, "inc": inc,
        })
    return xs, Ys, details


def solve_milne(F, x0, y0_vec, x_end, n):
    y0_arr = np.asarray(y0_vec, dtype=float)
    _validate_system_inputs(x0, y0_arr, x_end, n, min_n=4, method_name="Milne's P-C")
    m = len(y0_arr)
    xs = np.linspace(x0, x_end, n + 1)
    Ys = np.full((n + 1, m), np.nan, dtype=float)
    Ys[0] = y0_arr
    h = (x_end - x0) / n
    details = []
    for i in range(3):
        Ys[i + 1] = rk4_step_vec(F, float(xs[i]), Ys[i], h)
        details.append({
            "i": i + 1, "x": float(xs[i + 1]),
            "Y_pred": Ys[i + 1].copy(), "Y_corr": Ys[i + 1].copy(),
            "Type": "Start (RK4)",
        })
    for i in range(3, n):
        f_n2 = F(xs[i - 2], Ys[i - 2])
        f_n1 = F(xs[i - 1], Ys[i - 1])
        f_n = F(xs[i], Ys[i])
        y_pred = Ys[i - 3] + (4.0 * h / 3.0) * (2.0 * f_n - f_n1 + 2.0 * f_n2)
        f_pred = F(xs[i + 1], y_pred)
        y_corr = Ys[i - 1] + (h / 3.0) * (f_pred + 4.0 * f_n + f_n1)
        Ys[i + 1] = y_corr
        details.append({
            "i": i + 1, "x": float(xs[i + 1]),
            "Y_pred": y_pred.copy(), "Y_corr": y_corr.copy(),
            "Type": "P-C",
        })
    return xs, Ys, details


def solve_adams(F, x0, y0_vec, x_end, n):
    y0_arr = np.asarray(y0_vec, dtype=float)
    _validate_system_inputs(x0, y0_arr, x_end, n, min_n=4, method_name="Adams-Bashforth")
    m = len(y0_arr)
    xs = np.linspace(x0, x_end, n + 1)
    Ys = np.full((n + 1, m), np.nan, dtype=float)
    Ys[0] = y0_arr
    h = (x_end - x0) / n
    details = []
    for i in range(3):
        Ys[i + 1] = rk4_step_vec(F, float(xs[i]), Ys[i], h)
        details.append({
            "i": i + 1, "x": float(xs[i + 1]),
            "Y_pred": Ys[i + 1].copy(), "Y_corr": Ys[i + 1].copy(),
            "Type": "Start (RK4)",
        })
    for i in range(3, n):
        f_n3 = F(xs[i - 3], Ys[i - 3])
        f_n2 = F(xs[i - 2], Ys[i - 2])
        f_n1 = F(xs[i - 1], Ys[i - 1])
        f_n = F(xs[i], Ys[i])
        y_pred = Ys[i] + (h / 24.0) * (55.0 * f_n - 59.0 * f_n1 + 37.0 * f_n2 - 9.0 * f_n3)
        f_pred = F(xs[i + 1], y_pred)
        y_corr = Ys[i] + (h / 24.0) * (9.0 * f_pred + 19.0 * f_n - 5.0 * f_n1 + f_n2)
        Ys[i + 1] = y_corr
        details.append({
            "i": i + 1, "x": float(xs[i + 1]),
            "Y_pred": y_pred.copy(), "Y_corr": y_corr.copy(),
            "Type": "P-C",
        })
    return xs, Ys, details


def solve_taylor(f_exprs, var_names, x0, y0_vec, x_end, n, order):
    y0_arr = np.asarray(y0_vec, dtype=float)
    _validate_system_inputs(x0, y0_arr, x_end, n, min_n=1, method_name="Taylor's Method")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Taylor order (k) must be >= 1.")

    m = len(var_names)
    dep_syms = [DEP_SYMS[name] for name in var_names]
    xs = np.linspace(x0, x_end, n + 1)
    x0_sym = to_exact_sym(x0)
    y0_syms = [to_exact_sym(v) for v in y0_arr]
    subs_ic = {x_sym: x0_sym, **{dep_syms[j]: y0_syms[j] for j in range(m)}}

    def total_deriv(g):
        res = sp.diff(g, x_sym)
        for r in range(m):
            res += sp.diff(g, dep_syms[r]) * f_exprs[r]
        return sp.simplify(res)

    all_derivs = []
    series_exprs = []
    Ys = np.empty((n + 1, m), dtype=float)

    for j in range(m):
        current = f_exprs[j]
        comp_derivs = [current]
        for _ in range(1, order):
            current = total_deriv(current)
            comp_derivs.append(current)

        comp_details = []
        poly = y0_syms[j]
        for idx, d_expr in enumerate(comp_derivs):
            ord_k = idx + 1
            val = sp.simplify(d_expr.subs(subs_ic))
            if val.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                raise ValueError(
                    f"Derivative {var_names[j]}^({ord_k}) is undefined at the initial condition."
                )
            comp_details.append({"i": ord_k, "deriv_expr": d_expr, "at_x0y0": val})
            coeff = sp.simplify(val / sp.factorial(ord_k))
            poly += coeff * (x_sym - x0_sym) ** ord_k

        if x0_sym == 0:
            poly = sp.expand(poly)
        all_derivs.append(comp_details)
        series_exprs.append(poly)
        Ys[:, j] = eval_expr_on_grid(poly, x_sym, xs)

    return xs, Ys, {
        "var_names": list(var_names),
        "symbolic_exprs": [format_sympy_expression(e) for e in series_exprs],
        "deriv_details": all_derivs,
        "y0_syms": y0_syms,
        "x0_sym": x0_sym,
    }


def solve_picard(f_exprs, var_names, x0, y0_vec, iterations, x_points):
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError("Picard iterations (k) must be >= 1.")
    m = len(var_names)
    dep_syms = [DEP_SYMS[name] for name in var_names]
    x0_sym = to_exact_sym(x0)
    y0_syms = [to_exact_sym(v) for v in y0_vec]

    curr_exprs = list(y0_syms)
    history = [{"i": 0, "exprs": [format_sympy_expression(e) for e in curr_exprs]}]
    stopped = False

    for k in range(1, iterations + 1):
        subs_map = {x_sym: t_sym}
        for r in range(m):
            subs_map[dep_syms[r]] = curr_exprs[r].subs(x_sym, t_sym)

        next_exprs = []
        failed = False
        for j in range(m):
            integrand = f_exprs[j].subs(subs_map)
            integral_res = sp.integrate(integrand, (t_sym,))
            if integral_res.has(sp.Integral, sp.nan, sp.zoo, sp.oo, -sp.oo):
                failed = True
                break
            F_x = integral_res.subs(t_sym, x_sym)
            F_x0 = integral_res.subs(t_sym, x0_sym)
            next_exprs.append(sp.simplify(y0_syms[j] + F_x - F_x0))

        if failed:
            stopped = True
            break

        curr_exprs = next_exprs
        history.append({"i": k, "exprs": [format_sympy_expression(e) for e in curr_exprs]})

    xs = np.asarray(x_points, dtype=float)
    Ys = np.empty((len(xs), m), dtype=float)
    for j in range(m):
        Ys[:, j] = eval_expr_on_grid(curr_exprs[j], x_sym, xs)

    result = {
        "var_names": list(var_names),
        "details": history,
        "final_exprs": [format_sympy_expression(e) for e in curr_exprs],
    }
    if stopped:
        result["stopped_at_integral"] = True
    return xs, Ys, result


def build_reference_solution(f_exprs, F_num, var_names, display_names, x0, y0_vec, x_end, xs_common):
    m = len(var_names)
    x = sp.symbols("x")
    y_funcs = [sp.Function(name)(x) for name in var_names]
    x0_sym = to_exact_sym(x0)
    y0_syms = [to_exact_sym(v) for v in y0_vec]

    try:
        subs_map = {x_sym: x, **{DEP_SYMS[var_names[j]]: y_funcs[j] for j in range(m)}}
        if m == 1:
            ode = sp.Eq(sp.Derivative(y_funcs[0], x), f_exprs[0].subs(subs_map))
            sols = sp.dsolve(ode, ics={y_funcs[0].subs(x, x0_sym): y0_syms[0]})
            if not isinstance(sols, list):
                sols = [sols]
            for sol in sols:
                if not hasattr(sol, "rhs"):
                    continue
                rhs = sol.rhs
                if rhs.has(y_funcs[0]) or rhs.has(sp.Integral):
                    continue
                if any(str(sym) != "x" for sym in rhs.free_symbols):
                    continue
                y_ref = eval_expr_on_grid(rhs, x, xs_common)
                if np.any(np.isfinite(y_ref)):
                    return (
                        "Reference (Analytical Solution)",
                        "Exact analytical solution obtained using SymPy dsolve.",
                        y_ref.reshape(-1, 1),
                        [f"{display_names[0]}(x) = {sympy_to_unicode(rhs)}"],
                    )
        else:
            odes = [sp.Eq(sp.Derivative(y_funcs[j], x), f_exprs[j].subs(subs_map)) for j in range(m)]
            ics = {y_funcs[j].subs(x, x0_sym): y0_syms[j] for j in range(m)}
            sol = sp.dsolve(odes, ics=ics)
            if isinstance(sol, list) and len(sol) == m:
                matched = {}
                for eq in sol:
                    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                        continue
                    for j, yf in enumerate(y_funcs):
                        if eq.lhs == yf:
                            matched[j] = eq.rhs
                            break
                if len(matched) == m:
                    rhs_list = [matched[j] for j in range(m)]
                    valid_explicit = True
                    for rhs in rhs_list:
                        if rhs.has(sp.Integral) or any(rhs.has(yf) for yf in y_funcs):
                            valid_explicit = False
                            break
                        if any(str(sym) != "x" for sym in rhs.free_symbols):
                            valid_explicit = False
                            break
                    if valid_explicit:
                        Ys_ref = np.empty((len(xs_common), m), dtype=float)
                        for j, rhs in enumerate(rhs_list):
                            Ys_ref[:, j] = eval_expr_on_grid(rhs, x, xs_common)
                        if np.any(np.isfinite(Ys_ref)):
                            sym_strs = [
                                f"{display_names[j]}(x) = {sympy_to_unicode(rhs_list[j])}"
                                for j in range(m)
                            ]
                            return (
                                "Reference (Analytical Solution)",
                                "Exact analytical solution obtained using SymPy dsolve.",
                                Ys_ref,
                                sym_strs,
                            )
    except Exception:
        pass

    n_ref = min(20000, max(5000, len(xs_common) * 10))
    xs_ref, Ys_ref_full, _ = solve_rk4(F_num, x0, y0_vec, x_end, n_ref)
    Ys_ref = np.full((len(xs_common), m), np.nan, dtype=float)
    for j in range(m):
        mask = np.isfinite(xs_ref) & np.isfinite(Ys_ref_full[:, j])
        if np.count_nonzero(mask) >= 2:
            Ys_ref[:, j] = np.interp(xs_common, xs_ref[mask], Ys_ref_full[mask, j], left=np.nan, right=np.nan)
    return (
        "Reference (RK4 – High Accuracy)",
        "Analytical solution unavailable. Reference computed using RK4 with very small step size.",
        Ys_ref,
        None,
    )


# =============================================================================
# Built-in Examples (All 3 Modes)
# =============================================================================
EXAMPLES_FIRST = {
    "1: y' = y,  y(0)=1": {"f": "y", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "2: y' = x + y,  y(0)=1": {"f": "x + y", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "3: y' = -2*x*y,  y(0)=1": {"f": "-2*x*y", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "4: y' = x,  y(0)=0": {"f": "x", "x0": 0.0, "y0": 0.0, "x_end": 2.0, "n": 15},
    "5: y' = cos(x),  y(0)=0": {"f": "cos(x)", "x0": 0.0, "y0": 0.0, "x_end": 2.0, "n": 15},
    "6: y' = -y + x,  y(0)=1": {"f": "-y + x", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "7: y' = x^2 + y,  y(0)=1": {"f": "x**2 + y", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "8: y' = 2*y,  y(0)=3": {"f": "2*y", "x0": 0.0, "y0": 3.0, "x_end": 2.0, "n": 15},
    "9: y' = -3*y + 6*x,  y(0)=2": {"f": "-3*y + 6*x", "x0": 0.0, "y0": 2.0, "x_end": 2.0, "n": 15},
    "10: y' = x*y,  y(0)=1": {"f": "x*y", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "11: y' = (1 - x)*y,  y(0)=1": {"f": "(1 - x)*y", "x0": 0.0, "y0": 1.0, "x_end": 2.0, "n": 15},
    "12: y' = sin(x) + y,  y(0)=0": {"f": "sin(x) + y", "x0": 0.0, "y0": 0.0, "x_end": 2.0, "n": 15},
    "13: y' = 2*x,  y(0)=5": {"f": "2*x", "x0": 0.0, "y0": 5.0, "x_end": 2.0, "n": 15},
    "14: y' = -y,  y(0)=4": {"f": "-y", "x0": 0.0, "y0": 4.0, "x_end": 2.0, "n": 15},
    "15: y' = x + 2,  y(0)=-1": {"f": "x + 2", "x0": 0.0, "y0": -1.0, "x_end": 2.0, "n": 15},
}

EXAMPLES_HIGHER = {
    "1 [2nd]: Harmonic Oscillator  y'' = -y": {
        "order": 2, "rhs": "-y", "x0": 0.0, "y0": [1.0, 0.0], "x_end": 6.2832, "n": 60,
    },
    "2 [2nd]: Damped Oscillator  y'' = -0.3*y' - y": {
        "order": 2, "rhs": "-0.3*y' - y", "x0": 0.0, "y0": [1.0, 0.0], "x_end": 12.0, "n": 120,
    },
    "3 [2nd]: Forced Oscillator  y'' = cos(x) - y": {
        "order": 2, "rhs": "cos(x) - y", "x0": 0.0, "y0": [0.0, 0.0], "x_end": 15.0, "n": 150,
    },
    "4 [2nd]: Linear Constant Coeff  y'' = 3*y' - 2*y": {
        "order": 2, "rhs": "3*y' - 2*y", "x0": 0.0, "y0": [1.0, 0.0], "x_end": 2.0, "n": 30,
    },
    "5 [2nd]: Van der Pol  y'' = (1 - y^2)*y' - y": {
        "order": 2, "rhs": "(1 - y^2)*y' - y", "x0": 0.0, "y0": [0.5, 0.0], "x_end": 15.0, "n": 300,
    },
    "6 [2nd]: Nonlinear Pendulum  y'' = -sin(y)": {
        "order": 2, "rhs": "-sin(y)", "x0": 0.0, "y0": [1.5, 0.0], "x_end": 12.0, "n": 150,
    },
    "7 [3rd]: Third-Order Linear  y''' = -y": {
        "order": 3, "rhs": "-y", "x0": 0.0, "y0": [1.0, 0.0, 0.0], "x_end": 4.0, "n": 80,
    },
    "8 [4th]: Fourth-Order Beam  y'''' = y": {
        "order": 4, "rhs": "y", "x0": 0.0, "y0": [1.0, 0.0, 0.0, 0.0], "x_end": 2.5, "n": 60,
    },
}

EXAMPLES_SYSTEM = {
    "1 [2D]: Harmonic System  (y'=z, z'=-y)": {
        "dim": 2, "eqs": ["z", "-y"], "x0": 0.0, "y0": [1.0, 0.0], "x_end": 6.2832, "n": 60,
    },
    "2 [2D]: Hyperbolic System  (y'=z, z'=y)": {
        "dim": 2, "eqs": ["z", "y"], "x0": 0.0, "y0": [1.0, 0.0], "x_end": 2.0, "n": 20,
    },
    "3 [2D]: Coupled Linear  (y'=y+z, z'=4y-2z)": {
        "dim": 2, "eqs": ["y + z", "4*y - 2*z"], "x0": 0.0, "y0": [1.0, 2.0], "x_end": 1.0, "n": 20,
    },
    "4 [2D]: Non-homogeneous  (y'=x+y+z, z'=-y+z)": {
        "dim": 2, "eqs": ["x + y + z", "-y + z"], "x0": 0.0, "y0": [0.0, 1.0], "x_end": 1.5, "n": 20,
    },
    "5 [2D]: Lotka–Volterra (Predator–Prey)": {
        "dim": 2, "eqs": ["1.2*y - 0.6*y*z", "-0.8*z + 0.3*y*z"], "x0": 0.0, "y0": [2.0, 1.0], "x_end": 15.0, "n": 300,
    },
    "6 [2D]: Picard-Friendly  (y'=x+z, z'=x-y)": {
        "dim": 2, "eqs": ["x + z", "x - y"], "x0": 0.0, "y0": [1.0, 0.0], "x_end": 1.5, "n": 15,
    },
    "7 [3D]: SIR Epidemic Model": {
        "dim": 3, "eqs": ["-0.3*y*z", "0.3*y*z - 0.1*z", "0.1*z"], "x0": 0.0, "y0": [0.99, 0.01, 0.0], "x_end": 60.0, "n": 300,
    },
    "8 [3D]: Lorenz Chaotic System  (n ≥ 1000)": {
        "dim": 3, "eqs": ["10*(z - y)", "y*(28 - w) - z", "y*z - (8/3)*w"], "x0": 0.0, "y0": [1.0, 1.0, 1.0], "x_end": 10.0, "n": 1500,
    },
    "9 [4D]: Coupled Oscillators": {
        "dim": 4, "eqs": ["z", "-2*y + w", "u", "y - 2*w"], "x0": 0.0, "y0": [1.0, 0.0, 0.0, 0.0], "x_end": 10.0, "n": 200,
    },
}

METHOD_FORMULAS = {
    "Euler's Method": [
        ("System", "Y′ = F(x, Y),   Y(x₀) = Y₀"),
        ("Step size", "h = (xₙ − x₀) / n"),
        ("Update", "Yᵢ₊₁ = Yᵢ + h · F(xᵢ, Yᵢ)"),
    ],
    "Modified Euler (Heun's)": [
        ("System", "Y′ = F(x, Y),   Y(x₀) = Y₀"),
        ("Predictor", "Yᵢ₊₁⁽ᵖ⁾ = Yᵢ + h · F(xᵢ, Yᵢ)"),
        ("Corrector", "Yᵢ₊₁ = Yᵢ + (h / 2) · [ F(xᵢ, Yᵢ) + F(xᵢ₊₁, Yᵢ₊₁⁽ᵖ⁾) ]"),
    ],
    "Runge-Kutta (RK4)": [
        ("System", "Y′ = F(x, Y),   Y(x₀) = Y₀"),
        ("k₁", "k₁ = h · F(xᵢ, Yᵢ)"),
        ("k₂", "k₂ = h · F(xᵢ + h/2, Yᵢ + k₁/2)"),
        ("k₃", "k₃ = h · F(xᵢ + h/2, Yᵢ + k₂/2)"),
        ("k₄", "k₄ = h · F(xᵢ + h, Yᵢ + k₃)"),
        ("Update", "Yᵢ₊₁ = Yᵢ + (1 / 6) · (k₁ + 2k₂ + 2k₃ + k₄)"),
    ],
    "Picard's Iteration": [
        ("System", "Y′ = F(x, Y),   Y(x₀) = Y₀"),
        ("Initial", "Y⁽⁰⁾(x) = Y₀"),
        ("Iteration", "Y⁽ⁿ⁺¹⁾(x) = Y₀ + ∫ₓ₀ˣ F(t, Y⁽ⁿ⁾(t)) dt"),
    ],
    "Taylor's Method": [
        ("System", "Y′ = F(x, Y),   Y(x₀) = Y₀"),
        ("Total D", "D(g) = ∂g/∂x + Σ (∂g/∂yᵣ) · fᵣ"),
        ("Series", "Y(x) = Y₀ + (x − x₀)·Y′₀ + (x − x₀)²/2!·Y″₀ + …"),
    ],
    "Milne's P-C": [
        ("Start", "First 3 steps computed using RK4 (requires n ≥ 4)"),
        ("Predictor", "Yₙ₊₁⁽ᵖ⁾ = Yₙ₋₃ + (4h / 3) · (2Fₙ − Fₙ₋₁ + 2Fₙ₋₂)"),
        ("Corrector", "Yₙ₊₁ = Yₙ₋₁ + (h / 3) · (Fₙ₊₁⁽ᵖ⁾ + 4Fₙ + Fₙ₋₁)"),
    ],
    "Adams-Bashforth": [
        ("Note", "Adams-Bashforth-Moulton 4-step P-C (requires n ≥ 4)"),
        ("Start", "First 3 steps computed using RK4"),
        ("Predictor", "Yₙ₊₁⁽ᵖ⁾ = Yₙ + (h / 24) · (55Fₙ − 59Fₙ₋₁ + 37Fₙ₋₂ − 9Fₙ₋₃)"),
        ("Corrector", "Yₙ₊₁ = Yₙ + (h / 24) · (9Fₙ₊₁⁽ᵖ⁾ + 19Fₙ − 5Fₙ₋₁ + Fₙ₋₂)"),
    ],
}

COMPARISON_STYLES = {
    "Euler's Method": dict(color="#EC407A", linestyle=":", marker="v"),
    "Modified Euler (Heun's)": dict(color="#E53935", linestyle="--", marker="o"),
    "Runge-Kutta (RK4)": dict(color="#1E88E5", linestyle="-", marker="s"),
    "Milne's P-C": dict(color="#43A047", linestyle="--", marker="^"),
    "Adams-Bashforth": dict(color="#00ACC1", linestyle="-.", marker="P"),
    "Taylor's Method": dict(color="#FB8C00", linestyle=":", marker="D"),
    "Picard's Iteration": dict(color="#8E24AA", linestyle="-.", marker="x"),
}


