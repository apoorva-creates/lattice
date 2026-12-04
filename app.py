import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Lattice Checker", page_icon="🔷", layout="wide")


# ---------- presets ----------
def gen(elems, pred):
    return "\n".join(f"{a}<{b}" for a in elems for b in elems if a != b and pred(a, b))


def subset(x, y):
    X = "" if x == "∅" else x
    Y = "" if y == "∅" else y
    return all(c in Y for c in X)


D12 = ["1", "2", "3", "4", "6", "12"]
D30 = ["1", "2", "3", "5", "6", "10", "15", "30"]
SUBS = ["∅", "a", "b", "c", "ab", "ac", "bc", "abc"]

PRESETS = {
    "Divisors of 12": (",".join(D12), gen(D12, lambda a, b: int(b) % int(a) == 0)),
    "Subsets of {a,b,c}": (",".join(SUBS), gen(SUBS, subset)),
    "Divisors of 30": (",".join(D30), gen(D30, lambda a, b: int(b) % int(a) == 0)),
    "Pentagon N5": ("0,a,b,c,1", "0<a\na<b\nb<1\n0<c\nc<1"),
    "Two tops (not a lattice)": ("a,b,c,d", "a<c\na<d\nb<c\nb<d"),
    "Missing top (not a lattice)": ("0,a,b", "0<a\n0<b"),
    "Not a poset (cycle)": ("a,b,c", "a<b\nb<c\nc<a"),
    "Custom": ("a,b,c", "a<b\nb<c"),
}


# ---------- logic ----------
def parse(el_text, rel_text):
    seen, E = set(), []
    for x in el_text.replace(",", " ").split():
        if x not in seen:
            seen.add(x)
            E.append(x)
    n = len(E)
    idx = {x: i for i, x in enumerate(E)}
    L = [[i == j for j in range(n)] for i in range(n)]
    for line in rel_text.replace(";", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace("<=", "<").replace("≤", "<").split("<")
        if len(parts) != 2:
            raise ValueError(f"Could not read “{line}”. Use the form x<y.")
        a, b = parts[0].strip(), parts[1].strip()
        for v in (a, b):
            if v not in idx:
                raise ValueError(f"“{v}” is not in the element list.")
        L[idx[a]][idx[b]] = True
    for t in range(n):  # transitive closure
        for i in range(n):
            if L[i][t]:
                for j in range(n):
                    if L[t][j]:
                        L[i][j] = True
    return E, L


def find_cycle(E, L):
    n = len(E)
    for i in range(n):
        for j in range(i + 1, n):
            if L[i][j] and L[j][i]:
                return f"{E[i]} ≤ {E[j]} and {E[j]} ≤ {E[i]} but they are different elements (antisymmetry fails)"
    return None


def covers(L):
    n = len(L)
    out = []
    for a in range(n):
        for b in range(n):
            if a != b and L[a][b]:
                if not any(k not in (a, b) and L[a][k] and L[k][b] for k in range(n)):
                    out.append((a, b))
    return out


def levels(L):
    n = len(L)
    memo = {}

    def lev(i):
        if i not in memo:
            memo[i] = max([lev(j) + 1 for j in range(n) if j != i and L[j][i]], default=0)
        return memo[i]

    return [lev(i) for i in range(n)]


def bound(L, x, y, up=True):
    n = len(L)
    B = [z for z in range(n) if (L[x][z] and L[y][z] if up else L[z][x] and L[z][y])]
    best = [z for z in B if all((L[z][w] if up else L[w][z]) for w in B)]
    ext = [z for z in B if all(w == z or not (L[w][z] if up else L[z][w]) for w in B)]
    return B, (best[0] if best else None), ext


def names(E, ids):
    return "{" + ", ".join(E[i] for i in ids) + "}" if ids else "none"


def draw(E, L, cov, lv, x, y):
    n = len(E)
    by = {}
    for i, l in enumerate(lv):
        by.setdefault(l, []).append(i)
    pos = {}
    for l, items in by.items():
        for k, i in enumerate(items):
            pos[i] = ((k + 1) / (len(items) + 1), l)
    UB, ub_res, _ = bound(L, x, y, True)
    LB, lb_res, _ = bound(L, x, y, False)
    fig, ax = plt.subplots(figsize=(6, 1.2 + 1.3 * max(lv)))
    for a, b in cov:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="#7a8a90", zorder=1)
    for i in range(n):
        edge, face, lw, tc = "#16242b", "white", 1.5, "#16242b"
        if i in UB:
            edge, lw = "#2f6fb5", 3.5
        if i in LB:
            edge, lw = "#b7791f", 3.5
        if i in (ub_res, lb_res):
            face = "#dff3ee"
        if i in (x, y):
            face, tc = "#16242b", "white"
        ax.scatter(*pos[i], s=1300, c=face, edgecolors=edge, linewidths=lw, zorder=2)
        ax.text(pos[i][0], pos[i][1], E[i], ha="center", va="center", color=tc, fontsize=11, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, max(lv) + 0.5)
    ax.axis("off")
    return fig


# ---------- UI ----------
st.title("Lattice Checker")
st.write(
    "Enter a partially ordered set. The app draws its Hasse diagram and tests whether every pair "
    "has a least upper bound (LUB, join) and a greatest lower bound (GLB, meet)."
)

left, right = st.columns([1, 1.4])

with left:
    choice = st.selectbox("Example", list(PRESETS))
    e0, r0 = PRESETS[choice]
    el = st.text_input("Elements (comma separated)", e0, key=f"el_{choice}")
    rel = st.text_area("Relations, one x<y per line (x ≤ y)", r0, height=160, key=f"rel_{choice}")
    st.caption("Reflexive and transitive pairs are added automatically, so list only the covering pairs.")

try:
    E, L = parse(el, rel)
    if not E:
        raise ValueError("Add at least one element.")
except ValueError as err:
    st.error(str(err))
    st.stop()

cycle = find_cycle(E, L)
if cycle:
    st.error(f"Not a partial order, so not a lattice. {cycle}.")
    st.stop()

n = len(E)
cov = covers(L)
lv = levels(L)

fails = []
join_t = [[""] * n for _ in range(n)]
meet_t = [[""] * n for _ in range(n)]
for i in range(n):
    for j in range(n):
        _, u, uext = bound(L, i, j, True)
        _, l, lext = bound(L, i, j, False)
        join_t[i][j] = E[u] if u is not None else "✗"
        meet_t[i][j] = E[l] if l is not None else "✗"
        if i < j:
            if u is None:
                fails.append((i, j, True))
            if l is None:
                fails.append((i, j, False))

with right:
    if not fails:
        st.success("This is a lattice. Every pair has a join (LUB) and a meet (GLB).")
    else:
        st.error(f"This is not a lattice. {len(fails)} failing case(s) found.")

with left:
    st.subheader("Test one pair")
    c1, c2 = st.columns(2)
    x = E.index(c1.selectbox("x", E, index=0))
    y = E.index(c2.selectbox("y", E, index=min(1, n - 1)))
    UB, u, uext = bound(L, x, y, True)
    LB, l, lext = bound(L, x, y, False)
    st.markdown(f"**Upper bounds:** {names(E, UB)}")
    st.markdown(
        f"{E[x]} ∨ {E[y]} (join, LUB) = **{E[u]}**" if u is not None
        else f"**No join (LUB)**" + (f", minimal upper bounds: {names(E, uext)}" if UB else ", no upper bound")
    )
    st.markdown(f"**Lower bounds:** {names(E, LB)}")
    st.markdown(
        f"{E[x]} ∧ {E[y]} (meet, GLB) = **{E[l]}**" if l is not None
        else f"**No meet (GLB)**" + (f", maximal lower bounds: {names(E, lext)}" if LB else ", no lower bound")
    )

with right:
    st.subheader("Hasse diagram")
    st.pyplot(draw(E, L, cov, lv, x, y))
    st.caption("Blue outline = upper bounds of the chosen pair, amber = lower bounds, green fill = join or meet.")

st.subheader("Pairs that fail")
if not fails:
    st.write(f"None. All {n * (n - 1) // 2} pairs have a join and a meet.")
for i, j, up in fails:
    B, _, ext = bound(L, i, j, up)
    kind = "join, LUB" if up else "meet, GLB"
    sym = "∨" if up else "∧"
    word = ("upper", "minimal", "least") if up else ("lower", "maximal", "greatest")
    why = (f"they have no common {word[0]} bound at all" if not B else
           f"their common {word[0]} bounds have several {word[1]} elements {names(E, ext)}, so there is no single {word[2]} one")
    st.markdown(f"- **{E[i]} {sym} {E[j]}** ({kind}) does not exist: {why}.")

t1, t2 = st.tabs(["Join table (LUB)", "Meet table (GLB)"])
t1.dataframe(pd.DataFrame(join_t, index=E, columns=E), use_container_width=True)
t2.dataframe(pd.DataFrame(meet_t, index=E, columns=E), use_container_width=True)
