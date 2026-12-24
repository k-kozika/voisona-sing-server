"""DAG-preserving scalar SSA normalization.

Integration: Shadow.output=output; core._leaf_templates=leaf_templates;
head.leaf_templates=leaf_templates; export summaries pass through metadata().
Export lowerers must check an identity cache BEFORE recursive child lowering.
"""

from __future__ import annotations

from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent


class CachedTuple(tuple):
    """Tuple-compatible expression with O(1) hash/repr and DAG-aware equality."""

    def __new__(cls, values, uid, pool):
        obj = super().__new__(cls, values)
        obj.uid = uid
        obj.pool = pool
        obj.cached_hash = tuple.__hash__(obj)
        return obj

    def __hash__(self):
        return self.cached_hash

    def __repr__(self):
        return f"DAGNode({self.pool}:{self.uid})"

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, tuple):
            return False
        if isinstance(other, CachedTuple) and self.pool == other.pool:
            return False
        pending = [(self, other)]
        seen = set()
        while pending:
            a, b = pending.pop()
            if a is b:
                continue
            if isinstance(a, tuple) and isinstance(b, tuple):
                pair = (id(a), id(b))
                if pair in seen:
                    continue
                seen.add(pair)
                if len(a) != len(b):
                    return False
                pending.extend(zip(a, b))
            elif a != b:
                return False
        return True

    def __ne__(self, other):
        return not self == other


class Interner:
    _next_pool = 0

    def __init__(self):
        Interner._next_pool += 1
        self.pool = Interner._next_pool
        self.nodes = {}
        self.next_id = 0

    def make(self, op, children=(), source=None, slot=None):
        key = (
            ("leaf", source, slot)
            if op == "leaf"
            else (op, *(child.uid for child in children))
        )
        node = self.nodes.get(key)
        if node is None:
            values = ("leaf", source, slot) if op == "leaf" else (op, *children)
            node = CachedTuple(values, self.next_id, self.pool)
            self.next_id += 1
            self.nodes[key] = node
        return node


def normalize(expr, interner=None):
    """Return (template, unique actual leaves) without expanding shared SSA nodes.

    Leaf slots are assigned in first depth-first occurrence order. Equal actual
    source/index leaves share one slot; arithmetic order and operands are intact.
    """
    pool = interner if interner is not None else Interner()
    memo = {}
    actual = []
    leaf_slots = {}
    stack = [(expr, False)]
    while stack:
        node, ready = stack.pop()
        ident = id(node)
        if ident in memo:
            continue
        if not isinstance(node, tuple) or not node or not isinstance(node[0], str):
            raise ValueError("unproven/non-expression value during DAG normalization")
        if node[0] == "leaf":
            if (
                len(node) != 3
                or not isinstance(node[1], str)
                or not isinstance(node[2], tuple)
            ):
                raise ValueError("invalid source leaf")
            key = (node[1], node[2])
            slot = leaf_slots.get(key)
            if slot is None:
                slot = len(actual)
                leaf_slots[key] = slot
                actual.append(node)
            memo[ident] = pool.make("leaf", source=node[1], slot=slot)
        elif ready:
            memo[ident] = pool.make(
                node[0], tuple(memo[id(child)] for child in node[1:])
            )
        else:
            stack.append((node, True))
            stack.extend(
                (child, False) for child in reversed(node[1:]) if id(child) not in memo
            )
    return memo[id(expr)], actual


def output(shadow, addr, count):
    """Drop-in Shadow.output returning legacy template/destinations/leaves groups."""
    groups = {}
    pool = Interner()
    root_cache = {}
    hits = 0
    for i in range(count):
        expr = shadow.get_mem(addr + i * 4, 4)[0]
        key = id(expr)
        if key in root_cache:
            tpl, leaves = root_cache[key]
            hits += 1
        else:
            tpl, leaves = (
                (pool.make("leaf", source=expr[1], slot=0), [expr])
                if expr[0] == "leaf"
                else normalize(expr, pool)
            )
            if len(root_cache) >= 4096:
                root_cache.clear()
            root_cache[key] = (tpl, leaves)
        g = groups.get(tpl)
        if g is None:
            g = {"template": tpl, "destinations": [], "leaves": [[] for _ in leaves]}
            groups[tpl] = g
        g["destinations"].append(i)
        for dst, leaf in zip(g["leaves"], leaves):
            dst.extend(leaf[2])
    shadow.normalization_stats = {
        "format": "dag_unique_leaf_slots_v1",
        "outputs": count,
        "groups": len(groups),
        "interned_template_nodes": len(pool.nodes),
        "root_identity_cache_hits": hits,
    }
    return list(groups.values())


def leaf_templates(root):
    """Unique leaf slots, ordered by slot; suitable for source-set/report walks."""
    found = {}
    seen = set()
    stack = [root]
    while stack:
        node = stack.pop()
        ident = id(node)
        if ident in seen:
            continue
        seen.add(ident)
        if node[0] == "leaf":
            found[node[2]] = node
        else:
            stack.extend(reversed(node[1:]))
    return [found[k] for k in sorted(found)]


def encode_dag(roots):
    nodes = []
    ids = {}
    for root in roots:
        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            key = id(node)
            if key in ids:
                continue
            if node[0] == "leaf":
                ids[key] = len(nodes)
                nodes.append({"op": "leaf", "source": node[1], "slot": node[2]})
            elif ready:
                ids[key] = len(nodes)
                nodes.append(
                    {"op": node[0], "args": [ids[id(child)] for child in node[1:]]}
                )
            else:
                stack.append((node, True))
                stack.extend(
                    (child, False)
                    for child in reversed(node[1:])
                    if id(child) not in ids
                )
    return {
        "format": "expression_dag_v1",
        "nodes": nodes,
        "roots": [ids[id(root)] for root in roots],
    }


def metadata(summary):
    """Replace shared tuple trees before json.dumps; graph files are untouched."""
    result = dict(summary)
    recipes = summary.get("recipes", [])
    if not recipes:
        return result
    dag = encode_dag([recipe["expression"] for recipe in recipes])
    result["expression_dag"] = dag
    result["recipes"] = [
        {
            **{k: v for k, v in recipe.items() if k != "expression"},
            "expression": {"dag_root": root},
        }
        for recipe, root in zip(recipes, dag["roots"])
    ]
    return result


def lower(root, emit):
    """Iterative identity-memoized lowering helper; emit(node, child_results)."""
    cache = {}
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        key = id(node)
        if key in cache:
            continue
        if node[0] == "leaf":
            cache[key] = emit(node, ())
        elif ready:
            cache[key] = emit(node, tuple(cache[id(child)] for child in node[1:]))
        else:
            stack.append((node, True))
            stack.extend(
                (child, False) for child in reversed(node[1:]) if id(child) not in cache
            )
    return cache[id(root)]
