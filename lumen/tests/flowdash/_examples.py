import pandas as pd

from lumen.flowdash import AGGREGATE_ID, DATA_ID, TABLE_ID

EFFECTS = pd.DataFrame({
    "gene": [f"G{i:02d}" for i in range(25) for _ in range(2)],
    "effect": [-float(i) - offset for i in range(25) for offset in (0.0, 0.5)],
})

# Each turbine row repeats its project's capacity, so summing p_cap over the rows counts a project once per turbine.
TURBINES = [
    ("Alta", "CA", 3.0, 1.0), ("Alta", "CA", 3.0, 1.0), ("Alta", "CA", 3.0, 1.0),
    ("Roscoe", "TX", 2.0, 1.0), ("Roscoe", "TX", 2.0, 1.0),
    ("Story", "IA", 1.0, 1.0),
]
INFLATED, CAPACITY = 14.0, 6.0


def turbines_sql():
    rows = ", ".join(f"('{n}', '{s}', {p}, {t})" for n, s, p, t in TURBINES)
    return f"SELECT * FROM (VALUES {rows}) AS t(p_name, t_state, p_cap, t_cap)"


def ad_hoc_kpi(ops):
    """A KPI showing the sum of p_cap over all turbine rows, wired as add_kpi wires one."""
    ops.add_node(TABLE_ID, {"ref": ops.ref, "table": "turbines"}, name="turbines")
    ops.add_node(AGGREGATE_ID, {"columns": ["p_cap"], "method": "sum"}, name="total_capacity_agg")
    ops.connect("turbines.pipeline", "total_capacity_agg.pipeline")
    ops.add_node(DATA_ID, {}, name="total_capacity_value")
    ops.connect("total_capacity_agg.result", "total_capacity_value.pipeline")
    ops.add_node("Widgets/KPI", {"label": "Total capacity", "format": ",.0f"}, name="total_capacity")
    ops.connect("total_capacity_value.data", "total_capacity.value",
                [{"op": "column", "column": "p_cap"}, {"op": "aggregate", "how": "last"}])
    ops.place_tile("total_capacity", area="top")
    return ops.instance_id("total_capacity")
