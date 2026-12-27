"""Chart registry: one item per chart kind found in the research, as data.

The items live in `registry/charts/items/*.yaml`. Adding a chart means adding an
item there (and a drawing archetype only if no existing one fits). Selection code
never branches on a chart's name.

Unit: one item = one chart row of the research documents. The same
chart found in two documents is one item that keeps both source ids as aliases.
Variants such as sort order, orientation or 100 % stacking are options of the
item's drawing archetype, not separate drawing functions.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, model_validator

from ..config import read_registry_yaml, registry_path
from ..specs import FieldType, Intent, Spec, SpecError, load_spec

Familiarity = Literal["high", "medium", "low"]
Tier = Literal["core", "extended", "specialist", "discouraged"]     # research doc 14, section 7.2
SelectionPath = Literal["intent", "method", "both"]
Status = Literal["drawable", "not_yet"]
Op = Literal["==", "!=", "<=", ">=", "<", ">", "in", "not_in", "between"]

# The data-shape variables a condition may test. Computed for the data a chart
# would show (research doc 08 section 2.1, doc 16 section 3).
SHAPE_VARS = (
    "n_rows", "n_categories", "n_series", "n_measures", "n_time_points", "n_groups",
    "n_levels", "n_units", "obs_per_group", "max_label_len", "range_ratio", "dominant_share",
    "regular_interval", "has_negative", "has_zero", "sums_to_whole", "skewed", "has_outliers",
    "has_interval", "has_target", "has_geo", "has_boundary", "audience", "read_mode", "purpose",
    # added 2026-12-19 after the registry workers found conditions these could not express
    "n_sets", "n_nodes", "n_axes", "n_entities", "n_cycles", "period_len",
    "category_type",        # field type of the category axis: N, O or T
    "geo_kind",             # point, region or route
    "is_rate", "is_rank", "is_integer", "is_stage_ordered", "is_edge_list", "is_matrix",
    "is_bridge",            # a start value, signed changes and an end value
    "has_gaps", "paired", "has_model", "has_censoring", "has_score_label", "has_treatment",
)


class Condition(Spec):
    """One testable requirement, e.g. n_categories <= 15."""

    var: str
    op: Op
    value: Any
    proposed: bool = False          # True = a researcher's proposal, not a sourced threshold
    source: str | None = None       # where a sourced threshold comes from
    note: str | None = None

    @model_validator(mode="after")
    def _known_var_and_source(self) -> "Condition":
        if self.var not in SHAPE_VARS:
            raise ValueError(f"unknown data-shape variable {self.var!r} (known: {', '.join(SHAPE_VARS)})")
        if not self.proposed and not self.source:
            raise ValueError("a condition is either proposed: true or names its source")
        if self.op == "between" and not (isinstance(self.value, list) and len(self.value) == 2):
            raise ValueError("op 'between' needs value [low, high]")
        if self.op in ("in", "not_in") and not isinstance(self.value, list):
            raise ValueError(f"op {self.op!r} needs a list value")
        return self


class RoleRequirement(Spec):
    """A field the chart needs, e.g. category (N or O), value (Q)."""

    name: str
    types: list[FieldType] = Field(min_length=1)
    required: bool = True
    max_count: int = 1              # how many columns may fill this role


class ChartItem(Spec):
    id: str = Field(pattern=r"^CH-\d{4}$")
    aliases: list[str] = Field(min_length=1)        # source ids: GEN-###, CMP-##, SPC-###
    name_en: str
    name_ko: str
    other_names: list[str] = Field(default_factory=list)
    family: str                                     # e.g. magnitude, time, distribution, survival
    domain: str | None = None                       # specialist field, e.g. "survival-clinical"
    intents: list[Intent] = Field(default_factory=list)
    roles: list[RoleRequirement] = Field(default_factory=list)
    conditions: list[Condition] = Field(default_factory=list)
    required_elements: list[str] = Field(default_factory=list)   # what the picture must show
    misuse: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)        # chart ids or source ids
    familiarity: Familiarity                                     # for a general (executive) reader
    familiarity_expert: Familiarity | None = None                # for a reader from the chart's own field
    familiarity_basis: str | None = None
    tier: Tier
    path: SelectionPath
    placement: Literal["main", "appendix", "either"] = "either"  # body evidence or appendix diagnostic
    text_alternative: str | None = None                          # what to say instead when no chart alternative fits
    conceptual: bool = False                                     # drawn from an idea, not from data
    method_ids: list[str] = Field(default_factory=list)          # methods whose standard output this is
    needs: list[str] = Field(default_factory=list)               # extra inputs, e.g. boundary, spec_limits
    guideline_flags: list[str] = Field(default_factory=list)
    draw_function: str | None = None                # drawing archetype name
    draw_options: dict[str, Any] = Field(default_factory=dict)
    status: Status = "not_yet"
    sources: list[str] = Field(min_length=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "ChartItem":
        if self.status == "drawable" and not self.draw_function:
            raise ValueError("a drawable item must name its draw_function")
        if self.tier == "specialist" and self.path == "intent":
            raise ValueError("a specialist chart is chosen by method, not by intent (path: method or both)")
        return self


class ChartRegistry:
    def __init__(self, items: list[ChartItem]):
        self.items = items
        self._by_id: dict[str, ChartItem] = {}
        self._by_alias: dict[str, ChartItem] = {}
        for item in items:
            if item.id in self._by_id:
                raise SpecError(f"chart registry: id {item.id} appears more than once")
            self._by_id[item.id] = item
            for alias in item.aliases:
                if alias in self._by_alias:
                    raise SpecError(
                        f"chart registry: source id {alias} is claimed by {self._by_alias[alias].id} and {item.id}"
                    )
                self._by_alias[alias] = item

    def get(self, key: str) -> ChartItem:
        """Look up by registry id or by a source id (alias)."""
        item = self._by_id.get(key) or self._by_alias.get(key)
        if item is None:
            raise SpecError(f"chart registry: no chart {key!r}")
        return item

    def has(self, key: str) -> bool:
        return key in self._by_id or key in self._by_alias

    def by_tier(self, tier: str) -> list[ChartItem]:
        return [item for item in self.items if item.tier == tier]

    def drawable(self) -> list[ChartItem]:
        return [item for item in self.items if item.status == "drawable"]

    def method_links(self, methods):
        """Drawable links keyed by the implementation that can actually produce the table."""
        automatic = methods.automatic_keys()
        for method in methods.implemented():
            for variant, impl in [(None, method.implementation), *method.implementation.variants.items()]:
                key = f"{method.id}:{variant}" if variant else method.id
                for link in impl.charts:
                    item = self.get(link.chart)
                    if item.status == "drawable":
                        yield key, link.table, item.id, key in automatic

    def intent_links(self) -> set[str]:
        """Drawable candidates from the same base and extension rows the selector evaluates."""
        from .rules_extra import load_selection_rules

        candidates = {ref.chart for row in load_selection_rules().table.rows
                      for ref in [*row.recommend, *row.alternative]}
        return {item.id for item in self.drawable() if item.id in candidates and item.tier != "discouraged"}

    def reachability(self, methods, evidence, *, include_paths=False):
        """Count distinct chart IDs. Paths can overlap, as can body and appendix appearances.
        Linked and Auto say what the engine can select. Only published rows count as shown: a chart whose message another
        chart shows (`published` False) was selected, but no slide draws it."""
        links = list(self.method_links(methods))
        intent = self.intent_links()
        linked = intent | {chart for _, _, chart, _ in links}
        automatic = {(key, table, chart) for key, table, chart, auto in links if auto}
        method = {chart for _, _, chart in automatic}
        shown = {"body": set(), "appendix": set()}
        for row in evidence:
            if not row.get("published", True):
                continue
            path = row.get("path", "method")
            if ((path == "method" and (row["method"], row["table"], row["chart"]) in automatic)
                    or (path == "intent" and row["chart"] in intent)):
                shown[row["placement"]].add(row["chart"])
        stages = [{c.id for c in self.drawable()}, linked, method | intent,
                  shown["body"] | shown["appendix"], shown["body"], shown["appendix"]]
        if include_paths:
            stages.extend([method, intent])
        groups = {"All": {c.id for c in self.items}}
        for attribute in ("tier", "placement", "family"):
            for name in sorted({getattr(c, attribute) for c in self.items}):
                groups[f"{attribute}/{name}"] = {c.id for c in self.items if getattr(c, attribute) == name}
        return {name: (len(ids), *(len(ids & stage) for stage in stages)) for name, ids in groups.items()}

    def counts(self) -> dict[str, dict[str, int]]:
        """Items per tier, split by status. The answer to 'how many kinds can the engine draw'."""
        table: dict[str, dict[str, int]] = {}
        for item in self.items:
            row = table.setdefault(item.tier, {"drawable": 0, "not_yet": 0})
            row[item.status] += 1
        return table


@lru_cache(maxsize=None)
def load_chart_registry() -> ChartRegistry:
    folder = registry_path("charts", "items")
    files = sorted(folder.glob("*.yaml"))
    if not files:
        raise SpecError(f"chart registry: no item files in {folder}")
    items: list[ChartItem] = []
    for file in files:
        rows = read_registry_yaml("charts", "items", file.name)
        if not isinstance(rows, list):
            raise SpecError(f"chart registry: {file} must be a list of items")
        for index, row in enumerate(rows):
            label = row.get("id", f"item {index}") if isinstance(row, dict) else f"item {index}"
            items.append(load_spec(ChartItem, row, f"chart registry {file.name} {label}"))
    _mark_drawable(items)
    return ChartRegistry(items)


def _mark_drawable(items: list[ChartItem]) -> None:
    """Set status from `registry/charts/drawable/*.yaml`.

    Each of those files is a list of chart ids whose drawing has been built and
    checked with an example picture. Keeping the lists apart from the item files
    lets several drawing tickets record their work without editing the same file.
    An id listed there must exist and its drawing archetype must be registered.
    """
    from .. import draw      # imported here: the registry itself stays readable without matplotlib loaded

    by_id = {item.id: item for item in items}
    folder = registry_path("charts", "drawable")
    for file in sorted(folder.glob("*.yaml")):
        listed = read_registry_yaml("charts", "drawable", file.name) or []
        if not isinstance(listed, list):
            raise SpecError(f"chart registry: {file} must be a list of chart ids")
        for chart_id in listed:
            item = by_id.get(chart_id)
            if item is None:
                raise SpecError(f"chart registry: {file.name} lists unknown chart id {chart_id!r}")
            if item.draw_function not in draw.ARCHETYPES:
                raise SpecError(
                    f"chart registry: {file.name} lists {chart_id} as drawable but its drawing "
                    f"archetype {item.draw_function!r} is not built"
                )
            item.status = "drawable"
