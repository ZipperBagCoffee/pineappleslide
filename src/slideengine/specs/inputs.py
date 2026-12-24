"""What the person gives the engine: the question, the data, and optional facts
that data alone cannot tell (research doc 18, section 5.2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import Field, FiniteFloat, PositiveInt, field_validator, model_validator

from .base import INTENTS, Audience, Purpose, Spec

# What a column is, when the person says so. Data alone often cannot tell these apart.
DomainRole = Literal["series", "score", "lower", "maturity", "strike", "state_from", "state_to", "inspection_units",
                     "text", "region", "count", "backlog", "wip", "se", "post", "event_count", "gene"]
ColumnRole = Literal[
    DomainRole,
    "outcome",      # the measure the question is about
    "normality",    # outcome whose distribution is being checked
    "paired_measurement",  # second reading on the same unit as the outcome
    "reference",    # the column the outcome is compared against (budget, plan, forecast, ...)
    "group",        # arms or segments being compared (treatment/control, ...)
    "treatment",    # 1 = treated (ever treated for DiD), 0 = control
    "period",       # observation period, integer steps on the treatment time scale
    "cohort_time",  # first treated period, ignored for never-treated controls
    "running_var",  # score determining assignment in a sharp discontinuity design
    "visit",        # quantitative or calendar visit in a longitudinal design
    "part", "appraiser",  # crossed measurement study
    "factor",       # controlled numerical factor in a factorial design
    "time",         # the time axis
    "unit_id",      # identifier of the unit one row describes
    "interim_look", # first planned analysis including this unit, numbered from 1
    "system_id",    # repairable system, repeated across repairs
    "event_time",   # age at repair, blank only for a system with no repairs
    "end_of_observation",  # final observed age, constant within system
    "duration",     # time-to-event length (survival analysis)
    "event",        # 1 = event happened, 0 = censored (survival analysis)
    "subgroup",     # a rational subgroup or batch (process control)
    "covariate",    # an adjustment variable
    "feature",      # numeric columns to project together
    "predictor",    # numeric input to a prediction model
    "predicted_value",  # held-out continuous prediction for an observed outcome
    "exposure",     # positive exposure, log offset for a count GLM
    "predicted_score", "true_label",  # held-out scores (larger means positive) and 0/1 truth
    "monitor_period", "monitor_value",  # ordered window and monitored numeric variable
    "train_size", "train_score", "validation_score",  # one pair of scores per size and fold
    "weight",       # row weight
]

# Roles of a single observation table, independent of the analysis design.
# Names follow the drawing contracts. Physical column names are supplied by the caller.
TableRole = Literal[
    "time", "series", "x", "y", "size", "category", "value", "reference", "lower", "upper",
    "estimate", "group", "stage", "stage_order", "location", "region", "tile_x", "tile_y",
    "latitude", "longitude", "level", "level2", "level3", "row", "column", "status",
    "panel", "grid_row", "grid_column", "width", "set", "count", "source", "target", "weight",
    "label", "color", "color_value", "stage2", "stage3", "stage4",
    "value2", "value3", "value4", "value5", "value6", "value7", "value8",
]

TargetKind = Literal["target", "lower_spec", "upper_spec", "baseline", "budget",
                     "threshold", "false_positive_cost", "false_negative_cost",
                     "equivalence_margin", "agreement_limit", "planned_effect", "planned_sd", "target_power",
                     "minimum_effect"]      # the smallest difference worth acting on, in the unit it is reported in (pp for a rate)
FinanceDesign = Literal["portfolio", "markets", "credit", "sensitivity", "scenarios",
                        "d6_risk_scores", "d6_risk_losses"]
OperationsDesign = Literal["survey", "topics", "supply", "flow", "spatial",
                           "d6_ops_load", "d6_ops_inventory", "d6_ops_abc", "d6_geo_travel",
                           "d6_geo_territory", "d6_text_nps", "d6_text_words"]
InferenceDesign = Literal["uncertainty", "structural", "profiles", "dose_response"]
BiomedDesign = Literal["clinical_meta", "oncology", "omics", "assay", "outbreak"]
EngineeringDesign = Literal[
    "d6_sig_spectrum",
    "d6_sig_eye",
    "d6_sig_pattern",
    "d6_sig_flow",
    "d6_sig_sweep",
    "d6_ctrl_loop",
    "d6_ctrl_transient",
    "ml_training", "ml_diagnostics", "quality_acceptance", "signal", "reliability_stress"]
DiagnosticDesign = Literal["d5_dist_prob", "d5_reg_diag", "d5_group_est", "d5_unc_curves"]
TimeCausalDesign = Literal["d5_ts_dependence", "d5_ts_breaks", "d5_causal_panel", "d5_causal_robust"]
MLStructureDesign = Literal["d5_ml_ranking", "d5_ml_explain", "d5_ml_inspection", "d5_highdim_structure"]
ClinicalStudyDesign = Literal["d6_bio_survival",
                              "d6_bio_safety",
                              "d6_bio_response",
                              "d6_bio_trial",
                              "d6_bio_loci",
                              "d6_bio_expression",
                              "d6_bio_links"]
QualityStudyDesign = Literal["d6_qual_subgroups", "d6_qual_individuals", "d6_qual_attributes",
                             "d6_qual_gage", "d6_qual_factorial", "d6_qual_surface", "d6_qual_wafer",
                             "d6_rel_lifetime", "d6_rel_stress"]
DomainDesign = Literal["repeated", "mixed", "cluster", "embedding", "gage", "doe", QualityStudyDesign,
                       FinanceDesign, OperationsDesign, InferenceDesign, BiomedDesign, EngineeringDesign,
                       DiagnosticDesign, TimeCausalDesign, MLStructureDesign, ClinicalStudyDesign]


class PortfolioParams(Spec):
    window: int = Field(strict=True, ge=2)  # sample standard deviation
    band_width: FiniteFloat = Field(strict=True, gt=0)
    confidence: FiniteFloat = Field(strict=True, gt=0.5, lt=1)
    periods_per_year: int = Field(strict=True, gt=0)


class CreditParams(Spec):
    cutoff: FiniteFloat = Field(strict=True)
    bins: int = Field(strict=True, ge=2)
    smoothing: FiniteFloat = Field(strict=True, gt=0)


class ValueParams(Spec):
    unit: str = Field(min_length=1)


class ScenarioParams(ValueParams):
    target: FiniteFloat = Field(strict=True)
    horizon: int = Field(strict=True, gt=0)


# Each design declares its required roles, categorical roles, and parameter schema.
# The time role is retained as a date or a numeric index by the profiler.
FINANCE_DESIGNS = {
    "d6_risk_scores": ({"outcome", "score"}, set(), Spec),
    "d6_risk_losses": ({"outcome"}, set(), Spec),
    "portfolio": ({"time", "outcome", "reference", "lower"}, set(), PortfolioParams),
    "markets": ({"time", "maturity", "strike", "outcome", "reference"}, set(), Spec),
    "credit": ({"unit_id", "group", "time", "score", "outcome", "state_from", "state_to"},
               {"unit_id", "group"}, CreditParams),
    "sensitivity": ({"series", "outcome", "reference"}, {"series"}, ValueParams),
    "scenarios": ({"time", "outcome"}, set(), ScenarioParams),
}



class SurveyParams(Spec):
    min_n: int = Field(strict=True, gt=0)


class TopicParams(Spec):
    top_n: int = Field(strict=True, gt=0)
    terms_per_topic: int = Field(strict=True, gt=0)
    smoothing: FiniteFloat = Field(strict=True, gt=0)


class StockParams(Spec):
    current: FiniteFloat = Field(strict=True, ge=0)
    proposed: FiniteFloat = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def distinct(self):
        if self.current == self.proposed:
            raise ValueError("Supply policies need distinct stock levels")
        return self


class FlowParams(Spec):
    service_rate: FiniteFloat = Field(strict=True, gt=0)
    proposed_rate: FiniteFloat = Field(strict=True, ge=0)
    unit: str = Field(min_length=1)


class LoadStudy(Spec):
    capacity: FiniteFloat = Field(strict=True, gt=0)


class InventoryStudy(Spec):
    order_cost: FiniteFloat = Field(strict=True, gt=0)
    daily_holding_cost: FiniteFloat = Field(strict=True, gt=0)
    safety_stock: FiniteFloat = Field(strict=True, ge=0)
    lead_time: FiniteFloat = Field(strict=True, gt=0)


class TravelStudy(Spec):
    minutes: list[PositiveInt] = Field(min_length=1)
    mode: str = Field(min_length=1)
    departure: str = Field(min_length=1)


class RecommendationStudy(Spec):
    previous_nps: FiniteFloat | None = Field(default=None, strict=True, ge=-100, le=100)


class WordStudy(Spec):
    min_frequency: int = Field(strict=True, gt=0)


OPERATIONS_DESIGNS = {
    "d6_ops_load": ({"time", "outcome"}, set(), LoadStudy),
    "d6_ops_inventory": ({"outcome"}, set(), InventoryStudy),
    "d6_ops_abc": ({"series", "outcome"}, {"series"}, Spec),
    "d6_geo_travel": ({"outcome", "reference", "score"}, set(), TravelStudy),
    "d6_geo_territory": ({"outcome", "reference", "series"}, {"series"}, Spec),
    "d6_text_nps": ({"outcome"}, set(), RecommendationStudy),
    "d6_text_words": ({"text", "outcome"}, {"text"}, WordStudy),
    "survey": ({"series", "group", "outcome", "score"}, {"series", "group"}, SurveyParams),
    "topics": ({"time", "series", "group", "text", "outcome"}, {"series", "group", "text"}, TopicParams),
    "supply": ({"time", "series", "outcome", "reference", "count"}, {"series"}, StockParams),
    "flow": ({"time", "outcome", "backlog", "wip", "count"}, set(), FlowParams),
    "spatial": ({"region", "group", "outcome"}, {"region", "group"}, Spec),
}


class DoseParams(Spec):
    dose_unit: str = ""
    unit: str = ""


class UncertaintyParams(Spec):
    unit: str = ""
    prior_mean: FiniteFloat = Field(strict=True)
    prior_sd: FiniteFloat = Field(strict=True, gt=0)
    sigma: FiniteFloat = Field(strict=True, gt=0)


class StructuralParams(Spec):
    initial: int = Field(strict=True, ge=3)  # intercept, slope and residual degrees of freedom
    lags: int = Field(strict=True, gt=0)
    horizon: int = Field(strict=True, gt=0)


class ProbabilityParams(Spec):
    distribution: Literal["normal", "lognormal", "exponential", "weibull", "extreme_value"]


class CountFitParams(Spec):
    family: Literal["poisson", "negative_binomial"]


class ExceedanceParams(Spec):
    threshold: FiniteFloat = Field(strict=True)


class SeasonalParams(Spec):
    periods: list[PositiveInt] = Field(min_length=2, max_length=2)  # short and long MSTL components

    @model_validator(mode="after")
    def distinct_cycles(self):
        if min(self.periods) < 2 or self.periods != sorted(set(self.periods)):
            raise ValueError("MSTL periods must increase strictly from at least two observations")
        return self


class EligibilityParams(Spec):
    cutoff: FiniteFloat = Field(strict=True)


class SurvivalStudy(Spec):
    tau: FiniteFloat = Field(strict=True, gt=0)
    bins: int = Field(strict=True, ge=2)
    risk_ticks: int = Field(strict=True, ge=2)


class PointsStudy(Spec):
    ticks: int = Field(strict=True, ge=2)


class SubgroupStudy(Spec):
    recent: PositiveInt


class IndividualStudy(Spec):
    weight: FiniteFloat = Field(strict=True, gt=0, le=1)
    h: FiniteFloat = Field(strict=True, gt=0)
    k: FiniteFloat = Field(strict=True, ge=0)
    no_event: str


class AttributeStudy(Spec):
    fixed_size: PositiveInt


class GageStudy(Spec):
    tolerance: FiniteFloat = Field(strict=True, gt=0)


class SurfaceStudy(Spec):
    points: int = Field(strict=True, ge=2)
    levels: PositiveInt
    max_secondary: FiniteFloat = Field(strict=True)


class WaferStudy(Spec):
    pass_bin: str = Field(min_length=1)
    ratio: FiniteFloat = Field(strict=True, gt=0)
    cpk: FiniteFloat = Field(strict=True, gt=0)


class SpectrumStudy(Spec):
    window_length: int = Field(strict=True, ge=2)
    overlap: int = Field(strict=True, ge=0)
    band_low: FiniteFloat = Field(strict=True, gt=0)
    band_high: FiniteFloat = Field(strict=True, gt=0)
    order: PositiveInt
    fault_frequencies: list[FiniteFloat] = Field(min_length=1)
    min_frequency: FiniteFloat = Field(strict=True, gt=0)
    bands: int = Field(strict=True, ge=2)
    wave_number: FiniteFloat = Field(strict=True, gt=0)

    @model_validator(mode="after")
    def check_frequencies(self):
        if min(self.fault_frequencies) <= 0:
            raise ValueError("Fault frequencies must be positive")
        return self


class TransferStudy(Spec):
    # Polynomial coefficients in descending powers of the Laplace variable.
    numerator: list[FiniteFloat] = Field(min_length=1)
    denominator: list[FiniteFloat] = Field(min_length=2)


class EyeStudy(TransferStudy):
    symbol_period: FiniteFloat = Field(strict=True, gt=0)


class MatchStudy(Spec):
    reference_impedance: FiniteFloat = Field(strict=True, gt=0)


class WindStudy(Spec):
    sectors: int = Field(strict=True, ge=2)
    threshold: FiniteFloat = Field(strict=True, gt=0)


class StressStudy(Spec):
    points: int = Field(strict=True, ge=3)
    early: FiniteFloat = Field(strict=True, gt=0)
    decay: FiniteFloat = Field(strict=True, gt=0)
    floor: FiniteFloat = Field(strict=True, ge=0)
    wear: FiniteFloat = Field(strict=True, gt=0)
    power: FiniteFloat = Field(strict=True, gt=1)
    use_kelvin: FiniteFloat = Field(strict=True, gt=0)


INFERENCE_DESIGNS = {
    "d6_qual_subgroups": ({"visit", "outcome"}, set(), SubgroupStudy),
    "d6_qual_individuals": ({"visit", "outcome", "reference", "text"}, {"text"}, IndividualStudy),
    "d6_qual_attributes": ({"visit", "outcome", "count", "reference", "event_count", "score", "inspection_units"},
                           set(), AttributeStudy),
    "d6_qual_gage": ({"part", "appraiser", "series", "outcome"}, {"part", "appraiser", "series"}, GageStudy),
    "d6_qual_factorial": ({"predictor", "reference", "score", "group", "outcome"}, {"group"}, Spec),
    "d6_qual_surface": ({"predictor", "reference", "outcome", "score"}, set(), SurfaceStudy),
    "d6_qual_wafer": ({"predictor", "reference", "series", "group", "text", "outcome", "visit", "unit_id"},
                      {"series", "group", "text", "unit_id"}, WaferStudy),
    "d6_rel_lifetime": ({"outcome", "event"}, set(), Spec),
    "d6_rel_stress": ({"predictor", "outcome"}, set(), StressStudy),
    "d6_bio_survival": ({"outcome", "event", "series", "group", "score"}, {"series", "group"}, SurvivalStudy),
    "d6_bio_safety": ({"series", "outcome", "count", "event_count", "reference"}, {"series"}, Spec),
    "d6_bio_response": ({"unit_id", "visit", "outcome", "event", "group", "series", "text"}, {"unit_id", "group", "series", "text"}, Spec),
    "d6_bio_trial": ({"post", "group", "text", "outcome", "predictor", "reference"}, {"group", "text"}, PointsStudy),
    "d6_bio_loci": ({"series", "gene", "count", "outcome"}, {"series", "gene"}, Spec),
    "d6_bio_expression": ({"series", "gene", "group", "outcome", "text", "score"}, {"series", "gene", "group", "text"}, Spec),
    "d6_bio_links": ({"series", "count", "reference", "group", "score", "outcome", "text"},
                     {"series", "group", "text"}, Spec),
    "d5_ml_ranking": ({"score", "outcome"}, set(), Spec),
    "d5_ml_explain": ({"feature", "outcome"}, set(), Spec),
    "d5_ml_inspection": ({"feature", "outcome", "score", "series"}, {"series"}, Spec),
    "d5_highdim_structure": ({"feature", "group", "unit_id"}, {"group", "unit_id"}, Spec),
    "d5_ts_dependence": ({"time", "outcome", "reference"}, set(), SeasonalParams),
    "d5_ts_breaks": ({"time", "outcome", "reference", "se"}, set(), Spec),
    "d5_causal_panel": ({"time", "outcome", "feature", "post"}, set(), Spec),
    "d5_causal_robust": ({"running_var", "score", "treatment", "outcome", "reference", "predictor"},
                         set(), EligibilityParams),
    "d5_dist_prob": ({"outcome", "reference", "visit", "event"}, set(), ProbabilityParams),
    "d5_reg_diag": ({"predictor", "outcome", "count", "group", "series"}, {"group", "series"}, CountFitParams),
    "d5_group_est": ({"unit_id", "outcome", "paired_measurement", "reference"}, {"unit_id"}, Spec),
    "d5_unc_curves": ({"series", "predictor", "outcome", "group", "reference"}, {"series", "group"}, ExceedanceParams),
    "uncertainty": ({"outcome", "predictor", "group"}, {"group"}, UncertaintyParams),
    "structural": ({"time", "predictor", "outcome", "event"}, set(), StructuralParams),
    "profiles": ({"unit_id", "feature"}, {"unit_id"}, Spec),
    "dose_response": ({"outcome", "predictor", "group", "covariate"}, {"group"}, DoseParams),
}


class MetaParams(Spec):
    unit: str = ""


class OncologyParams(ValueParams):
    uln: FiniteFloat = Field(strict=True, gt=0)
    thresholds: list[FiniteFloat] = Field(min_length=2)

    @model_validator(mode="after")
    def probabilities(self):
        if not all(0 < p < 1 for p in self.thresholds) or self.thresholds != sorted(set(self.thresholds)):
            raise ValueError("Decision thresholds must increase strictly within (0, 1)")
        return self


class OmicsParams(Spec):
    pseudocount: FiniteFloat = Field(strict=True, gt=0)
    fdr: FiniteFloat = Field(strict=True, gt=0, lt=1)
    top_n: int = Field(strict=True, gt=0)


class OutbreakParams(Spec):
    serial_interval: list[FiniteFloat] = Field(min_length=1)
    window: int = Field(strict=True, gt=0)
    prior_shape: FiniteFloat = Field(strict=True, gt=0)
    prior_rate: FiniteFloat = Field(strict=True, gt=0)

    @model_validator(mode="after")
    def lag_distribution(self):
        from math import isclose

        if min(self.serial_interval) < 0 or not isclose(sum(self.serial_interval), 1.0):
            raise ValueError("Serial interval needs probabilities summing to one from lag one")
        return self


BIOMED_DESIGNS = {
    "clinical_meta": ({"unit_id", "outcome", "se", "count", "event_count"}, {"unit_id"}, MetaParams),
    "oncology": ({"unit_id", "outcome", "score", "event", "reference", "post"}, {"unit_id"}, OncologyParams),
    "omics": ({"gene", "series", "group", "predictor", "outcome"}, {"gene", "series", "group"}, OmicsParams),
    "assay": ({"series", "count", "group", "predictor", "outcome"}, {"series", "group"}, DoseParams),
    "outbreak": ({"time", "outcome"}, set(), OutbreakParams),
}


class AttentionParams(Spec):
    layer: str = Field(min_length=1)
    head: str = Field(min_length=1)


class TreeParams(Spec):
    max_depth: int = Field(strict=True, ge=1, le=3)  # SPC-179 allows four levels including the root


class AcceptanceParams(Spec):
    n: int = Field(strict=True, gt=0)
    c: int = Field(strict=True, ge=0)
    aql: FiniteFloat = Field(strict=True, ge=0, le=1)
    ltpd: FiniteFloat = Field(strict=True, ge=0, le=1)
    voltage: FiniteFloat = Field(strict=True, gt=0)
    frequency: FiniteFloat = Field(strict=True, gt=0)


class SignalParams(Spec):
    run: str = Field(min_length=1)
    golden: str = Field(min_length=1)
    step_start: FiniteFloat = Field(strict=True)
    step_end: FiniteFloat = Field(strict=True)
    tolerance: FiniteFloat = Field(strict=True, gt=0)
    epsilon: FiniteFloat = Field(strict=True, gt=0)


ENGINEERING_DESIGNS = {
    "d6_sig_spectrum": ({"visit", "outcome", "reference"}, set(), SpectrumStudy),
    "d6_sig_eye": ({"visit", "outcome"}, set(), EyeStudy),
    "d6_sig_pattern": ({"predictor", "outcome", "visit", "score", "reference"}, set(), MatchStudy),
    "d6_sig_flow": ({"predictor", "reference", "outcome"}, set(), Spec),
    "d6_sig_sweep": ({"series", "visit", "outcome", "predictor", "reference"}, {"series"}, WindStudy),
    "d6_ctrl_loop": ({"outcome"}, set(), TransferStudy),
    "d6_ctrl_transient": ({"outcome"}, set(), TransferStudy),
    "ml_training": ({"count", "reference", "score", "series", "group", "outcome"},
                    {"series", "group"}, AttentionParams),
    "ml_diagnostics": ({"feature", "outcome", "group", "series", "subgroup"},
                       {"group", "series", "subgroup"}, TreeParams),
    "quality_acceptance": ({"unit_id", "series", "group", "outcome", "paired_measurement", "event",
                            "predictor", "reference", "score"}, {"unit_id", "series", "group"}, AcceptanceParams),
    "signal": ({"time", "series", "outcome", "paired_measurement", "predictor", "score", "reference", "post"},
               {"series"}, SignalParams),
    "reliability_stress": ({"outcome", "reference", "predictor", "duration", "event"}, set(), ValueParams),
}
STUDY_DESIGNS = {**FINANCE_DESIGNS, **OPERATIONS_DESIGNS, **INFERENCE_DESIGNS, **BIOMED_DESIGNS,
                 **ENGINEERING_DESIGNS}


ModelDesign = Literal["poisson", "negative_binomial", "gamma", "forest_regression", "boosting_regression",
                      "forest_classification", "boosting_classification", "regression_evaluation"]
CausalDesign = Literal["bayesian_ab", "did", "staggered_did", "rd", "ipw", "aipw", "uplift"]
LlmMode = Literal["auto", "claude", "codex", "agy", "replay", "none"]        # auto: the first command line tool there is


class Target(Spec):
    """A reference value for a measure: a goal, a spec limit, a baseline or a budget."""

    measure: str
    kind: TargetKind
    value: FiniteFloat


class PairedSpec(Spec):
    """Two readings of the same unit held in two columns. The difference is always after - before."""

    id: str = Field(default="", pattern=r"^[\w-]+$")      # names the pair in run and fact ids
    before: str = Field(min_length=1)
    after: str = Field(min_length=1)
    label: str = ""                                       # shown instead of the `after` column name
    purpose: Literal["change", "agreement"] = "change"    # did it move, or do two methods agree

    @model_validator(mode="before")
    @classmethod
    def _name(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("id"):
            suffix = "_agreement" if data.get("purpose") == "agreement" else ""
            name = re.sub(r"\W+", "_", f"{data.get('after')}_vs_{data.get('before')}").strip("_")
            return {**data, "id": name + suffix}
        return data

    @model_validator(mode="after")
    def _two_columns(self) -> "PairedSpec":
        if self.before == self.after:
            raise ValueError(f"pair {self.id}: before and after are the same column ({self.before})")
        return self

    @property
    def name(self) -> str:
        """The pair as a reader says it."""
        return self.label.strip() or self.after.replace("_", " ")


class AgendaItem(Spec):
    """A sub-question the person wants answered, in their own words."""

    ask: str = Field(min_length=1)
    intent: str | None = None                             # a question type (W1 to W5) or a message intent
    measures: list[str] = Field(default_factory=list)     # columns or pair ids that may answer it; empty = any
    decides: str = ""                                     # the decision the answer separates

    @model_validator(mode="after")
    def _check_words(self) -> "AgendaItem":
        if not self.ask.strip():
            raise ValueError("an agenda item needs the question in ask")
        known = (*(f"W{n}" for n in range(1, 6)), *INTENTS)
        if self.intent is not None and self.intent not in known:
            raise ValueError(f"agenda intent {self.intent!r} is not one of {', '.join(known)}")
        return self


class RunInputs(Spec):
    question: str = Field(min_length=1)
    data_path: Path
    out_dir: Path

    language: str = "en"                    # user decision, 2026-12-19: default is English
    audience: Audience = "practitioner"     # engine default
    purpose: Purpose = "present"            # engine default

    # Things data alone cannot tell. None = not given; the engine then assumes the
    # cautious reading and writes that assumption into the deck.
    row_meaning: str | None = None
    randomized: bool | None = None
    units_repeat_across_groups: bool | None = None      # the same unit is measured under several groups: rows are not independent
    causal_design: CausalDesign | None = None
    treatment_time: int | None = Field(default=None, strict=True)
    cutoff: FiniteFloat | None = Field(default=None, strict=True)
    bandwidth: FiniteFloat | None = Field(default=None, gt=0, strict=True)
    prior_alpha: FiniteFloat | None = Field(default=None, gt=0, strict=True)
    prior_beta: FiniteFloat | None = Field(default=None, gt=0, strict=True)
    # Cumulative sample sizes through the final look, fixed allocation, two-sided O'Brien-Fleming.
    planned_looks: list[PositiveInt] | None = Field(default=None, min_length=2)
    column_roles: dict[str, ColumnRole] = Field(default_factory=dict)
    table_roles: dict[TableRole, str] = Field(default_factory=dict)  # role -> source column
    labels: dict[str, str] = Field(default_factory=dict)   # column -> what a reader calls it, e.g. "Leak rate (kPa/min)"
    domain_design: DomainDesign | None = None
    domain_params: dict[str, Any] = Field(default_factory=dict)
    model_design: ModelDesign | None = None
    detailed_explanations: bool = Field(default=False, strict=True)
    regularization: Literal["ridge", "lasso"] | None = None
    reference_period: str | None = Field(default=None, min_length=1, coerce_numbers_to_str=True)
    targets: list[Target] = Field(default_factory=list)
    lower_is_better: list[str] = Field(default_factory=list)   # measures where a lower value is the good direction (costs, defects)

    # Several before/after comparisons in one run, corrected together.
    pairs: list[PairedSpec] = Field(default_factory=list)
    pair_correction: Literal["holm", "fdr_bh", "none"] = "holm"
    # Grades from the lowest (worst) to the highest (best), for the state_from and state_to columns.
    state_order: list[str] = Field(default_factory=list)
    # The person's own sub-questions, in the order they should be answered.
    agenda: list[AgendaItem] = Field(default_factory=list)
    agenda_mode: Literal["replace", "extend"] = "replace"

    reference_text_path: Path | None = None   # text a diagram may be drawn from
    boundary_path: Path | None = None         # map boundaries; map charts need this
    requested_charts: list[str] = Field(default_factory=list)  # chart registry ids asked for by name

    # Language model connection.
    llm: LlmMode = "auto"
    replay_dir: Path | None = None            # recorded model answers to replay
    question_spec_path: Path | None = None    # a ready question spec; skips the model call

    @property
    def has_transition(self) -> bool:
        """General state transition analysis: both states are named outside a domain design."""
        return not self.domain_design and {"state_from", "state_to"} <= set(self.column_roles.values())

    @property
    def keep_replicates(self) -> bool:
        """Identical rows are separate observations: replicates, pairs or moves, not copies of one record."""
        return bool(self.domain_design or self.pairs or self.has_transition)

    @model_validator(mode="after")
    def _check_table(self) -> "RunInputs":
        roles = self.table_roles
        if len(set(roles.values())) != len(roles) or any(not c.strip() for c in roles.values()):
            raise ValueError("table_roles needs distinct, nonempty columns")
        for pair in ({"latitude", "longitude"}, {"tile_x", "tile_y"}, {"grid_row", "grid_column"},
                     {"lower", "upper"}, {"source", "target"}, {"level", "level2"}):
            if pair.intersection(roles) and not pair.issubset(roles):
                raise ValueError(f"table_roles needs {sorted(pair)} together")
        # Numbered fields follow the wide-form convention in archetypes.yaml.
        for base, maximum in (("stage", 4), ("value", 8)):
            previous = base
            for number in range(2, maximum + 1):
                key = f"{base}{number}"
                if key in roles and previous not in roles:
                    raise ValueError(f"{key} requires {previous}")
                previous = key
        if {"stage", "stage_order", "stage2"} & roles.keys() and (
                "stage" not in roles or ("stage_order" in roles) == ("stage2" in roles)):
            raise ValueError("table_roles needs stage with either stage_order or stage2")
        if "level3" in roles and "level2" not in roles:
            raise ValueError("level3 requires level2")
        return self

    @model_validator(mode="after")
    def _check_domain_design(self) -> "RunInputs":
        design = self.domain_design
        roles = list(self.column_roles.values())
        if design in ("spatial", "d6_geo_territory") and not self.boundary_path:
            raise ValueError(f"{design} requires boundary_path")
        if design in STUDY_DESIGNS:
            from ..analysis.registry import load_method_registry

            _, _, schema = STUDY_DESIGNS[design]
            section = ("finance" if design in FINANCE_DESIGNS else
                       "operations" if design in OPERATIONS_DESIGNS else
                       "biomed" if design in BIOMED_DESIGNS else
                       "engineering" if design in ENGINEERING_DESIGNS else "inference")
            defaults = load_method_registry().limits.get(f"{section}.{design}")
            validated = schema.model_validate({**defaults, **self.domain_params})
            self.domain_params.update(validated.model_dump())
        elif self.domain_params:
            raise ValueError("domain_params requires a matching domain_design")
        if not design:
            transition = {"state_from", "state_to", "count"} if self.has_transition else set()
            if set(get_args(DomainRole)).intersection(roles) - transition:
                raise ValueError("domain roles require a matching domain_design"
                                 " (state_from and state_to also work together without one)")
            if {"visit", "factor", "part", "appraiser"}.intersection(roles):
                raise ValueError("visit, factor, part and appraiser require a matching domain_design")
            return self
        if self.model_design or self.causal_design or self.regularization or self.table_roles:
            raise ValueError("domain_design needs its own analysis and column roles")
        legacy = {
            "repeated": ({"unit_id", "visit", "outcome"}, {"group"}),
            "mixed": ({"unit_id", "visit", "outcome"}, {"group", "covariate"}),
            "cluster": ({"feature"}, set()),
            "embedding": ({"feature"}, {"group"}),
            "gage": ({"part", "appraiser", "reference", "outcome"}, set()),
            "doe": ({"factor", "outcome"}, set()),
        }
        if design in legacy:
            required, optional = legacy[design]
            roles = ["visit" if role == "time" else role for role in roles]
        else:
            required, optional = STUDY_DESIGNS[design][0], set()
        if missing := required - set(roles):
            raise ValueError(f"{design} requires column roles {sorted(missing)}")
        if extra := set(roles) - required - optional:
            raise ValueError(f"{design} does not accept roles {sorted(extra)}")
        for role in set(roles) - {"feature", "covariate", "factor"}:
            if roles.count(role) != 1:
                raise ValueError(f"{design} needs exactly one {role} column")
        if design == "d5_ml_inspection" and roles.count("feature") != 2:
            raise ValueError("The decision boundary needs exactly two feature columns")
        for role in required & {"feature", "factor"}:
            if roles.count(role) < 2:
                raise ValueError(f"{design} needs at least two {role} columns")
        return self

    @field_validator("state_order", mode="before")
    @classmethod
    def _grades_as_text(cls, value: Any) -> Any:
        """Grades written as whole numbers in a .yaml file are labels, like the same grades in the data."""
        if isinstance(value, list):
            return [str(v) if isinstance(v, int) and not isinstance(v, bool) else v for v in value]
        return value

    @model_validator(mode="after")
    def _check_transition(self) -> "RunInputs":
        if self.state_order:
            if not self.has_transition:
                raise ValueError("state_order needs state_from and state_to columns and no domain_design")
            if len(self.state_order) < 2 or len(set(self.state_order)) != len(self.state_order):
                raise ValueError("state_order needs at least two different states, lowest first")
        if self.has_transition:
            roles = list(self.column_roles.values())
            for role in ("state_from", "state_to", "count", "weight"):
                if roles.count(role) > 1:
                    raise ValueError(f"give {role} to exactly one column")
            if self.model_design or self.causal_design or self.table_roles:
                raise ValueError("state_from and state_to cannot be combined with "
                                 "model_design, causal_design or table_roles")
        return self

    @model_validator(mode="after")
    def _check_pairs(self) -> "RunInputs":
        if not self.pairs:
            return self
        if self.domain_design or self.model_design or self.causal_design or self.table_roles:
            raise ValueError("pairs cannot be combined with domain_design, model_design, causal_design or table_roles")
        if "paired_measurement" in self.column_roles.values():
            raise ValueError("give the comparison either as pairs or with the paired_measurement role, not both")
        ids = [pair.id for pair in self.pairs]
        if repeated := sorted({name for name in ids if ids.count(name) > 1}):
            raise ValueError(f"pair ids must differ (repeated: {', '.join(repeated)})")
        seen = [(pair.before, pair.after, pair.purpose) for pair in self.pairs]
        if len(set(seen)) != len(seen):
            raise ValueError("the same before, after and purpose is given in more than one pair")
        return self

    @model_validator(mode="after")
    def _check_prediction_design(self) -> "RunInputs":
        roles = list(self.column_roles.values())
        design = self.model_design
        if ("predicted_value" in roles) != (design == "regression_evaluation"):
            raise ValueError("predicted_value requires regression_evaluation and vice versa")
        if "exposure" in roles and design not in ("poisson", "negative_binomial"):
            raise ValueError("exposure requires a count GLM")
        if self.detailed_explanations and (not design or not design.startswith(("forest_", "boosting_"))):
            raise ValueError("detailed_explanations requires a tree ensemble")
        if design:
            if self.causal_design or self.regularization:
                raise ValueError("supply one model design per outcome")
            if roles.count("outcome") != 1:
                raise ValueError("model_design needs exactly one outcome")
            if design == "regression_evaluation":
                if roles.count("predicted_value") != 1 or "predictor" in roles:
                    raise ValueError("supply one predicted_value and no predictors for regression_evaluation")
            elif "predictor" not in roles:
                raise ValueError("model_design needs explicit predictor columns")
        return self

    @model_validator(mode="after")
    def _check_model_inputs(self) -> "RunInputs":
        roles = set(self.column_roles.values())
        if list(self.column_roles.values()).count("feature") == 1:
            raise ValueError("PCA needs at least two feature columns")
        if self.regularization and not roles.intersection({"predictor", "covariate"}):
            raise ValueError("regularization needs predictor or covariate columns")
        history = {"train_size", "train_score", "validation_score"}
        if roles & history and not history <= roles:
            raise ValueError("training history needs train_size, train_score and validation_score")
        if ("monitor_period" in roles) != (self.reference_period is not None):
            raise ValueError("monitor_period and reference_period must be supplied together")
        if "monitor_value" in roles and "monitor_period" not in roles:
            raise ValueError("monitor_value needs monitor_period")
        if "monitor_period" in roles and not roles & {"monitor_value", "predicted_score"}:
            raise ValueError("monitor_period needs monitor_value or predicted_score")
        costs = {"false_positive_cost", "false_negative_cost"}
        supplied = set()
        for target in self.targets:
            if target.kind not in costs | {"threshold"}:
                continue
            if self.column_roles.get(target.measure) != "predicted_score":
                raise ValueError(f"{target.kind} must be set on the predicted_score column")
            if target.kind in supplied or (target.kind in costs and target.value <= 0):
                raise ValueError("supply each classifier target once and use positive error costs")
            supplied.add(target.kind)
        if supplied & costs and not costs <= supplied:
            raise ValueError("supply false_positive_cost and false_negative_cost together")
        if "true_label" in roles or supplied or ("predicted_score" in roles and "monitor_period" not in roles):
            if not {"predicted_score", "true_label"} <= roles or not supplied:
                raise ValueError("classification needs predicted_score, true_label and a threshold or error costs")
        return self

    @model_validator(mode="after")
    def _check_causal_design(self) -> "RunInputs":
        design = self.causal_design
        roles = list(self.column_roles.values())
        expected = {
            "bayesian_ab": {"treatment"},
            "did": {"treatment", "period"},
            "staggered_did": {"treatment", "period", "cohort_time"},
            "rd": {"running_var"},
            "ipw": {"treatment", "covariate"},
            "aipw": {"treatment", "covariate"},
            "uplift": {"treatment", "covariate"},
        }
        causal_roles = {"treatment", "period", "cohort_time", "running_var"}
        extra = causal_roles.intersection(roles) - expected.get(design, set())
        if self.domain_design in STUDY_DESIGNS:
            extra -= STUDY_DESIGNS[self.domain_design][0]
        if extra:
            raise ValueError(f"roles {sorted(extra)} need a matching causal_design")
        if (self.treatment_time is not None) != (design == "did"):
            raise ValueError("treatment_time is required only for causal_design did")
        if (self.cutoff is not None) != (design == "rd") or (self.bandwidth is not None) != (design == "rd"):
            raise ValueError("cutoff and positive bandwidth are required only for causal_design rd")
        if design != "bayesian_ab" and (self.prior_alpha is not None or self.prior_beta is not None):
            raise ValueError("prior_alpha and prior_beta apply only to causal_design bayesian_ab")
        if design is None:
            return self
        missing = (expected[design] | {"outcome"}) - set(roles)
        if missing:
            raise ValueError(f"causal_design {design} requires column roles {sorted(missing)}")
        for role in causal_roles:
            if roles.count(role) > 1:
                raise ValueError(f"give {role} to exactly one column")
        if design == "bayesian_ab" and self.randomized is not True:
            raise ValueError("bayesian_ab requires randomized assignment")
        return self

    @model_validator(mode="after")
    def _check_design(self) -> "RunInputs":
        roles = set(self.column_roles.values())
        if "paired_measurement" in roles:
            if sum(r in ("outcome", "normality") for r in self.column_roles.values()) != 1:
                raise ValueError("paired_measurement needs exactly one outcome or normality column")
        planning = {"planned_effect", "planned_sd", "target_power"}
        designs: dict[str, set[str]] = {}
        for target in self.targets:
            if target.kind not in planning | {"equivalence_margin", "agreement_limit"}:
                continue
            kinds = designs.setdefault(target.measure, set())
            if target.kind in kinds or target.value <= 0:
                raise ValueError(f"{target.measure} needs one positive {target.kind}")
            kinds.add(target.kind)
            if target.kind == "target_power" and target.value >= 1:
                raise ValueError("target_power must be below 1")
            if target.kind == "equivalence_margin" and "group" not in roles:
                raise ValueError("equivalence_margin needs a group column")
            if (target.kind == "agreement_limit" and "paired_measurement" not in roles
                    and not any(p.purpose == "agreement" and p.after == target.measure for p in self.pairs)):
                raise ValueError("agreement_limit needs a paired_measurement column or an agreement pair")
        for field, kinds in designs.items():
            if kinds & planning and not {"planned_effect", "planned_sd"} <= kinds:
                raise ValueError(f"{field} needs planned_effect and planned_sd together")
        if self.planned_looks is not None:
            if not self.randomized or not {"group", "interim_look"} <= roles:
                raise ValueError("planned_looks needs random assignment and group and interim_look roles")
            if any(a >= b for a, b in zip(self.planned_looks, self.planned_looks[1:])):
                raise ValueError("planned_looks must be strictly increasing cumulative sample sizes")
        elif "interim_look" in roles:
            raise ValueError("interim_look requires planned_looks")
        repairs = {"system_id", "event_time", "end_of_observation"}
        if roles & repairs and not repairs <= roles:
            raise ValueError("repair histories need system_id, event_time and end_of_observation")
        return self

    @model_validator(mode="after")
    def _check_paths(self) -> "RunInputs":
        if self.data_path.suffix.lower() not in (".csv", ".xlsx"):
            raise ValueError(f"data_path must be a .csv or .xlsx file, got {self.data_path.name!r}")
        if self.llm == "replay" and self.replay_dir is None:
            raise ValueError("llm='replay' needs replay_dir")
        if self.llm == "none" and self.question_spec_path is None:
            raise ValueError("llm='none' needs question_spec_path (a ready question spec)")
        return self
