"""Stage 3: analysis. Method selection, method runs, premise diagnostics, fact ledger."""

from .engine import FACTS_COLUMNS, AnalysisOutput, AnalysisResult, DiagnosticOutcome, ledger_table, run_analysis
from .registry import MethodRegistry, load_method_registry

__all__ = [
    "FACTS_COLUMNS", "AnalysisOutput", "AnalysisResult", "DiagnosticOutcome", "MethodRegistry",
    "ledger_table", "load_method_registry", "run_analysis",
]
