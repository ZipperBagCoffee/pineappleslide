"""Diagrams: when to draw one, what structure it has, whether it is grounded, where everything goes.

    registry    the 35 kinds, the selection table, the checklist, layout values (data in registry/diagrams/)
    decide      the three cases in which a deck gets a diagram
    propose     the language model proposes a structure from a reference text (no coordinates)
    structure   the structure a template implies is really there
    ground      every element against its evidence; claim status; counts and formulas
    layout      structure -> DiagramScene (templates.py places, scenecheck.py measures)
    build       build_diagram and plan_diagrams, the entry points

Drawing is not here: draw/diagram.py draws a DiagramScene from the xlsx sheets, inside the generated script.
"""

from .build import DiagramPlan, PlannedDiagram, build_diagram, plan_diagrams
from .decide import Decision, Decomposition, FlowStage, decide_count_flow, decide_driver_tree, decide_from_proposal
from .ground import GroundingError, GroundingReport, check_count_flow, check_driver_tree, ground, node_values
from .layout import LayoutError, check_limits, layout_diagram
from .measure import TextMeasurer
from .propose import Proposal, ProposalError, build_prompt, propose_structure
from .registry import load_catalog, load_checks, load_grounding, load_icons, load_layout, load_selection_table
from .scenecheck import SceneMetrics, measure_scene
from .structure import StructureError, read_structure

__all__ = [name for name in dir() if not name.startswith("_")]
