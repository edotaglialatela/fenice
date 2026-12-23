"""Analysis tools for quantitative inspection of solver results."""
from __future__ import annotations

from gui.modules import ModuleSpec, Port


def _make(project):
    from gui.analysis import AnalysisPanel

    panel = AnalysisPanel()
    project.started.connect(panel.wait_for_results)
    project.results_changed.connect(panel.open_path)
    project.state_changed.connect(lambda _state: panel.bars.set_busy(project.running))
    panel.bars.set_busy(project.running)
    if project.results_dir is not None:
        panel.open_path(str(project.results_dir))
    return panel


MODULE = ModuleSpec(
    "analysis", "Analysis Tools", _make, order=50, requires=("PyQt6", "matplotlib", "numpy"),
    inputs=(Port("results", "results"),),
    summary="Profiles, spectra, error bars",
    description="Field statistics and profiles, monitor spectra, error bars on the loads, POD/DMD modes and Sobol sensitivity intervals.",
)
