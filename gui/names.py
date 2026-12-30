"""Readable names for the values of the solver, and a combo box that shows them."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox

_NAMES = {
    # colour maps
    "viridis": "Viridis", "turbo": "Turbo", "coolwarm": "Cool-warm", "magma": "Magma", "gray": "Gray", "Spectral_r": "Spectral (blue to red)",
    # settings
    "none": "None", "sst": "k-omega SST", "smagorinsky": "Smagorinsky", "wale": "WALE", "dmm1": "Dynamic mixed (DMM-1, experimental)", "resolved": "Resolved", "equilibrium": "Equilibrium",
    "cpu": "Processor", "gpu": "Graphics card", "mixed": "Mixed (fast)", "double": "Double", "binary": "Binary", "ascii": "Text",
    "linear": "Linear", "quadratic": "Quadratic", "midpoint": "Midpoint", "fourth": "Fourth order",
    # fields of a snapshot
    "Temperature_nondim": "Temperature", "|Velocity|": "Speed", "Velocity_x": "Velocity x", "Velocity_y": "Velocity y",
    "Velocity_z": "Velocity z", "AMR_Level": "Refinement level", "MPI_Rank": "MPI rank",
    "EddyViscosityRatio": "Eddy viscosity / viscosity", "TurbulentKineticEnergy": "Turbulent kinetic energy", "SpecificDissipationRate": "Specific dissipation rate",
    "SkinFrictionCoefficient": "Skin friction coefficient", "WallShear": "Wall shear", "FrictionVelocity": "Friction velocity", "MatchingYPlus": "y+ of the wall law",
    # columns of a monitor file
    "mass": "Mass", "kinetic_energy": "Kinetic energy", "total_energy": "Total energy", "res_rho": "Density residual",
    "res_mom": "Momentum residual", "res_E": "Energy residual", "leaves": "Leaves",
    # starter templates
    "template:body_in_flow": "Template: body in a stream", "template:box_3d": "Template: 3-D box", "template:channel": "Template: channel",
    "template:periodic_box": "Template: periodic box", "template:shock_tube": "Template: shock tube",
}
RENAMED_CASES = {"cd_nozzle": "Converging-Diverging Nozzle"}   # names in saved workbench projects


def display_name(value: str) -> str:
    """The text shown for a value of the solver; a value without a readable name is shown as it is."""
    return _NAMES.get(value, value)


class NamedCombo(QComboBox):
    """A combo box that shows readable names. For the code its text is the solver's value: `currentText`, `setCurrentText`, `findText`
    and `values` never see the name on show (the text a signal carries is the name: read `currentText` in the slot)."""

    def addItem(self, value: str) -> None:
        super().addItem(display_name(value), value)

    def addItems(self, values) -> None:
        for value in values:
            self.addItem(value)

    def values(self) -> list[str]:
        return [self.itemData(i) for i in range(self.count())]

    def currentText(self) -> str:
        return self.currentData() or ""

    def findText(self, value: str, flags=Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchCaseSensitive) -> int:
        return self.findData(value, Qt.ItemDataRole.UserRole, flags)

    def setCurrentText(self, value: str) -> None:
        if (i := self.findText(value)) >= 0:
            self.setCurrentIndex(i)
