"""Air for a run in SI units: from an altitude (or a pressure and a temperature), a speed and a length to the solver's parameters.

    from fenice import air
    T, p = air.standard_atmosphere(1000.0)                  # K, Pa
    f = air.flow(speed=30.0, temperature=T, pressure=p, length=0.1)
    f["mach"], f["reynolds"]; f["params"]                   # {"rho_in": ..., "p_out": ..., "u_in": ..., "mu": ..., ...}

The solver takes any consistent set of units. In SI its parameters are kg/m3, Pa, m/s, Pa s, m and s; its temperature is p / rho, that is
R T in J/kg (287.05 times the temperature in kelvin).
"""
import math

R = 287.05287        # gas constant of dry air [J/(kg K)]
GAMMA = 1.4
PRANDTL = 0.71
G0 = 9.80665         # standard gravity [m/s2]


def standard_atmosphere(altitude):
    """(temperature [K], pressure [Pa]) of the International Standard Atmosphere, from -2 to 20 km."""
    h = float(altitude)
    if not -2000.0 <= h <= 20000.0:
        raise ValueError("the altitude must lie between -2000 and 20000 m")
    lapse = 0.0065   # K/m up to 11 km, then constant temperature
    T = 288.15 - lapse * min(h, 11000.0)
    p = 101325.0 * (T / 288.15) ** (G0 / (R * lapse))
    return (T, p) if h <= 11000.0 else (T, p * math.exp(-G0 * (h - 11000.0) / (R * T)))


def viscosity(temperature):
    """Dynamic viscosity of air [Pa s] by Sutherland's law, in the constants of the standard atmosphere."""
    return 1.458e-6 * temperature ** 1.5 / (temperature + 110.4)


def flow(*, speed=None, mach=None, temperature, pressure, length):
    """The flow of air at a speed [m/s] or a Mach number past a body of the given length [m].

    Returns speed, mach, reynolds, density, sound_speed, viscosity, load (rho U^2 L / 2, what turns a load per metre of span into a
    coefficient), time (length / speed) and params, the solver's parameters."""
    if (speed is None) == (mach is None):
        raise ValueError("give a speed or a Mach number")
    for name, value in (("temperature", temperature), ("pressure", pressure), ("length", length), ("speed", mach if speed is None else speed)):
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"the {name} must be positive")
    c = math.sqrt(GAMMA * R * temperature)
    U = mach * c if speed is None else speed
    rho, mu = pressure / (R * temperature), viscosity(temperature)
    return {"speed": U, "mach": U / c, "reynolds": rho * U * length / mu, "density": rho, "sound_speed": c, "viscosity": mu,
            "load": 0.5 * rho * U * U * length, "time": length / U,
            "params": {"eos_type": "Ideal Gas", "gamma": GAMMA, "pr": PRANDTL, "rho_in": rho, "p_out": pressure, "u_in": U, "mu": mu,
                       "reynolds": 0.0}}


def remarks(f, length, cell):
    """What to know before running the flow `f` (of `flow`) on cells of the given size [m], as sentences; empty if nothing stands out."""
    out = []
    if f["mach"] < 0.1:
        out.append(f"Mach {f['mach']:.3f} is low: the time step follows the sound speed, so a body length takes about "
                   f"{0.3 / f['mach']:.0f} times the steps it takes at Mach 0.3.")
    layer = 5.0 * length / math.sqrt(f["reynolds"])   # laminar flat plate, at its end
    if cell and layer < 5.0 * cell:
        out.append(f"The boundary layer is not resolved: a laminar one is about {layer * 1e3:.3g} mm thick at the end of the body, and the "
                   f"finest cells are {cell * 1e3:.3g} mm. Friction and separation cannot be trusted.")
    if f["reynolds"] > 5e5:
        out.append("At this Reynolds number the boundary layer is turbulent in reality: without turbulence_model = sst the run computes a laminar one.")
    return out
