import json
import math
from pathlib import Path

import numba
import numpy as np

COMMON_RELAXATION_MAX_STEPS = 1000000
COMMON_RELAXATION_B = 2.636
COMMON_RELAXATION_DISPLACEMENT_TOLERANCE = 1e-8
CORRECTION_DENOMINATORS_FILE = Path(__file__).with_name(
    "network_correction_denominators.json"
)
# Matches threads_per_block of the GPU reductions (same summation order).
_REDUCTION_WIDTH = 256


def common_relaxation_kwargs(N):
    return {
        "max_steps": COMMON_RELAXATION_MAX_STEPS,
        "b": COMMON_RELAXATION_B,
        "N": N,
        "displacement_tolerance": COMMON_RELAXATION_DISPLACEMENT_TOLERANCE,
    }


def get_correction_denominator(functionality, chain_length):
    try:
        f = int(functionality)
        N = int(chain_length)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("functionality and chain_length must be integers.") from error
    if f != functionality or N != chain_length:
        raise ValueError("functionality and chain_length must be integers.")

    with CORRECTION_DENOMINATORS_FILE.open(encoding="utf-8") as denominator_file:
        correction_denominators = json.load(denominator_file)
    try:
        denominator = float(correction_denominators[str(f)][str(N)])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Missing or invalid correction denominator for f={f}, N={N} in "
            f"{CORRECTION_DENOMINATORS_FILE}."
        ) from error
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(
            f"Correction denominator for f={f}, N={N} must be finite and positive."
        )
    return denominator


# error_model="numpy": division by zero gives inf (as on the GPU), no exception.
@numba.njit(error_model="numpy")
def BB(normalized_extension, b=COMMON_RELAXATION_B):
    if normalized_extension < 0.843951:
        inverse_langevin = (
            1.31446 * math.tan(1.58986 * normalized_extension)
            + 0.91209 * normalized_extension
        )
    else:
        inverse_langevin = 1.0 / (1.0 - normalized_extension)
    return (1 / b) * inverse_langevin


@numba.njit(error_model="numpy")
def _particle_residuals(positions, connections, box, N, b, residuals):
    """GPU force-residual kernel followed by the aggregation kernel."""
    residuals[:] = 0.0
    for row in range(connections.shape[0]):
        source = connections[row, 0]
        if source < 0 or source >= positions.shape[0]:
            continue

        pos0 = positions[source, 0]
        pos1 = positions[source, 1]
        pos2 = positions[source, 2]
        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        neighbor_count = 0

        for column in range(1, connections.shape[1]):
            neighbor = connections[row, column]
            if neighbor >= 0 and neighbor < positions.shape[0]:
                delta0 = positions[neighbor, 0] - pos0
                delta1 = positions[neighbor, 1] - pos1
                delta2 = positions[neighbor, 2] - pos2
                delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
                delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
                delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
                distance = math.sqrt(delta0**2 + delta1**2 + delta2**2)
                force = BB(distance / (b * N), b)
                if distance > 0.0:
                    sum0 += force * delta0 / distance
                    sum1 += force * delta1 / distance
                    sum2 += force * delta2 / distance
                neighbor_count += int(source != neighbor)

        total_mass = neighbor_count + 1
        residuals[source, 0] += sum0 / total_mass
        residuals[source, 1] += sum1 / total_mass
        residuals[source, 2] += sum2 / total_mass


@numba.njit
def _tree_sum(values):
    shared = np.zeros(_REDUCTION_WIDTH)
    for thread in range(_REDUCTION_WIDTH):
        for index in range(thread, values.shape[0], _REDUCTION_WIDTH):
            shared[thread] += values[index]
    stride = _REDUCTION_WIDTH // 2
    while stride > 0:
        for thread in range(stride):
            shared[thread] += shared[thread + stride]
        stride //= 2
    return shared[0]


@numba.njit
def _norm_squared(vectors):
    values = np.empty(vectors.shape[0])
    for i in range(vectors.shape[0]):
        value0 = vectors[i, 0]
        value1 = vectors[i, 1]
        value2 = vectors[i, 2]
        if math.isfinite(value0) and math.isfinite(value1) and math.isfinite(value2):
            values[i] = value0**2 + value1**2 + value2**2
        else:
            values[i] = np.inf
    return _tree_sum(values)


@numba.njit
def _max_norm(vectors):
    result = 0.0
    for i in range(vectors.shape[0]):
        value0 = vectors[i, 0]
        value1 = vectors[i, 1]
        value2 = vectors[i, 2]
        if not (
            math.isfinite(value0) and math.isfinite(value1) and math.isfinite(value2)
        ):
            return np.inf
        result = max(result, math.sqrt(value0**2 + value1**2 + value2**2))
    return result


@numba.njit(error_model="numpy")
def _total_energy(positions, connections, box, N, b):
    energies = np.zeros(connections.shape[0])
    for row in range(connections.shape[0]):
        i = connections[row, 0]
        if i < 0 or i >= positions.shape[0]:
            continue
        sum_distance_squared = 0.0
        for k in range(1, connections.shape[1]):
            j = connections[row, k]
            if j > i and j < positions.shape[0]:
                delta0 = positions[j, 0] - positions[i, 0]
                delta1 = positions[j, 1] - positions[i, 1]
                delta2 = positions[j, 2] - positions[i, 2]
                delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
                delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
                delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
                sum_distance_squared += delta0**2 + delta1**2 + delta2**2
        energies[row] = 1.5 * sum_distance_squared / (N * b**2)
    return _tree_sum(energies)


@numba.njit
def _force_step(positions, residuals, box, step_size, new_positions):
    for particle in range(positions.shape[0]):
        for axis in range(3):
            value = positions[particle, axis] + step_size * residuals[particle, axis]
            value -= box[axis] * math.floor(value / box[axis])
            new_positions[particle, axis] = value


def func(
    positions,
    connections,
    box,
    max_steps=100000,
    b=2.636,
    N=None,
    displacement_tolerance=COMMON_RELAXATION_DISPLACEMENT_TOLERANCE,
    energy_output=None,
    force_tolerance=None,
):
    """Relax all particles simultaneously using their net BB force residual."""
    if connections.shape[0] == 0:
        return positions.copy()
    if N is None:
        raise ValueError("N must be specified for CPU relaxation.")
    if N <= 0 or b <= 0:
        raise ValueError("N and b must be positive for CPU relaxation.")
    if force_tolerance is None:
        force_tolerance = displacement_tolerance
    if not np.isfinite(force_tolerance) or force_tolerance < 0:
        raise ValueError("force_tolerance must be finite and non-negative.")

    positions = np.ascontiguousarray(positions).copy()
    connections = np.ascontiguousarray(connections)
    box = np.ascontiguousarray(box)
    next_positions = np.empty_like(positions)
    residuals = np.empty((positions.shape[0], 3), dtype=np.float64)

    step = 0
    stalled_iterations = 0
    stall_limit = 100
    stalled = False
    step_size = 0.95
    current_energy = _total_energy(positions, connections, box, N, b)

    while step < max_steps:
        _particle_residuals(positions, connections, box, N, b, residuals)
        norm_squared = _norm_squared(residuals)
        if not np.isfinite(norm_squared):
            stalled = True
            break
        current_objective = 0.5 * norm_squared
        total_force_residual = math.sqrt(2.0 * current_objective)
        if total_force_residual <= force_tolerance:
            break

        accepted = False
        trial_step = step_size
        while trial_step > np.finfo(np.float64).eps:
            # As on the GPU, residuals is overwritten by each trial.
            _force_step(positions, residuals, box, trial_step, next_positions)
            _particle_residuals(next_positions, connections, box, N, b, residuals)
            candidate_norm_squared = _norm_squared(residuals)
            if not np.isfinite(candidate_norm_squared):
                trial_step *= 0.5
                continue
            candidate_objective = 0.5 * candidate_norm_squared
            if candidate_objective < current_objective:
                accepted = True
                break
            trial_step *= 0.5

        if not accepted:
            stalled_iterations += 1
            if stalled_iterations >= stall_limit:
                stalled = True
                break
            step_size = 1e-3
            continue

        current_energy = _total_energy(next_positions, connections, box, N, b)
        positions, next_positions = next_positions, positions
        total_force_residual = math.sqrt(2.0 * candidate_objective)
        step_size = min(0.95, trial_step * 1.5)
        stalled_iterations = 0
        if energy_output is not None:
            energy_output[step] = current_energy
        step += 1
        if total_force_residual <= force_tolerance:
            break

    _particle_residuals(positions, connections, box, N, b, residuals)
    norm_squared = _norm_squared(residuals)
    if np.isfinite(norm_squared):
        total_force_residual = math.sqrt(norm_squared)
    max_force_residual = _max_norm(residuals)

    accumulated_squared_displacements = 2.0 * N * b**2 * current_energy / 3.0
    stall_message = " (stalled after small-step retries)" if stalled else ""
    print(
        f"Equilibration finished in {step} steps with "
        f"total normalized force residual={total_force_residual:.3e}, "
        f"max per-particle residual={max_force_residual:.3e}, "
        f"final energy={current_energy:.0f}, "
        "and accumulated squared displacements="
        f"{accumulated_squared_displacements:.8e}"
        f"{stall_message}"
    )
    return positions


def _build_particle_row_indices(connections, n_particles):
    sources = connections[:, 0]
    ids = np.arange(n_particles)
    first_row = np.searchsorted(sources, ids, side="left").astype(np.int32)
    last_row  = np.searchsorted(sources, ids, side="right").astype(np.int32)
    return first_row, last_row   # absent particles: first == last


@numba.njit
def _analytical_step_fixed(
    positions,
    connections,
    box,
    new_positions,
    particle_displacements,
    particle_first_row,
    particle_last_row,
):
    """One Jacobi update per particle, summing all neighbor deltas."""
    for particle in range(positions.shape[0]):
        first = particle_first_row[particle]
        last = particle_last_row[particle]

        if first == last:
            # Isolated particle: no bonds, stays put
            new_positions[particle, 0] = positions[particle, 0]
            new_positions[particle, 1] = positions[particle, 1]
            new_positions[particle, 2] = positions[particle, 2]
            particle_displacements[particle] = 0.0
            continue

        pos0 = positions[particle, 0]
        pos1 = positions[particle, 1]
        pos2 = positions[particle, 2]
        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        neighbor_count = 0

        for row in range(first, last):
            for column in range(1, connections.shape[1]):
                neighbor = connections[row, column]
                if neighbor >= 0 and neighbor < positions.shape[0]:
                    delta0 = positions[neighbor, 0] - pos0
                    delta1 = positions[neighbor, 1] - pos1
                    delta2 = positions[neighbor, 2] - pos2
                    delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
                    delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
                    delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
                    sum0 += delta0
                    sum1 += delta1
                    sum2 += delta2
                    neighbor_count += int(particle != neighbor)

        total_mass = neighbor_count + 1
        new0 = pos0 + sum0 / total_mass
        new1 = pos1 + sum1 / total_mass
        new2 = pos2 + sum2 / total_mass
        new0 -= box[0] * math.floor(new0 / box[0])
        new1 -= box[1] * math.floor(new1 / box[1])
        new2 -= box[2] * math.floor(new2 / box[2])
        new_positions[particle, 0] = new0
        new_positions[particle, 1] = new1
        new_positions[particle, 2] = new2
        move0 = new0 - pos0
        move1 = new1 - pos1
        move2 = new2 - pos2
        move0 -= box[0] * math.floor(move0 / box[0] + 0.5)
        move1 -= box[1] * math.floor(move1 / box[1] + 0.5)
        move2 -= box[2] * math.floor(move2 / box[2] + 0.5)
        particle_displacements[particle] = math.sqrt(
            move0**2 + move1**2 + move2**2
        )


def func_analytical(
    positions,
    connections,
    box,
    max_steps=100000,
    b=2.636,
    N=None,
    energy_output=None,
    displacement_tolerance=COMMON_RELAXATION_DISPLACEMENT_TOLERANCE,
):
    """Relax locally; stop when maximum per-particle movement converges."""
    if connections.shape[0] == 0:
        return positions.copy()
    if N is None:
        raise ValueError("N must be specified for CPU relaxation.")

    positions = np.ascontiguousarray(positions).copy()
    connections = np.ascontiguousarray(connections)
    box = np.ascontiguousarray(box)

    # Ensure connections sorted by source
    if not np.all(connections[:-1, 0] <= connections[1:, 0]):
        connections = connections[np.lexsort(
            (connections[:, 1], connections[:, 0])
        )]

    # Build per-particle row indices
    n_particles = positions.shape[0]
    first_row, last_row = _build_particle_row_indices(connections, n_particles)


    next_positions = np.empty_like(positions)
    particle_displacements = np.empty(n_particles, dtype=np.float64)

    step = 0
    current_energy = _total_energy(positions, connections, box, N, b)
    max_displacement = 0.0

    while step < max_steps:
        _analytical_step_fixed(
            positions,
            connections,
            box,
            next_positions,
            particle_displacements,
            first_row,
            last_row,
        )
        if np.all(np.isfinite(particle_displacements)):
            max_displacement = particle_displacements.max()
        else:
            max_displacement = np.inf
        current_energy = _total_energy(next_positions, connections, box, N, b)
        positions, next_positions = next_positions, positions
        if energy_output is not None:
            energy_output[step] = current_energy
        step += 1
        if max_displacement < displacement_tolerance:
            break

    print(
        f"Equilibration finished in {step} steps with "
        f"max displacement={max_displacement:.3e}, "
        f"and final energy={current_energy:.0f}"
    )
    return positions