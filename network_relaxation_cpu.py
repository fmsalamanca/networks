import math

import numba
import numpy as np


@numba.njit
def BB(normalized_extension):
    if normalized_extension <= 0.0:
        return 1.0
    if normalized_extension >= 1.0:
        return 0.0

    if normalized_extension < 0.84136:
        inverse_langevin = (
            1.31446 * math.tan(1.58986 * normalized_extension)
            + 0.91209 * normalized_extension
        )
    else:
        inverse_langevin = 1.0 / (1.0 - normalized_extension)

    return min(1.0, 1.0 / inverse_langevin)


@numba.njit
def _compute_total_energy(positions, connections, box, N, b):
    total_energy = 0.0
    for row in range(connections.shape[0]):
        source = connections[row, 0]
        if source < 0 or source >= positions.shape[0]:
            continue

        sum_distance_squared = 0.0
        for column in range(1, connections.shape[1]):
            neighbor = connections[row, column]
            if neighbor <= source or neighbor >= positions.shape[0]:
                continue

            delta0 = positions[neighbor, 0] - positions[source, 0]
            delta1 = positions[neighbor, 1] - positions[source, 1]
            delta2 = positions[neighbor, 2] - positions[source, 2]
            delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
            delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
            delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
            sum_distance_squared += delta0**2 + delta1**2 + delta2**2

        total_energy += 1.5 * sum_distance_squared / (N * b**2)

    return total_energy


@numba.njit
def _relax_sweeps(
    positions,
    connections,
    box,
    max_steps,
    b,
    N,
    tolerance,
    energy_output,
):
    step = 0
    current_energy = _compute_total_energy(positions, connections, box, N, b)
    energy_diff = np.inf

    while step < max_steps:
        step_scale = 1.0
        backtracks = 0
        row_order = np.arange(connections.shape[0])
        np.random.shuffle(row_order)

        while True:
            new_positions = positions.copy()
            for row_slot in range(row_order.shape[0]):
                row = row_order[row_slot]
                source = connections[row, 0]
                sum_delta0 = 0.0
                sum_delta1 = 0.0
                sum_delta2 = 0.0
                moving_neighbor_count = 0

                for column in range(1, connections.shape[1]):
                    neighbor = connections[row, column]
                    if (
                        neighbor < 0
                        or neighbor >= positions.shape[0]
                        or neighbor == source
                    ):
                        continue

                    delta0 = positions[neighbor, 0] - positions[source, 0]
                    delta1 = positions[neighbor, 1] - positions[source, 1]
                    delta2 = positions[neighbor, 2] - positions[source, 2]
                    delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
                    delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
                    delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
                    distance = math.sqrt(delta0**2 + delta1**2 + delta2**2)
                    normalized_extension = distance / (b * N)
                    effective_damping = BB(normalized_extension) * step_scale
                    sum_delta0 += effective_damping * delta0
                    sum_delta1 += effective_damping * delta1
                    sum_delta2 += effective_damping * delta2
                    moving_neighbor_count += 1

                if moving_neighbor_count == 0:
                    continue

                candidate0 = (
                    positions[source, 0] + sum_delta0 / moving_neighbor_count
                )
                candidate1 = (
                    positions[source, 1] + sum_delta1 / moving_neighbor_count
                )
                candidate2 = (
                    positions[source, 2] + sum_delta2 / moving_neighbor_count
                )
                candidate0 -= box[0] * math.floor(candidate0 / box[0])
                candidate1 -= box[1] * math.floor(candidate1 / box[1])
                candidate2 -= box[2] * math.floor(candidate2 / box[2])
                new_positions[source, 0] = candidate0
                new_positions[source, 1] = candidate1
                new_positions[source, 2] = candidate2

            candidate_energy = _compute_total_energy(
                new_positions, connections, box, N, b
            )
            energy_diff = abs(current_energy - candidate_energy)
            if np.isfinite(candidate_energy) and candidate_energy <= current_energy:
                break
            if backtracks == 32:
                break
            step_scale *= 0.5
            backtracks += 1

        if not np.isfinite(candidate_energy) or candidate_energy > current_energy:
            break

        positions = new_positions
        current_energy = candidate_energy
        if step < energy_output.shape[0]:
            energy_output[step] = current_energy
        step += 1
        if energy_diff < tolerance:
            break

    return positions, step, energy_diff, current_energy


def func(
    positions,
    connections,
    box,
    max_steps=100000,
    b=2.636,
    N=None,
    tolerance=1e-8,
    energy_output=None,
):
    """Minimize network energy with damped, energy-checked crosslink sweeps."""
    if connections.shape[0] == 0:
        return positions.copy()
    if N is None:
        raise ValueError("N must be specified for CPU relaxation.")
    if N <= 0 or b <= 0:
        raise ValueError("N and b must be positive for CPU relaxation.")
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative.")

    positions = np.ascontiguousarray(positions)
    connections = np.ascontiguousarray(connections)
    box = np.ascontiguousarray(box)
    if energy_output is None:
        energy_output = np.full(max_steps, np.nan, dtype=np.float64)
    else:
        energy_output = np.asarray(energy_output)
        if energy_output.ndim != 1 or energy_output.dtype != np.float64:
            raise ValueError("energy_output must be a one-dimensional float64 array.")
        if energy_output.shape[0] < max_steps:
            raise ValueError("energy_output must have at least max_steps entries.")
        energy_output[:] = np.nan

    positions, step, energy_diff, current_energy = _relax_sweeps(
        positions,
        connections,
        box,
        max_steps,
        b,
        N,
        tolerance,
        energy_output,
    )
    print(
        f"Equilibration finished in {step} steps with "
        f"energy difference={energy_diff:.30f} and final energy={current_energy:.0f}"
    )
    return positions


@numba.njit
def func_analytical(
    positions,
    connections,
    box,
    max_steps=10000,
    b=2.636,
    N=None,
    tolerance=1e-4,
    energy_output=None,
):
    """Relax by the undamped analytical center-of-mass update."""
    step = 0
    previous_energy = np.inf
    while step < max_steps:
        current_energy = 0.0
        row_order = np.arange(connections.shape[0])
        np.random.shuffle(row_order)
        new_positions = positions.copy()

        for row in row_order:
            source = connections[row, 0]
            source_position = positions[source]
            sum_delta = np.zeros(3, dtype=positions.dtype)
            sum_distance_squared = 0.0
            neighbor_count = 0

            for column in range(1, connections.shape[1]):
                neighbor = connections[row, column]
                if neighbor < 0 or neighbor >= len(positions):
                    continue

                delta = positions[neighbor] - source_position
                delta = (delta + 0.5 * box) % box - 0.5 * box
                sum_delta[0] += delta[0]
                sum_delta[1] += delta[1]
                sum_delta[2] += delta[2]
                sum_distance_squared += (
                    delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2
                )
                if source != neighbor:
                    neighbor_count += 1

            if neighbor_count == 0:
                continue

            center_delta = sum_delta / neighbor_count
            candidate_position = (source_position + center_delta) % box
            new_positions[source, 0] = candidate_position[0]
            new_positions[source, 1] = candidate_position[1]
            new_positions[source, 2] = candidate_position[2]
            current_energy += (
                1.5 * sum_distance_squared / (N * b**2)
            )

        energy_diff = abs(previous_energy - current_energy)
        if energy_output is not None:
            energy_output[step] = current_energy
        positions = new_positions
        if energy_diff < tolerance:
            break
        previous_energy = current_energy
        step += 1

    print(
        "Equilibration finished in",
        step,
        "steps with energy difference=",
        energy_diff,
        "and final energy=",
        current_energy,
    )
    return positions
