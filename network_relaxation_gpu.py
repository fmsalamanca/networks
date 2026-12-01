import json
import math
from pathlib import Path

import numpy as np
from numba import cuda, float64

import warnings
from numba.core.errors import NumbaPerformanceWarning

warnings.filterwarnings(
    "ignore",
    message=r"Grid size 1 will likely result in GPU under-utilization due to low occupancy\.",
    category=NumbaPerformanceWarning,
)

COMMON_RELAXATION_MAX_STEPS = 100000
COMMON_RELAXATION_B = 2.636
COMMON_RELAXATION_DISPLACEMENT_TOLERANCE = 1e-8
CORRECTION_DENOMINATORS_FILE = Path(__file__).with_name(
    "network_correction_denominators.json"
)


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


@cuda.jit(device=True)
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

    damping = inverse_langevin
    if damping > 1.0:
        damping = 1.0
    return damping


@cuda.jit
def _relax_step_kernel(
    positions,
    connections,
    row_order,
    box,
    N,
    b,
    step_scale,
    new_positions,
    row_displacements,
):
    row_slot = cuda.grid(1)
    if row_slot >= row_order.shape[0]:
        return

    row = row_order[row_slot]
    i = connections[row, 0]
    pos0 = positions[i, 0]
    pos1 = positions[i, 1]
    pos2 = positions[i, 2]
    sum_delta0 = pos0 * 0.0
    sum_delta1 = pos1 * 0.0
    sum_delta2 = pos2 * 0.0
    count = 0

    for k in range(1, connections.shape[1]):
        conn_val = connections[row, k]
        if conn_val >= 0 and conn_val < positions.shape[0]:
            delta0 = positions[conn_val, 0] - pos0
            delta1 = positions[conn_val, 1] - pos1
            delta2 = positions[conn_val, 2] - pos2
            delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
            delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
            delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
            distance = math.sqrt(delta0**2 + delta1**2 + delta2**2)
            normalized_extension = distance / (b * N)
            bond_damping = BB(normalized_extension) * step_scale
            sum_delta0 += bond_damping * delta0
            sum_delta1 += bond_damping * delta1
            sum_delta2 += bond_damping * delta2
            count += int(i != conn_val)

    total_mass = count + 1
    new_pos0 = pos0 + sum_delta0 / total_mass
    new_pos1 = pos1 + sum_delta1 / total_mass
    new_pos2 = pos2 + sum_delta2 / total_mass
    new_pos0 -= box[0] * math.floor(new_pos0 / box[0])
    new_pos1 -= box[1] * math.floor(new_pos1 / box[1])
    new_pos2 -= box[2] * math.floor(new_pos2 / box[2])
    new_positions[i, 0] = new_pos0
    new_positions[i, 1] = new_pos1
    new_positions[i, 2] = new_pos2
    move0 = new_pos0 - pos0
    move1 = new_pos1 - pos1
    move2 = new_pos2 - pos2
    move0 -= box[0] * math.floor(move0 / box[0] + 0.5)
    move1 -= box[1] * math.floor(move1 / box[1] + 0.5)
    move2 -= box[2] * math.floor(move2 / box[2] + 0.5)
    row_displacements[row] = math.sqrt(move0**2 + move1**2 + move2**2)


@cuda.jit
def _analytical_relax_step_kernel(
    positions,
    connections,
    row_order,
    box,
    new_positions,
    row_displacements,
):
    row_slot = cuda.grid(1)
    if row_slot >= row_order.shape[0]:
        return

    row = row_order[row_slot]
    source = connections[row, 0]
    pos0 = positions[source, 0]
    pos1 = positions[source, 1]
    pos2 = positions[source, 2]
    sum_delta0 = 0.0
    sum_delta1 = 0.0
    sum_delta2 = 0.0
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
            sum_delta0 += delta0
            sum_delta1 += delta1
            sum_delta2 += delta2
            neighbor_count += int(source != neighbor)

    total_mass = neighbor_count + 1
    new_pos0 = pos0 + sum_delta0 / total_mass
    new_pos1 = pos1 + sum_delta1 / total_mass
    new_pos2 = pos2 + sum_delta2 / total_mass
    new_pos0 -= box[0] * math.floor(new_pos0 / box[0])
    new_pos1 -= box[1] * math.floor(new_pos1 / box[1])
    new_pos2 -= box[2] * math.floor(new_pos2 / box[2])
    new_positions[source, 0] = new_pos0
    new_positions[source, 1] = new_pos1
    new_positions[source, 2] = new_pos2
    move0 = new_pos0 - pos0
    move1 = new_pos1 - pos1
    move2 = new_pos2 - pos2
    move0 -= box[0] * math.floor(move0 / box[0] + 0.5)
    move1 -= box[1] * math.floor(move1 / box[1] + 0.5)
    move2 -= box[2] * math.floor(move2 / box[2] + 0.5)
    row_displacements[row] = math.sqrt(move0**2 + move1**2 + move2**2)


@cuda.jit
def _energy_per_row_kernel(positions, connections, box, N, b, row_energies):
    row = cuda.grid(1)
    if row >= connections.shape[0]:
        return

    row_energies[row] = 0.0
    i = connections[row, 0]
    if i < 0 or i >= positions.shape[0]:
        return

    sum_distance_squared = 0.0
    for k in range(1, connections.shape[1]):
        conn_val = connections[row, k]
        if conn_val > i and conn_val < positions.shape[0]:
            delta0 = positions[conn_val, 0] - positions[i, 0]
            delta1 = positions[conn_val, 1] - positions[i, 1]
            delta2 = positions[conn_val, 2] - positions[i, 2]
            delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
            delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
            delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
            sum_distance_squared += delta0**2 + delta1**2 + delta2**2

    row_energies[row] = 1.5 * sum_distance_squared / (N * b**2)


@cuda.jit
def _reduce_energy_kernel(row_energies, total_energy, count):
    thread = cuda.threadIdx.x
    partial = 0.0
    index = thread
    while index < count:
        partial += row_energies[index]
        index += cuda.blockDim.x

    shared = cuda.shared.array(shape=256, dtype=float64)
    shared[thread] = partial
    cuda.syncthreads()

    stride = cuda.blockDim.x // 2
    while stride > 0:
        if thread < stride:
            shared[thread] += shared[thread + stride]
        cuda.syncthreads()
        stride //= 2

    if thread == 0:
        total_energy[0] = shared[0]


@cuda.jit
def _reduce_max_displacement_kernel(row_displacements, max_displacement, count):
    thread = cuda.threadIdx.x
    partial = 0.0
    index = thread
    while index < count:
        value = row_displacements[index]
        if not math.isfinite(value):
            partial = math.inf
        elif value > partial:
            partial = value
        index += cuda.blockDim.x

    shared = cuda.shared.array(shape=256, dtype=float64)
    shared[thread] = partial
    cuda.syncthreads()

    stride = cuda.blockDim.x // 2
    while stride > 0:
        if thread < stride and shared[thread + stride] > shared[thread]:
            shared[thread] = shared[thread + stride]
        cuda.syncthreads()
        stride //= 2

    if thread == 0:
        max_displacement[0] = shared[0]


def func(
    positions,
    connections,
    box,
    max_steps=100000,
    b=2.636,
    N=None,
    displacement_tolerance=COMMON_RELAXATION_DISPLACEMENT_TOLERANCE,
    energy_output=None,
):
    """Relax with damping; stop when maximum per-particle movement converges."""
    if connections.shape[0] == 0:
        return positions.copy()
    if N is None:
        raise ValueError("N must be specified for GPU relaxation.")
    if N <= 0 or b <= 0:
        raise ValueError("N and b must be positive for GPU relaxation.")

    positions = np.ascontiguousarray(positions)
    connections = np.ascontiguousarray(connections)
    box = np.ascontiguousarray(box)
    threads_per_block = 256
    blocks = (connections.shape[0] + threads_per_block - 1) // threads_per_block
    device_positions = cuda.to_device(positions)
    device_connections = cuda.to_device(connections)
    device_box = cuda.to_device(box)
    next_positions = cuda.device_array_like(device_positions)
    device_row_order = cuda.device_array(connections.shape[0], dtype=np.int32)
    row_energies = cuda.device_array(connections.shape[0], dtype=np.float64)
    total_energy = cuda.device_array(1, dtype=np.float64)
    row_displacements = cuda.device_array(connections.shape[0], dtype=np.float64)
    max_displacement_device = cuda.device_array(1, dtype=np.float64)

    step = 0
    _energy_per_row_kernel[blocks, threads_per_block](
        device_positions, device_connections, device_box, N, b, row_energies
    )
    _reduce_energy_kernel[1, threads_per_block](
        row_energies, total_energy, connections.shape[0]
    )
    current_energy = total_energy.copy_to_host()[0]
    max_displacement = 0.0
    while step < max_steps:
        step_scale = 1.0
        backtracks = 0
        row_order = np.random.permutation(connections.shape[0]).astype(np.int32)
        while True:
            next_positions.copy_to_device(device_positions)
            device_row_order.copy_to_device(row_order)
            _relax_step_kernel[blocks, threads_per_block](
                device_positions,
                device_connections,
                device_row_order,
                device_box,
                N,
                b,
                step_scale,
                next_positions,
                row_displacements,
            )
            _reduce_max_displacement_kernel[1, threads_per_block](
                row_displacements,
                max_displacement_device,
                connections.shape[0],
            )
            candidate_max_displacement = max_displacement_device.copy_to_host()[0]
            _energy_per_row_kernel[blocks, threads_per_block](
                next_positions, device_connections, device_box, N, b, row_energies
            )
            _reduce_energy_kernel[1, threads_per_block](
                row_energies, total_energy, connections.shape[0]
            )
            candidate_energy = total_energy.copy_to_host()[0]
            if np.isfinite(candidate_energy) and candidate_energy <= current_energy:
                break
            if backtracks == 32:
                break
            step_scale *= 0.5
            backtracks += 1

        if not np.isfinite(candidate_energy) or candidate_energy > current_energy:
            break

        device_positions, next_positions = next_positions, device_positions
        current_energy = candidate_energy
        max_displacement = candidate_max_displacement
        if energy_output is not None:
            energy_output[step] = current_energy
        step += 1

        if max_displacement < displacement_tolerance:
            break

    accumulated_squared_displacements = 2.0 * N * b**2 * current_energy / 3.0
    print(
        f"Equilibration finished in {step} steps with "
        f"max displacement={max_displacement:.3e}, "
        f"final energy={current_energy:.0f}, "
        "and accumulated squared displacements="
        f"{accumulated_squared_displacements:.8e}"
    )
    return device_positions.copy_to_host()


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
        raise ValueError("N must be specified for GPU relaxation.")

    positions = np.ascontiguousarray(positions)
    connections = np.ascontiguousarray(connections)
    box = np.ascontiguousarray(box)
    threads_per_block = 256
    blocks = (connections.shape[0] + threads_per_block - 1) // threads_per_block
    device_positions = cuda.to_device(positions)
    device_connections = cuda.to_device(connections)
    device_box = cuda.to_device(box)
    next_positions = cuda.device_array_like(device_positions)
    device_row_order = cuda.device_array(connections.shape[0], dtype=np.int32)
    row_energies = cuda.device_array(connections.shape[0], dtype=np.float64)
    total_energy = cuda.device_array(1, dtype=np.float64)
    row_displacements = cuda.device_array(connections.shape[0], dtype=np.float64)
    max_displacement_device = cuda.device_array(1, dtype=np.float64)

    step = 0
    _energy_per_row_kernel[blocks, threads_per_block](
        device_positions, device_connections, device_box, N, b, row_energies
    )
    _reduce_energy_kernel[1, threads_per_block](
        row_energies, total_energy, connections.shape[0]
    )
    current_energy = total_energy.copy_to_host()[0]
    max_displacement = 0.0
    while step < max_steps:
        next_positions.copy_to_device(device_positions)
        row_order = np.random.permutation(connections.shape[0]).astype(np.int32)
        device_row_order.copy_to_device(row_order)
        _analytical_relax_step_kernel[blocks, threads_per_block](
            device_positions,
            device_connections,
            device_row_order,
            device_box,
            next_positions,
            row_displacements,
        )
        _reduce_max_displacement_kernel[1, threads_per_block](
            row_displacements,
            max_displacement_device,
            connections.shape[0],
        )
        max_displacement = max_displacement_device.copy_to_host()[0]
        _energy_per_row_kernel[blocks, threads_per_block](
            next_positions, device_connections, device_box, N, b, row_energies
        )
        _reduce_energy_kernel[1, threads_per_block](
            row_energies, total_energy, connections.shape[0]
        )
        candidate_energy = total_energy.copy_to_host()[0]
        current_energy = candidate_energy
        device_positions, next_positions = next_positions, device_positions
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
    return device_positions.copy_to_host()
