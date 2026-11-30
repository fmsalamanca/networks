import math

import numpy as np
from numba import cuda, float64


energy_history = []
energy_steps = []
energy_recorded = False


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
            if i != conn_val:
                distance = math.sqrt(delta0**2 + delta1**2 + delta2**2)
                normalized_extension = distance / (b * N)
                bond_damping = BB(normalized_extension) * step_scale
                sum_delta0 += bond_damping * delta0
                sum_delta1 += bond_damping * delta1
                sum_delta2 += bond_damping * delta2
                count += 1

    if count > 0:
        new_pos0 = pos0 + sum_delta0 / count
        new_pos1 = pos1 + sum_delta1 / count
        new_pos2 = pos2 + sum_delta2 / count
        new_pos0 -= box[0] * math.floor(new_pos0 / box[0])
        new_pos1 -= box[1] * math.floor(new_pos1 / box[1])
        new_pos2 -= box[2] * math.floor(new_pos2 / box[2])
        new_positions[i, 0] = new_pos0
        new_positions[i, 1] = new_pos1
        new_positions[i, 2] = new_pos2


@cuda.jit
def _analytical_relax_step_kernel(
    positions,
    connections,
    row_order,
    box,
    N,
    b,
    new_positions,
    row_energies,
):
    row_slot = cuda.grid(1)
    if row_slot >= row_order.shape[0]:
        return

    row = row_order[row_slot]
    row_energies[row] = 0.0
    source = connections[row, 0]
    pos0 = positions[source, 0]
    pos1 = positions[source, 1]
    pos2 = positions[source, 2]
    sum_delta0 = 0.0
    sum_delta1 = 0.0
    sum_delta2 = 0.0
    sum_distance_squared = 0.0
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
            sum_distance_squared += delta0**2 + delta1**2 + delta2**2
            if source != neighbor:
                neighbor_count += 1

    if neighbor_count > 0:
        new_pos0 = pos0 + sum_delta0 / neighbor_count
        new_pos1 = pos1 + sum_delta1 / neighbor_count
        new_pos2 = pos2 + sum_delta2 / neighbor_count
        new_pos0 -= box[0] * math.floor(new_pos0 / box[0])
        new_pos1 -= box[1] * math.floor(new_pos1 / box[1])
        new_pos2 -= box[2] * math.floor(new_pos2 / box[2])
        new_positions[source, 0] = new_pos0
        new_positions[source, 1] = new_pos1
        new_positions[source, 2] = new_pos2
        row_energies[row] = 1.5 * sum_distance_squared / (N * b**2)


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


def func(
    positions,
    connections,
    box,
    max_steps=100000,
    b=2.636,
    N=None,
    tolerance=1e-8,
):
    """Relax the network using finite-extensibility damping per chain bond."""
    global energy_recorded
    record_energy = not energy_recorded
    energy_recorded = True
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

    step = 0
    _energy_per_row_kernel[blocks, threads_per_block](
        device_positions, device_connections, device_box, N, b, row_energies
    )
    _reduce_energy_kernel[1, threads_per_block](
        row_energies, total_energy, connections.shape[0]
    )
    current_energy = total_energy.copy_to_host()[0]
    energy_diff = np.inf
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
            )
            _energy_per_row_kernel[blocks, threads_per_block](
                next_positions, device_connections, device_box, N, b, row_energies
            )
            _reduce_energy_kernel[1, threads_per_block](
                row_energies, total_energy, connections.shape[0]
            )
            candidate_energy = total_energy.copy_to_host()[0]
            energy_diff = abs(current_energy - candidate_energy)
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
        step += 1
        if record_energy:
            energy_steps.append(step)
            energy_history.append(current_energy)

        if energy_diff < tolerance:
            break

    accumulated_squared_displacements = 2.0 * N * b**2 * current_energy / 3.0
    print(
        f"Equilibration finished in {step} steps with "
        f"energy difference={energy_diff:.30f}, final energy={current_energy:.0f}, "
        "and accumulated squared displacements="
        f"{accumulated_squared_displacements:.8e}"
    )
    return device_positions.copy_to_host()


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

    step = 0
    previous_energy = np.inf
    while step < max_steps:
        next_positions.copy_to_device(device_positions)
        row_order = np.random.permutation(connections.shape[0]).astype(np.int32)
        device_row_order.copy_to_device(row_order)
        _analytical_relax_step_kernel[blocks, threads_per_block](
            device_positions,
            device_connections,
            device_row_order,
            device_box,
            N,
            b,
            next_positions,
            row_energies,
        )
        _reduce_energy_kernel[1, threads_per_block](
            row_energies, total_energy, connections.shape[0]
        )
        current_energy = total_energy.copy_to_host()[0]
        if energy_output is not None:
            energy_output[step] = current_energy

        energy_diff = abs(previous_energy - current_energy)
        device_positions, next_positions = next_positions, device_positions
        if energy_diff < tolerance:
            break
        previous_energy = current_energy
        step += 1

    print(
        f"Equilibration finished in {step} steps with "
        f"energy difference={energy_diff:.30f} and final energy={current_energy:.0f}"
    )
    return device_positions.copy_to_host()
