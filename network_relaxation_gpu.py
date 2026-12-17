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

COMMON_RELAXATION_MAX_STEPS = 1000000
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
def BB(normalized_extension,b=COMMON_RELAXATION_B):

    if normalized_extension < 0.843951:
        inverse_langevin = (
            1.31446 * math.tan(1.58986 * normalized_extension)
            + 0.91209 * normalized_extension
        )
    else:
        inverse_langevin = 1.0 / (1.0 - normalized_extension)

    force = (1/b) * inverse_langevin
    return force


@cuda.jit
def _bb_force_residual_kernel(
    positions, connections, box, N, b, row_residuals, row_residual_vectors
):
    row = cuda.grid(1)
    if row >= connections.shape[0]:
        return

    row_residuals[row] = 0.0
    row_residual_vectors[row, 0] = 0.0
    row_residual_vectors[row, 1] = 0.0
    row_residual_vectors[row, 2] = 0.0
    source = connections[row, 0]
    if source < 0 or source >= positions.shape[0]:
        return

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
            distance = math.sqrt(delta0**2 + delta1**2 + delta2**2)
            normalized_extension = distance / (b * N)
            force_magnitude = BB(normalized_extension, b)
            if distance > 0.0:
                force0 = force_magnitude * delta0 / distance
                force1 = force_magnitude * delta1 / distance
                force2 = force_magnitude * delta2 / distance
                sum_delta0 += force0
                sum_delta1 += force1
                sum_delta2 += force2
            neighbor_count += int(source != neighbor)

    total_mass = neighbor_count + 1
    residual0 = sum_delta0 / total_mass
    residual1 = sum_delta1 / total_mass
    residual2 = sum_delta2 / total_mass
    row_residual_vectors[row, 0] = residual0
    row_residual_vectors[row, 1] = residual1
    row_residual_vectors[row, 2] = residual2
    row_residuals[row] = math.sqrt(
        residual0**2 + residual1**2 + residual2**2
    )


@cuda.jit
def _zero_gradient_kernel(gradient):
    particle = cuda.grid(1)
    if particle < gradient.shape[0]:
        gradient[particle, 0] = 0.0
        gradient[particle, 1] = 0.0
        gradient[particle, 2] = 0.0


@cuda.jit
def _bb_residual_gradient_kernel(
    positions, connections, box, N, b, row_residual_vectors, gradient
):
    row = cuda.grid(1)
    if row >= connections.shape[0]:
        return

    source = connections[row, 0]
    if source < 0 or source >= positions.shape[0]:
        return

    residual0 = row_residual_vectors[row, 0]
    residual1 = row_residual_vectors[row, 1]
    residual2 = row_residual_vectors[row, 2]
    residual_norm = math.sqrt(
        residual0**2 + residual1**2 + residual2**2
    )
    if residual_norm == 0.0:
        return
    neighbor_count = 0
    for column in range(1, connections.shape[1]):
        neighbor = connections[row, column]
        if neighbor >= 0 and neighbor < positions.shape[0]:
            neighbor_count += int(source != neighbor)
    total_mass = neighbor_count + 1

    pos0 = positions[source, 0]
    pos1 = positions[source, 1]
    pos2 = positions[source, 2]
    for column in range(1, connections.shape[1]):
        neighbor = connections[row, column]
        if (
            neighbor >= 0
            and neighbor < positions.shape[0]
            and neighbor != source
        ):
            delta0 = positions[neighbor, 0] - pos0
            delta1 = positions[neighbor, 1] - pos1
            delta2 = positions[neighbor, 2] - pos2
            delta0 -= box[0] * math.floor(delta0 / box[0] + 0.5)
            delta1 -= box[1] * math.floor(delta1 / box[1] + 0.5)
            delta2 -= box[2] * math.floor(delta2 / box[2] + 0.5)
            distance = math.sqrt(delta0**2 + delta1**2 + delta2**2)
            if distance > 0.0:
                normalized_extension = distance / (b * N)
                force_magnitude = BB(normalized_extension, b)
                if normalized_extension < 0.843951:
                    angle = 1.58986 * normalized_extension
                    force_derivative = (
                        1.31446 * 1.58986 / math.cos(angle) ** 2 + 0.91209
                    ) / b
                else:
                    force_derivative = (
                        1.0 / (1.0 - normalized_extension) ** 2 / b
                    )

                radial_derivative = force_derivative / (b * N)
                inverse_distance = 1.0 / distance
                radial_factor = force_magnitude * inverse_distance
                curvature_factor = (
                    radial_derivative * distance - force_magnitude
                ) * inverse_distance**3
                residual_projection = (
                    delta0 * residual0
                    + delta1 * residual1
                    + delta2 * residual2
                )
                contribution0 = (
                    radial_factor * residual0
                    + curvature_factor * delta0 * residual_projection
                ) / total_mass
                contribution1 = (
                    radial_factor * residual1
                    + curvature_factor * delta1 * residual_projection
                ) / total_mass
                contribution2 = (
                    radial_factor * residual2
                    + curvature_factor * delta2 * residual_projection
                ) / total_mass
                cuda.atomic.add(gradient, (neighbor, 0), contribution0)
                cuda.atomic.add(gradient, (neighbor, 1), contribution1)
                cuda.atomic.add(gradient, (neighbor, 2), contribution2)
                cuda.atomic.add(gradient, (source, 0), -contribution0)
                cuda.atomic.add(gradient, (source, 1), -contribution1)
                cuda.atomic.add(gradient, (source, 2), -contribution2)


@cuda.jit
def _gradient_step_kernel(positions, gradient, box, step_size, new_positions):
    particle = cuda.grid(1)
    if particle >= positions.shape[0]:
        return

    pos0 = positions[particle, 0] - step_size * gradient[particle, 0]
    pos1 = positions[particle, 1] - step_size * gradient[particle, 1]
    pos2 = positions[particle, 2] - step_size * gradient[particle, 2]
    pos0 -= box[0] * math.floor(pos0 / box[0])
    pos1 -= box[1] * math.floor(pos1 / box[1])
    pos2 -= box[2] * math.floor(pos2 / box[2])
    new_positions[particle, 0] = pos0
    new_positions[particle, 1] = pos1
    new_positions[particle, 2] = pos2


@cuda.jit
def _zero_particle_residual_kernel(particle_residual_vectors):
    particle = cuda.grid(1)
    if particle < particle_residual_vectors.shape[0]:
        particle_residual_vectors[particle, 0] = 0.0
        particle_residual_vectors[particle, 1] = 0.0
        particle_residual_vectors[particle, 2] = 0.0


@cuda.jit
def _aggregate_particle_residual_kernel(
    connections, row_residual_vectors, particle_residual_vectors
):
    row = cuda.grid(1)
    if row >= connections.shape[0]:
        return

    source = connections[row, 0]
    if source < 0 or source >= particle_residual_vectors.shape[0]:
        return

    cuda.atomic.add(
        particle_residual_vectors, (source, 0), row_residual_vectors[row, 0]
    )
    cuda.atomic.add(
        particle_residual_vectors, (source, 1), row_residual_vectors[row, 1]
    )
    cuda.atomic.add(
        particle_residual_vectors, (source, 2), row_residual_vectors[row, 2]
    )


@cuda.jit
def _bb_force_step_kernel(
    positions, particle_residual_vectors, box, step_size, new_positions
):
    particle = cuda.grid(1)
    if particle >= positions.shape[0]:
        return

    pos0 = positions[particle, 0] + step_size * particle_residual_vectors[particle, 0]
    pos1 = positions[particle, 1] + step_size * particle_residual_vectors[particle, 1]
    pos2 = positions[particle, 2] + step_size * particle_residual_vectors[particle, 2]
    pos0 -= box[0] * math.floor(pos0 / box[0])
    pos1 -= box[1] * math.floor(pos1 / box[1])
    pos2 -= box[2] * math.floor(pos2 / box[2])

    new_positions[particle, 0] = pos0
    new_positions[particle, 1] = pos1
    new_positions[particle, 2] = pos2


@cuda.jit
def _analytical_relax_step_kernel_fixed(
    positions,
    connections,
    box,
    new_positions,
    particle_displacements,
    particle_first_row,
    particle_last_row,
):
    particle = cuda.grid(1)
    if particle >= positions.shape[0]:          # Bug C fix
        return
    if particle_first_row[particle] == particle_last_row[particle]:
        # Isolated particle: no bonds, stays put
        new_positions[particle, 0] = positions[particle, 0]
        new_positions[particle, 1] = positions[particle, 1]
        new_positions[particle, 2] = positions[particle, 2]
        particle_displacements[particle] = 0.0  # Bug B fix
        return

    pos0 = positions[particle, 0]
    pos1 = positions[particle, 1]
    pos2 = positions[particle, 2]
    sum_delta0 = 0.0
    sum_delta1 = 0.0
    sum_delta2 = 0.0
    neighbor_count = 0

    for row in range(particle_first_row[particle], particle_last_row[particle]):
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
                neighbor_count += int(particle != neighbor)

    total_mass = neighbor_count + 1
    new0 = pos0 + sum_delta0 / total_mass
    new1 = pos1 + sum_delta1 / total_mass
    new2 = pos2 + sum_delta2 / total_mass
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
    particle_displacements[particle] = math.sqrt(   # Bug A fix: index by particle
        move0**2 + move1**2 + move2**2
    )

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
def _reduce_max_kernel(values, max_value, count):
    thread = cuda.threadIdx.x
    partial = 0.0
    index = thread
    while index < count:
        value = values[index]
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
        max_value[0] = shared[0]


@cuda.jit
def _reduce_sum_squares_kernel(values, sum_value, count):
    thread = cuda.threadIdx.x
    partial = 0.0
    index = thread
    while index < count:
        value = values[index]
        if not math.isfinite(value):
            partial = math.inf
        elif math.isfinite(partial):
            partial += value * value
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
        sum_value[0] = shared[0]


@cuda.jit
def _reduce_gradient_norm_kernel(gradient, norm_squared, count):
    thread = cuda.threadIdx.x
    partial = 0.0
    index = thread
    while index < count:
        value0 = gradient[index, 0]
        value1 = gradient[index, 1]
        value2 = gradient[index, 2]
        if not (
            math.isfinite(value0)
            and math.isfinite(value1)
            and math.isfinite(value2)
        ):
            partial = math.inf
        elif math.isfinite(partial):
            partial += value0**2 + value1**2 + value2**2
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
        norm_squared[0] = shared[0]


@cuda.jit
def _reduce_particle_residual_max_kernel(
    particle_residual_vectors, max_residual, count
):
    thread = cuda.threadIdx.x
    partial = 0.0
    index = thread
    while index < count:
        value0 = particle_residual_vectors[index, 0]
        value1 = particle_residual_vectors[index, 1]
        value2 = particle_residual_vectors[index, 2]
        if not (
            math.isfinite(value0)
            and math.isfinite(value1)
            and math.isfinite(value2)
        ):
            partial = math.inf
        else:
            value = math.sqrt(value0**2 + value1**2 + value2**2)
            if value > partial:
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
        max_residual[0] = shared[0]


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
        raise ValueError("N must be specified for GPU relaxation.")
    if N <= 0 or b <= 0:
        raise ValueError("N and b must be positive for GPU relaxation.")
    if force_tolerance is None:
        force_tolerance = displacement_tolerance
    if not np.isfinite(force_tolerance) or force_tolerance < 0:
        raise ValueError("force_tolerance must be finite and non-negative.")

    positions = np.ascontiguousarray(positions)
    connections = np.ascontiguousarray(connections)
    box = np.ascontiguousarray(box)
    threads_per_block = 256
    blocks = (connections.shape[0] + threads_per_block - 1) // threads_per_block
    position_blocks = (
        positions.shape[0] + threads_per_block - 1
    ) // threads_per_block
    device_positions = cuda.to_device(positions)
    device_connections = cuda.to_device(connections)
    device_box = cuda.to_device(box)
    next_positions = cuda.device_array_like(device_positions)
    row_residual_vectors = cuda.device_array(
        (connections.shape[0], 3), dtype=np.float64
    )
    particle_residual_vectors = cuda.device_array(
        (positions.shape[0], 3), dtype=np.float64
    )
    row_energies = cuda.device_array(connections.shape[0], dtype=np.float64)
    total_energy = cuda.device_array(1, dtype=np.float64)
    row_force_residuals = cuda.device_array(connections.shape[0], dtype=np.float64)
    max_force_residual_device = cuda.device_array(1, dtype=np.float64)
    residual_objective_device = cuda.device_array(1, dtype=np.float64)
    particle_residual_norm_device = cuda.device_array(1, dtype=np.float64)

    step = 0
    stalled_iterations = 0
    stall_limit = 100
    stalled = False
    step_size = 0.95
    _energy_per_row_kernel[blocks, threads_per_block](
        device_positions, device_connections, device_box, N, b, row_energies
    )
    _reduce_energy_kernel[1, threads_per_block](
        row_energies, total_energy, connections.shape[0]
    )
    current_energy = total_energy.copy_to_host()[0]
    _bb_force_residual_kernel[blocks, threads_per_block](
        device_positions,
        device_connections,
        device_box,
        N,
        b,
        row_force_residuals,
        row_residual_vectors,
    )
    while step < max_steps:
        _bb_force_residual_kernel[blocks, threads_per_block](
            device_positions,
            device_connections,
            device_box,
            N,
            b,
            row_force_residuals,
            row_residual_vectors,
        )
        _zero_particle_residual_kernel[position_blocks, threads_per_block](
            particle_residual_vectors
        )
        _aggregate_particle_residual_kernel[blocks, threads_per_block](
            device_connections,
            row_residual_vectors,
            particle_residual_vectors,
        )
        _reduce_gradient_norm_kernel[1, threads_per_block](
            particle_residual_vectors,
            particle_residual_norm_device,
            positions.shape[0],
        )
        particle_residual_norm_squared = (
            particle_residual_norm_device.copy_to_host()[0]
        )
        if not np.isfinite(particle_residual_norm_squared):
            stalled = True
            break
        current_objective = 0.5 * particle_residual_norm_squared
        total_force_residual = math.sqrt(2.0 * current_objective)
        _reduce_particle_residual_max_kernel[1, threads_per_block](
            particle_residual_vectors,
            max_force_residual_device,
            positions.shape[0],
        )
        max_force_residual = max_force_residual_device.copy_to_host()[0]
        if total_force_residual <= force_tolerance:
            break

        accepted = False
        trial_step = step_size
        candidate_objective = current_objective
        while trial_step > np.finfo(np.float64).eps:
            _bb_force_step_kernel[position_blocks, threads_per_block](
                device_positions,
                particle_residual_vectors,
                device_box,
                trial_step,
                next_positions,
            )
            _bb_force_residual_kernel[blocks, threads_per_block](
                next_positions,
                device_connections,
                device_box,
                N,
                b,
                row_force_residuals,
                row_residual_vectors,
            )
            _zero_particle_residual_kernel[position_blocks, threads_per_block](
                particle_residual_vectors
            )
            _aggregate_particle_residual_kernel[blocks, threads_per_block](
                device_connections,
                row_residual_vectors,
                particle_residual_vectors,
            )
            _reduce_gradient_norm_kernel[1, threads_per_block](
                particle_residual_vectors,
                particle_residual_norm_device,
                positions.shape[0],
            )
            candidate_norm_squared = (
                particle_residual_norm_device.copy_to_host()[0]
            )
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

        _energy_per_row_kernel[blocks, threads_per_block](
            next_positions, device_connections, device_box, N, b, row_energies
        )
        _reduce_energy_kernel[1, threads_per_block](
            row_energies, total_energy, connections.shape[0]
        )
        current_energy = total_energy.copy_to_host()[0]

        device_positions, next_positions = next_positions, device_positions
        _reduce_particle_residual_max_kernel[1, threads_per_block](
            particle_residual_vectors,
            max_force_residual_device,
            positions.shape[0],
        )
        max_force_residual = max_force_residual_device.copy_to_host()[0]
        current_objective = candidate_objective
        total_force_residual = math.sqrt(2.0 * current_objective)
        step_size = min(0.95, trial_step * 1.5)
        stalled_iterations = 0
        if energy_output is not None:
            energy_output[step] = current_energy
        step += 1

        if total_force_residual <= force_tolerance:
            break

    _bb_force_residual_kernel[blocks, threads_per_block](
        device_positions,
        device_connections,
        device_box,
        N,
        b,
        row_force_residuals,
        row_residual_vectors,
    )
    _zero_particle_residual_kernel[position_blocks, threads_per_block](
        particle_residual_vectors
    )
    _aggregate_particle_residual_kernel[blocks, threads_per_block](
        device_connections,
        row_residual_vectors,
        particle_residual_vectors,
    )
    _reduce_gradient_norm_kernel[1, threads_per_block](
        particle_residual_vectors,
        particle_residual_norm_device,
        positions.shape[0],
    )
    particle_residual_norm_squared = (
        particle_residual_norm_device.copy_to_host()[0]
    )
    if np.isfinite(particle_residual_norm_squared):
        total_force_residual = math.sqrt(particle_residual_norm_squared)
    _reduce_particle_residual_max_kernel[1, threads_per_block](
        particle_residual_vectors,
        max_force_residual_device,
        positions.shape[0],
    )
    max_force_residual = max_force_residual_device.copy_to_host()[0]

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
    return device_positions.copy_to_host()


def _build_particle_row_indices(connections, n_particles):
    sources = connections[:, 0]
    ids = np.arange(n_particles)
    first_row = np.searchsorted(sources, ids, side="left").astype(np.int32)
    last_row  = np.searchsorted(sources, ids, side="right").astype(np.int32)
    return first_row, last_row   # absent particles: first == last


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

    # Ensure connections sorted by source
    if not np.all(connections[:-1, 0] <= connections[1:, 0]):
        connections = connections[np.lexsort(
            (connections[:, 1], connections[:, 0])
        )]

    # Build per-particle row indices
    first_row, last_row = _build_particle_row_indices(connections, positions.shape[0])
    device_first_row = cuda.to_device(first_row)
    device_last_row = cuda.to_device(last_row)

    n_particles = positions.shape[0]
    threads_per_block = 256
    particle_blocks = (n_particles + threads_per_block - 1) // threads_per_block
    blocks = (connections.shape[0] + threads_per_block - 1) // threads_per_block

    device_positions = cuda.to_device(positions)
    device_connections = cuda.to_device(connections)
    device_box = cuda.to_device(box)
    next_positions = cuda.device_array_like(device_positions)
    row_energies = cuda.device_array(connections.shape[0], dtype=np.float64)
    total_energy = cuda.device_array(1, dtype=np.float64)
    particle_displacements = cuda.device_array(n_particles, dtype=np.float64)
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
        # Bug D fix: removed the spurious next_positions.copy_to_device(device_positions)

        _analytical_relax_step_kernel_fixed[
            particle_blocks, threads_per_block
        ](
            device_positions,
            device_connections,
            device_box,
            next_positions,
            particle_displacements,
            device_first_row,
            device_last_row,
        )

        _reduce_max_kernel[1, threads_per_block](
            particle_displacements,
            max_displacement_device,
            n_particles,
        )
        max_displacement = max_displacement_device.copy_to_host()[0]

        _energy_per_row_kernel[blocks, threads_per_block](
            next_positions, device_connections, device_box, N, b, row_energies
        )
        _reduce_energy_kernel[1, threads_per_block](
            row_energies, total_energy, connections.shape[0]
        )
        current_energy = total_energy.copy_to_host()[0]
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