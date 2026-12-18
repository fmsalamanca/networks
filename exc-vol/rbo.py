import argparse
from datetime import datetime
import json
import re
import sys
from pathlib import Path
from time import monotonic
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import network_relaxation_gpu as relaxation


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
SNAPSHOT_FILE = SCRIPT_DIRECTORY / "Snapshots1.bfm"
AVPOS_FILE = SCRIPT_DIRECTORY / "avpos.dat"
AVPOS_OUTPUT_FILE = SCRIPT_DIRECTORY / "avpos_from_snapshots.dat"
RJ2_OUTPUT_FILE = SCRIPT_DIRECTORY / "rj2_from_avpos.dat"
GAMMA_OUTPUT_FILE = SCRIPT_DIRECTORY / "gamma_from_rj2.dat"
CORRECTION_DENOMINATORS_FILE = (
    Path(__file__).resolve().parents[1] / "network_correction_denominators.json"
)
CHAIN_LENGTH = 8
PROGRESS_INTERVAL_FRAMES = 100

# Boyce-Bergstrom approximation of the inverse Langevin function
# (same constants as BB() in network_relaxation_gpu.py).
BB_X0, BB_A, BB_C, BB_D = 0.843951, 1.31446, 1.58986, 0.91209
BB_SLOPE = BB_A * BB_C + BB_D  # small-x slope of the approximation (~3.002)

HEADER_RE = re.compile(rb"^#?!\s*([^=]+?)\s*=\s*(.*?)\s*$")
BOND_RE = re.compile(rb"^\s*(\d+)\s+(\d+)\s*$")
VECTOR_RE = re.compile(rb"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+):(\d+)\s*$")
POSITION_PREFIX_RE = re.compile(rb"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)")
AVPOS_FRAME_COUNT_RE = re.compile(rb"\bframes=(\d+)\b")


def log(message: str, started_at: float | None = None) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    elapsed = f" (+{monotonic() - started_at:.1f}s)" if started_at is not None else ""
    print(f"[{timestamp}]{elapsed} {message}", flush=True)


def decode_frame(
    starts: np.ndarray,
    tail_lengths: np.ndarray,
    encoded_vectors: bytearray,
    line_count: int,
    vector_lookup: np.ndarray,
    valid_vector_codes: np.ndarray,
    monomer_count: int,
    frame_number: int,
) -> np.ndarray:
    lengths = tail_lengths[:line_count]
    code_count = len(encoded_vectors)
    if line_count + code_count != monomer_count:
        raise ValueError(
            f"Frame {frame_number} contains {line_count + code_count:,} "
            f"monomer positions; expected {monomer_count:,}."
        )

    codes = np.frombuffer(encoded_vectors, dtype=np.uint8)
    if np.any(~valid_vector_codes[codes]):
        invalid_codes = np.unique(codes[~valid_vector_codes[codes]])
        raise ValueError(
            f"Frame {frame_number} uses undefined bond-vector codes "
            f"{invalid_codes.tolist()}."
        )

    coordinates = np.empty((monomer_count, 3), dtype=np.int64)
    row_starts = np.cumsum(
        np.r_[0, 1 + lengths[:-1]], dtype=np.int64
    )
    coordinates[row_starts] = starts[:line_count]

    if code_count:
        row_ids = np.repeat(np.arange(line_count, dtype=np.int64), lengths)
        code_row_starts = np.cumsum(lengths, dtype=np.int64) - lengths
        cumulative_vectors = np.cumsum(
            vector_lookup[codes], axis=0, dtype=np.int64
        )
        previous_row_vectors = np.zeros((line_count, 3), dtype=np.int64)
        has_vectors = lengths > 0
        later_vector_rows = has_vectors & (code_row_starts > 0)
        previous_row_vectors[later_vector_rows] = cumulative_vectors[
            code_row_starts[later_vector_rows] - 1
        ]
        code_positions = np.arange(code_count, dtype=np.int64) + row_ids + 1
        coordinates[code_positions] = (
            starts[row_ids]
            + cumulative_vectors
            - previous_row_vectors[row_ids]
        )

    return coordinates


def read_bfm_topology(
    path: Path,
) -> tuple[dict[str, str], np.ndarray, int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {path}")

    metadata = {}
    bond_sections = []
    current_bonds = None
    found_first_frame = False

    with path.open("rb") as source:
        for line_number, raw_line in enumerate(source, start=1):
            stripped = raw_line.strip()
            if stripped == b"!bonds":
                if current_bonds is not None:
                    raise ValueError(f"Nested !bonds section at line {line_number}.")
                current_bonds = []
                continue

            header_match = HEADER_RE.match(raw_line)
            if header_match:
                key_bytes, value_bytes = header_match.groups()
                key = key_bytes.decode("ascii").strip()
                metadata[key] = value_bytes.decode("ascii").strip()
                if key == "box_x" and current_bonds is not None:
                    if not current_bonds:
                        raise ValueError("Found an empty !bonds section.")
                    bond_sections.append(np.asarray(current_bonds, dtype=np.int64))
                    current_bonds = None
                if key == "mcs":
                    found_first_frame = True
                    break
                continue

            if current_bonds is not None and stripped:
                bond_match = BOND_RE.match(raw_line)
                if bond_match is None:
                    raise ValueError(
                        f"Invalid bond row at line {line_number}: {stripped!r}"
                    )
                current_bonds.append(tuple(map(int, bond_match.groups())))

    if current_bonds is not None:
        raise ValueError(f"Unterminated !bonds section in {path}.")
    if not found_first_frame:
        raise ValueError(f"No position frames found in {path}.")
    if not bond_sections:
        raise ValueError(f"No !bonds sections found in {path}.")

    section_size = len(bond_sections[0])
    if any(len(section) != section_size for section in bond_sections):
        raise ValueError(
            f"Bond section sizes differ: {[len(section) for section in bond_sections]}"
        )
    if any(
        not np.array_equal(section, bond_sections[0])
        for section in bond_sections[1:]
    ):
        raise ValueError("Repeated !bonds sections do not contain identical bond lists.")

    try:
        monomer_count = int(metadata["number_of_monomers"])
    except (KeyError, ValueError) as error:
        raise ValueError("Snapshot is missing a valid number_of_monomers header.") from error
    bonds = np.concatenate(bond_sections, axis=0)
    if np.any(bonds < 1) or np.any(bonds > monomer_count):
        raise ValueError(
            "The bond section contains monomer IDs outside the declared range."
        )
    return metadata, bonds, monomer_count, len(bond_sections)


def read_bfm_file(
    path: Path,
    frame_callback: Callable[[str, np.ndarray], None] | None = None,
) -> tuple[
    list[str],
    dict[str, str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    int,
]:
    if not path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {path}")

    started_at = monotonic()
    file_size = path.stat().st_size
    log(f"Starting parse of {path} ({file_size / 1_000_000_000:.2f} GB).", started_at)

    header = []
    metadata = {}
    bond_sections = []
    current_bonds = None
    vector_lookup = np.zeros((256, 3), dtype=np.int64)
    valid_vector_codes = np.zeros(256, dtype=bool)
    reference_vectors = None
    vector_table_count = 0
    current_vector_table = None
    reading_vector_table = False

    monomer_count = None
    frame_starts = None
    frame_tail_lengths = None
    frame_encoded_vectors = bytearray()
    frame_line_count = 0
    frame_number = 0
    frame_mcs = None
    reading_frame = False
    centered_mean = None
    centered_m2 = None

    def finish_vector_table() -> None:
        nonlocal reference_vectors, vector_table_count
        if not current_vector_table:
            raise ValueError("Found an empty !set_of_bondvectors section.")
        if reference_vectors is None:
            reference_vectors = dict(current_vector_table)
            for code, vector in reference_vectors.items():
                if not 0 <= code <= 255:
                    raise ValueError(f"Invalid encoded bond-vector ID: {code}")
                vector_lookup[code] = vector
                valid_vector_codes[code] = True
        elif current_vector_table != reference_vectors:
            raise ValueError("Repeated bond-vector tables differ.")
        vector_table_count += 1

    def finish_frame(bytes_read: int) -> None:
        nonlocal frame_line_count, frame_encoded_vectors, frame_number
        nonlocal reading_frame, centered_mean, centered_m2

        if not reading_frame:
            return
        if monomer_count is None or frame_starts is None or frame_tail_lengths is None:
            raise ValueError("Frame data appeared before !number_of_monomers.")

        coordinates = decode_frame(
            frame_starts,
            frame_tail_lengths,
            frame_encoded_vectors,
            frame_line_count,
            vector_lookup,
            valid_vector_codes,
            monomer_count,
            frame_number + 1,
        )
        if frame_callback is not None:
            if frame_mcs is None:
                raise ValueError("Frame is missing its !mcs value.")
            frame_callback(frame_mcs, coordinates)
        frame_positions = coordinates.astype(np.float64)
        centered_positions = frame_positions - frame_positions.mean(axis=0)

        frame_number += 1
        delta = centered_positions - centered_mean
        centered_mean += delta / frame_number
        centered_m2 += delta * (centered_positions - centered_mean)

        if frame_number == 1 or frame_number % PROGRESS_INTERVAL_FRAMES == 0:
            progress = 100 * bytes_read / file_size
            log(
                f"Decoded {frame_number:,} frames through MCS {frame_mcs} "
                f"({bytes_read / 1_000_000_000:.2f}/"
                f"{file_size / 1_000_000_000:.2f} GB, {progress:.1f}%).",
                started_at,
            )

        frame_line_count = 0
        frame_encoded_vectors = bytearray()
        reading_frame = False

    with path.open("rb") as source:
        for line_number, raw_line in enumerate(source, start=1):
            stripped = raw_line.strip()

            if stripped == b"!bonds":
                if current_bonds is not None:
                    raise ValueError(f"Nested !bonds section at line {line_number}.")
                current_bonds = []
                log(f"Found bond section {len(bond_sections) + 1}.", started_at)
                continue

            if stripped == b"!set_of_bondvectors":
                if reading_frame:
                    finish_frame(source.tell())
                current_vector_table = {}
                reading_vector_table = True
                continue

            if reading_vector_table:
                if not stripped or stripped.startswith(b"!"):
                    finish_vector_table()
                    current_vector_table = None
                    reading_vector_table = False
                    if not stripped:
                        continue
                else:
                    vector_match = VECTOR_RE.match(raw_line)
                    if vector_match is None:
                        raise ValueError(
                            f"Invalid bond vector at line {line_number}: "
                            f"{stripped!r}"
                        )
                    x, y, z, code = map(int, vector_match.groups())
                    current_vector_table[code] = (x, y, z)
                    continue

            if not bond_sections and current_bonds is None:
                header.append(raw_line.decode("latin-1").rstrip("\r\n"))

            header_match = HEADER_RE.match(raw_line)
            if header_match:
                key_bytes, value_bytes = header_match.groups()
                key = key_bytes.decode("ascii").strip()
                value = value_bytes.decode("ascii").strip()
                metadata[key] = value

                if key == "number_of_monomers":
                    declared_monomer_count = int(value)
                    if monomer_count is None:
                        monomer_count = declared_monomer_count
                        frame_starts = np.empty(
                            (monomer_count, 3), dtype=np.int32
                        )
                        frame_tail_lengths = np.empty(
                            monomer_count, dtype=np.int32
                        )
                        centered_mean = np.zeros(
                            (monomer_count, 3), dtype=np.float64
                        )
                        centered_m2 = np.zeros_like(centered_mean)
                    elif declared_monomer_count != monomer_count:
                        raise ValueError(
                            "Repeated snapshot headers disagree on "
                            "number_of_monomers."
                        )

                if key == "box_x" and current_bonds is not None:
                    bond_sections.append(np.asarray(current_bonds, dtype=np.int64))
                    log(
                        f"Finished bond section {len(bond_sections)} "
                        f"({len(current_bonds):,} rows).",
                        started_at,
                    )
                    current_bonds = None

                if key == "mcs":
                    finish_frame(source.tell())
                    if monomer_count is None:
                        raise ValueError("Missing !number_of_monomers before !mcs.")
                    frame_mcs = value
                    reading_frame = True
                elif reading_frame:
                    finish_frame(source.tell())
                continue

            if reading_frame:
                if not stripped:
                    continue
                if stripped.startswith((b"!", b"#")):
                    finish_frame(source.tell())
                    continue

                coordinate_match = POSITION_PREFIX_RE.match(raw_line)
                if coordinate_match is None:
                    raise ValueError(
                        f"Invalid coordinate record at line {line_number}."
                    )

                if frame_line_count >= monomer_count:
                    raise ValueError(
                        f"Too many position records in frame {frame_mcs}."
                    )

                frame_starts[frame_line_count] = tuple(
                    map(int, coordinate_match.groups())
                )
                offset = coordinate_match.end()
                if raw_line[offset : offset + 1] in (b" ", b"\t"):
                    offset += 1
                encoded = raw_line[offset:].rstrip(b"\r\n")
                frame_tail_lengths[frame_line_count] = len(encoded)
                frame_encoded_vectors.extend(encoded)
                frame_line_count += 1
                continue

            if current_bonds is not None and stripped:
                bond_match = BOND_RE.match(raw_line)
                if bond_match is None:
                    raise ValueError(
                        f"Invalid bond row at line {line_number}: {stripped!r}"
                    )
                current_bonds.append(tuple(map(int, bond_match.groups())))

    finish_frame(file_size)

    if reading_vector_table:
        finish_vector_table()
    if current_bonds is not None:
        raise ValueError(f"Unterminated !bonds section in {path}.")
    if not bond_sections:
        raise ValueError(f"No !bonds sections found in {path}.")
    if vector_table_count == 0:
        raise ValueError(f"No !set_of_bondvectors sections found in {path}.")
    if frame_number == 0 or monomer_count is None:
        raise ValueError(f"No complete position frames found in {path}.")
    if any(section.size == 0 for section in bond_sections):
        raise ValueError(f"Found an empty !bonds section in {path}.")

    bonds_per_section = len(bond_sections[0])
    if any(len(section) != bonds_per_section for section in bond_sections):
        counts = [len(section) for section in bond_sections]
        raise ValueError(f"Bond section sizes differ: {counts}")

    bonds = np.concatenate(bond_sections, axis=0)
    if len(bonds) % bonds_per_section != 0:
        raise ValueError(
            f"Total bond rows ({len(bonds)}) are not a multiple of "
            f"the per-section bond count ({bonds_per_section})."
        )
    if any(
        not np.array_equal(section, bond_sections[0])
        for section in bond_sections[1:]
    ):
        raise ValueError("Repeated !bonds sections do not contain identical bond lists.")
    if np.any(bonds < 1) or np.any(bonds > monomer_count):
        raise ValueError(
            "The bond section contains monomer IDs outside the declared range."
        )

    log(
        f"Finished parsing: {frame_number:,} frames, {len(bonds):,} bond rows, "
        f"and {monomer_count:,} monomers.",
        started_at,
    )
    return (
        header,
        metadata,
        bonds,
        centered_mean,
        centered_m2,
        monomer_count,
        frame_number,
        len(bond_sections),
    )


def write_avpos_output(
    output_path: Path,
    monomer_count: int,
    frame_count: int,
    mean: np.ndarray,
    m2: np.ndarray,
) -> None:
    if output_path.resolve() == AVPOS_FILE.resolve():
        raise ValueError("Calculated output must not overwrite avpos.dat.")

    standard_deviation = np.sqrt(m2 / frame_count)
    output = np.column_stack(
        (np.arange(1, monomer_count + 1), mean, standard_deviation)
    )
    np.savetxt(
        output_path,
        output,
        fmt=["%d"] + ["%.17g"] * 6,
        header=(
            "monomer_id mean_x mean_y mean_z std_x std_y std_z; "
            f"frames={frame_count}; per_frame_COM_centered; population_std"
        ),
    )
    log(
        f"Saved calculated means and population standard deviations to "
        f"{output_path}."
    )


def compute_contour_lengths(
    mean_positions: np.ndarray,
    endpoint_crosslinkers: np.ndarray,
    complete_chains: np.ndarray,
    chain_length: int,
    box: np.ndarray,
    periodic: np.ndarray,
) -> np.ndarray:
    """Sum of |time-averaged bond vector| over the N+1 bonds of each complete chain.

    Path: crosslinker -> chain monomers 1..chain_length -> crosslinker.
    The returned array is aligned with np.flatnonzero(complete_chains).
    """
    chain_idx = np.flatnonzero(complete_chains)
    monomers = chain_idx[:, None] * chain_length + np.arange(chain_length)[None, :]
    path = np.concatenate(
        (
            endpoint_crosslinkers[chain_idx, 0:1] - 1,
            monomers,
            endpoint_crosslinkers[chain_idx, 1:2] - 1,
        ),
        axis=1,
    )  # (chains, chain_length + 2) 0-based point ids -> chain_length + 1 bonds
    bonds = mean_positions[path[:, 1:]] - mean_positions[path[:, :-1]]
    for axis in range(3):
        if periodic[axis]:
            bonds[..., axis] -= box[axis] * np.round(bonds[..., axis] / box[axis])
    return np.linalg.norm(bonds, axis=2).sum(axis=1)


def compute_chain_r_squared(
    mean_positions: np.ndarray,
    endpoint_bonds: np.ndarray,
    metadata: dict[str, str],
    chain_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    if mean_positions.ndim != 2 or mean_positions.shape[1] != 3:
        raise ValueError("Mean monomer positions must have shape (monomers, 3).")
    if endpoint_bonds.ndim != 2 or endpoint_bonds.shape[1] != 2:
        raise ValueError("Endpoint bonds must have shape (bonds, 2).")
    if chain_length < 2:
        raise ValueError("Chain length must be at least 2.")
    if len(endpoint_bonds) == 0:
        raise ValueError("No endpoint bonds were provided.")

    ordered_bonds = np.sort(endpoint_bonds, axis=1)
    chain_monomers = ordered_bonds[:, 0]
    crosslinkers = ordered_bonds[:, 1]
    chain_monomer_count = int(crosslinkers.min()) - 1
    if chain_monomer_count % chain_length:
        raise ValueError(
            "The chain-monomer range is not divisible by the configured "
            f"chain length ({chain_length})."
        )
    chain_count = chain_monomer_count // chain_length
    if (
        chain_count == 0
        or np.any(chain_monomers > chain_monomer_count)
        or np.any(crosslinkers <= chain_monomer_count)
        or np.any(crosslinkers > len(mean_positions))
    ):
        raise ValueError("Bond IDs do not separate chain monomers and crosslinkers.")

    endpoint_crosslinkers = np.full((chain_count, 2), -1, dtype=np.int64)
    for monomer_id, crosslinker_id in zip(chain_monomers, crosslinkers):
        chain_id, monomer_offset = divmod(int(monomer_id) - 1, chain_length)
        if monomer_offset == 0:
            endpoint_index = 0
        elif monomer_offset == chain_length - 1:
            endpoint_index = 1
        else:
            raise ValueError(
                f"Bonded monomer {monomer_id} is not at a chain endpoint."
            )
        if endpoint_crosslinkers[chain_id, endpoint_index] != -1:
            raise ValueError(
                f"Chain {chain_id + 1} has multiple bonds at one endpoint."
            )
        endpoint_crosslinkers[chain_id, endpoint_index] = crosslinker_id

    complete_chains = np.all(endpoint_crosslinkers >= 0, axis=1)
    complete_chain_count = int(np.count_nonzero(complete_chains))
    if complete_chain_count == 0:
        raise ValueError("No chains have bonds at both endpoints.")

    axes = ("x", "y", "z")
    box = np.array([float(metadata[f"box_{axis}"]) for axis in axes])
    periodic = np.array(
        [bool(int(metadata[f"periodic_{axis}"])) for axis in axes]
    )
    if np.any(box[periodic] <= 0):
        raise ValueError("Periodic box dimensions must be positive.")

    # Summing the N+1 averaged bond vectors telescopes to this endpoint vector.
    start_positions = mean_positions[endpoint_crosslinkers[complete_chains, 0] - 1]
    end_positions = mean_positions[endpoint_crosslinkers[complete_chains, 1] - 1]
    raw_vectors = end_positions - start_positions
    corrected_magnitudes = np.abs(raw_vectors)
    for axis in range(3):
        if periodic[axis]:
            over_half_box = corrected_magnitudes[:, axis] > box[axis] / 2
            while np.any(over_half_box):
                corrected_magnitudes[over_half_box, axis] -= box[axis]
                over_half_box = corrected_magnitudes[:, axis] > box[axis] / 2

    complete_vectors = np.sign(raw_vectors) * corrected_magnitudes
    complete_r_squared = (
        complete_vectors[:, 0] ** 2
        + complete_vectors[:, 1] ** 2
        + complete_vectors[:, 2] ** 2
    )
    chain_vectors = np.zeros((chain_count, 3), dtype=np.float64)
    chain_r_squared = np.zeros(chain_count, dtype=np.float64)
    chain_vectors[complete_chains] = complete_vectors
    chain_r_squared[complete_chains] = complete_r_squared

    # Contour length: sum of the magnitudes of the time-averaged bond vectors.
    contour = compute_contour_lengths(
        mean_positions,
        endpoint_crosslinkers,
        complete_chains,
        chain_length,
        box,
        periodic,
    )
    chain_contour_squared = np.zeros(chain_count, dtype=np.float64)
    chain_contour_squared[complete_chains] = contour**2

    chain_ids = np.arange(1, chain_count + 1)
    return (
        chain_ids,
        chain_vectors,
        chain_r_squared,
        chain_contour_squared,
        chain_count,
        complete_chain_count,
    )


def write_chain_r_squared(
    output_path: Path,
    chain_ids: np.ndarray,
    chain_vectors: np.ndarray,
    chain_r_squared: np.ndarray,
    frame_count: int | None,
    chain_length: int,
) -> None:
    if (
        chain_vectors.shape != (len(chain_r_squared), 3)
        or chain_ids.shape != chain_r_squared.shape
    ):
        raise ValueError(
            "Chain IDs, vectors, and squared distances have incompatible shapes."
        )

    output = np.column_stack(
        (chain_ids, chain_vectors, chain_r_squared)
    )
    frame_count_text = str(frame_count) if frame_count is not None else "unknown"
    np.savetxt(
        output_path,
        output,
        fmt=["%d"] + ["%.17g"] * 4,
        header=(
            "chain_id R_x R_y R_z r_j_squared; "
            f"chain_length={chain_length}; frames={frame_count_text}; "
            "minimum_image; zero_when_missing_endpoint_bonds"
        ),
    )
    log(f"Saved per-chain r_j^2 values to {output_path}.")


def infer_functionality(
    total_chain_count: int,
    monomer_count: int,
    chain_length: int,
) -> int:
    crosslinker_count = monomer_count - total_chain_count * chain_length
    if crosslinker_count <= 0:
        raise ValueError("Could not infer a positive crosslinker count.")
    functionality, remainder = divmod(2 * total_chain_count, crosslinker_count)
    if functionality <= 0 or remainder:
        raise ValueError(
            "The chain and crosslinker counts do not imply an integer "
            "network functionality."
        )
    return functionality


def get_correction_denominator(functionality: int, chain_length: int) -> float:
    with CORRECTION_DENOMINATORS_FILE.open(encoding="utf-8") as denominator_file:
        correction_denominators = json.load(denominator_file)
    try:
        denominator = float(
            correction_denominators[str(functionality)][str(chain_length)]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Missing or invalid correction denominator for f={functionality}, "
            f"N={chain_length} in {CORRECTION_DENOMINATORS_FILE}."
        ) from error
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(
            f"Correction denominator for f={functionality}, "
            f"N={chain_length} must be finite and positive."
        )
    return denominator


def bb_langevin_integral(x: np.ndarray) -> np.ndarray:
    """I(x) = integral_0^x of the BB inverse-Langevin approximation (no 1/b factor).

    Low branch  (x < BB_X0): A*tan(C*u) + D*u   -> -A/C*ln(cos(C*x)) + D*x^2/2
    High branch (x >= BB_X0): 1/(1-u)          -> continued from BB_X0 with -ln((1-x)/(1-X0))
    """
    x = np.asarray(x, dtype=np.float64)
    invalid = ~np.isfinite(x) | (x < 0) | (x >= 1)
    if np.any(invalid):
        raise ValueError(
            f"Normalized extensions must be finite and in [0, 1); "
            f"{int(np.count_nonzero(invalid))} chains violate this "
            f"(max x = {np.nanmax(x):.4f})."
        )

    def low(u):
        return -BB_A / BB_C * np.log(np.cos(BB_C * u)) + BB_D * u**2 / 2

    x_low = np.minimum(x, BB_X0)
    x_high = np.maximum(x, BB_X0)
    return np.where(
        x < BB_X0,
        low(x_low),
        low(BB_X0) - np.log((1.0 - x_high) / (1.0 - BB_X0)),
    )


def compute_gamma(
    chain_r_squared: np.ndarray,
    chain_contour_squared: np.ndarray,
    total_chain_count: int,
    functionality: int,
    chain_length: int,
) -> dict:
    for name, values in (
        ("r_j^2", chain_r_squared),
        ("contour^2", chain_contour_squared),
    ):
        if values.shape != (total_chain_count,):
            raise ValueError(f"{name} values must include every chain.")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{name} values must be finite and nonnegative.")
    if total_chain_count <= 0:
        raise ValueError("The total chain count must be positive.")
    if functionality <= 2:
        raise ValueError("gamma_ideal must be positive for functionality > 2.")
    # The contour length cannot be shorter than the end-to-end distance.
    if np.any(chain_contour_squared < chain_r_squared * (1 - 1e-9)):
        raise ValueError(
            "Contour length is shorter than the end-to-end distance for some chains."
        )

    denominator = get_correction_denominator(functionality, chain_length)
    segment_count = chain_length + 1
    # Reference size R_f^2; equivalent to g_bar * b^2 / denominator in the relaxation code.
    r_f_squared = segment_count * denominator
    # Maximum extension R_max = b (N + 1), the scale of the inverse Langevin function.
    r_max = relaxation.COMMON_RELAXATION_B * segment_count
    gamma_ideal = (functionality - 2) / functionality

    def estimators(r_squared: np.ndarray) -> tuple[float, float]:
        # Gaussian: eps_j = R_j^2 / R_f^2
        eps = r_squared / r_f_squared
        # Finite extensibility: integrate the BB force up to the extension and
        # normalise so that it reduces to R_j^2 / R_f^2 for small R_j.
        x = np.sqrt(r_squared) / r_max
        eps_bb = (2.0 / BB_SLOPE) * r_max**2 * bb_langevin_integral(x) / r_f_squared
        return (
            float(eps.sum() / total_chain_count),
            float(eps_bb.sum() / total_chain_count),
        )

    gamma_e2e, gamma_bb_e2e = estimators(chain_r_squared)
    # "RBO estimate": contour length + finite extensibility.
    gamma_contour, gamma_bb_contour = estimators(chain_contour_squared)

    return {
        "denominator": denominator,
        "r_f_squared": r_f_squared,
        "gamma_ideal": gamma_ideal,
        "gamma": gamma_contour,
        "gamma_over_ideal": gamma_contour / gamma_ideal,
        "gamma_bb_over_ideal": gamma_bb_contour / gamma_ideal,
        "gamma_e2e_over_ideal": gamma_e2e / gamma_ideal,
        "gamma_bb_e2e_over_ideal": gamma_bb_e2e / gamma_ideal,
    }


def load_avpos_data(
    avpos_path: Path,
    expected_monomer_count: int | None = None,
) -> np.ndarray:
    if not avpos_path.is_file():
        raise FileNotFoundError(f"Average-position file not found: {avpos_path}")

    data = np.loadtxt(avpos_path, skiprows=1, ndmin=2)
    if data.shape[1] != 7:
        raise ValueError(
            f"Expected 7 columns in {avpos_path}; found {data.shape[1]}."
        )
    if expected_monomer_count is not None and len(data) != expected_monomer_count:
        raise ValueError(
            f"Expected {expected_monomer_count:,} monomer rows in {avpos_path}; "
            f"found {len(data):,}."
        )
    expected_ids = np.arange(1, len(data) + 1)
    if not np.array_equal(data[:, 0], expected_ids):
        raise ValueError(
            "avpos monomer IDs must be in order from 1 through "
            f"{len(data):,}."
        )
    return data


def read_avpos_frame_count(avpos_path: Path) -> int | None:
    with avpos_path.open("rb") as source:
        first_line = source.readline()
    match = AVPOS_FRAME_COUNT_RE.search(first_line)
    return int(match.group(1)) if match else None


def write_gamma_output(
    output_path: Path,
    functionality: int,
    chain_length: int,
    total_chain_count: int,
    frame_count: int | None,
    result: dict,
) -> None:
    output = np.array(
        [[
            functionality,
            chain_length,
            chain_length + 1,
            result["denominator"],
            result["r_f_squared"],
            total_chain_count,
            frame_count if frame_count is not None else -1,
            result["gamma"],
            result["gamma_ideal"],
            result["gamma_over_ideal"],
            result["gamma_bb_over_ideal"],
            result["gamma_e2e_over_ideal"],
            result["gamma_bb_e2e_over_ideal"],
        ]],
        dtype=np.float64,
    )
    np.savetxt(
        output_path,
        output,
        fmt=["%d", "%d", "%d", "%.17g", "%.17g", "%d", "%d"] + ["%.17g"] * 6,
        header=(
            "functionality chain_length segment_count correction_denominator "
            "r_f_squared chain_count frame_count(-1=unknown) gamma(contour) "
            "gamma_ideal gamma_over_gamma_ideal(contour) "
            "gamma_bb_over_gamma_ideal(contour+FE=RBO_estimate) "
            "gamma_e2e_over_gamma_ideal gamma_bb_e2e_over_gamma_ideal"
        ),
    )
    log(f"Saved gamma to {output_path}.")


def compare_to_avpos(
    avpos_path: Path,
    monomer_count: int,
    frame_count: int,
    mean: np.ndarray,
    m2: np.ndarray,
) -> None:
    reference = load_avpos_data(avpos_path, monomer_count)

    target_mean = reference[:, 1:4]
    target_std = reference[:, 4:7]
    variance_divisors = {
        "population": frame_count,
        "sample": frame_count - 1,
    }

    mean_error = np.abs(mean - target_mean)
    log(
        f"Per-frame-COM-centered mean: max abs error "
        f"{mean_error.max():.8g}; rows differing by >1e-6: "
        f"{np.count_nonzero(np.any(mean_error > 1e-6, axis=1)):,}.",
    )
    for std_kind, divisor in variance_divisors.items():
        calculated_std = np.sqrt(m2 / divisor)
        std_error = np.abs(calculated_std - target_std)
        log(
            f"Per-frame-COM-centered {std_kind} std: max abs error "
            f"{std_error.max():.8g}; rows differing by >1e-6: "
            f"{np.count_nonzero(np.any(std_error > 1e-6, axis=1)):,}.",
        )


def main(
    snapshot_path: Path = SNAPSHOT_FILE,
    output_dir: Path | None = None,
    chain_length: int = CHAIN_LENGTH,
    functionality: int | None = None,
    frame_count: int | None = None,
    avpos_path: Path | None = None,
) -> None:
    if chain_length < 2:
        raise ValueError("Chain length must be at least 2.")
    if frame_count is not None and frame_count <= 0:
        raise ValueError("Frame count must be positive when specified.")
    if avpos_path is not None and not avpos_path.is_file():
        raise FileNotFoundError(f"Average-position file not found: {avpos_path}")
    if output_dir is None:
        output_dir = snapshot_path.resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    avpos_file = avpos_path or output_dir / AVPOS_FILE.name
    if (
        avpos_path is None
        and not avpos_file.is_file()
        and (snapshot_path.resolve().parent / AVPOS_FILE.name).is_file()
    ):
        avpos_file = snapshot_path.resolve().parent / AVPOS_FILE.name
    avpos_output_file = output_dir / AVPOS_OUTPUT_FILE.name
    rj2_output_file = output_dir / RJ2_OUTPUT_FILE.name
    gamma_output_file = output_dir / GAMMA_OUTPUT_FILE.name

    log(f"Starting RBO analysis of {snapshot_path}.")
    using_existing_avpos = avpos_file.is_file()
    if using_existing_avpos:
        log(
            f"Found {avpos_file}; loading its mean positions and skipping "
            "full trajectory decoding."
        )
        metadata, bonds, monomer_count, bond_section_count = read_bfm_topology(
            snapshot_path
        )
        avpos_data = load_avpos_data(avpos_file, monomer_count)
        centered_mean = avpos_data[:, 1:4]
        avpos_frame_count = read_avpos_frame_count(avpos_file)
        if frame_count is None:
            frame_count = avpos_frame_count
        elif avpos_frame_count is not None and frame_count != avpos_frame_count:
            raise ValueError(
                f"Specified frame count {frame_count} does not match the "
                f"{avpos_frame_count} frames recorded in {avpos_file}."
            )
    else:
        log(
            f"No {avpos_file.name} found; decoding the full trajectory to "
            "calculate average positions."
        )
        (
            header,
            metadata,
            bonds,
            centered_mean,
            centered_m2,
            monomer_count,
            parsed_frame_count,
            bond_section_count,
        ) = read_bfm_file(snapshot_path)
        if frame_count is not None and frame_count != parsed_frame_count:
            raise ValueError(
                f"Specified frame count {frame_count} does not match the "
                f"{parsed_frame_count} frames in {snapshot_path}."
            )
        frame_count = parsed_frame_count
        print(f"\nHeader from {snapshot_path.name}:")
        print("\n".join(header))
        write_avpos_output(
            avpos_output_file,
            monomer_count,
            frame_count,
            centered_mean,
            centered_m2,
        )

    bonds_per_section = len(bonds) // bond_section_count
    log(
        f"Validated {len(bonds):,} bond rows across {bond_section_count} "
        f"identical sections ({bonds_per_section:,} rows each)."
    )
    log(f"Metadata: {metadata}")
    (
        chain_ids,
        chain_vectors,
        chain_r_squared,
        chain_contour_squared,
        total_chain_count,
        complete_chain_count,
    ) = compute_chain_r_squared(
        centered_mean,
        bonds[:bonds_per_section],
        metadata,
        chain_length,
    )
    log(
        f"Computed r_j^2 for {complete_chain_count:,} of {total_chain_count:,} "
        "chains with bonds at both endpoints; other chains remain zero."
    )
    write_chain_r_squared(
        rj2_output_file,
        chain_ids,
        chain_vectors,
        chain_r_squared,
        frame_count,
        chain_length,
    )
    if functionality is None:
        functionality = infer_functionality(
            total_chain_count,
            monomer_count,
            chain_length,
        )
    result = compute_gamma(
        chain_r_squared,
        chain_contour_squared,
        total_chain_count,
        functionality,
        chain_length,
    )
    write_gamma_output(
        gamma_output_file,
        functionality,
        chain_length,
        total_chain_count,
        frame_count,
        result,
    )
    log(
        f"Network f={functionality}, chain_length={chain_length}, "
        f"N={chain_length + 1}, "
        f"correction denominator={result['denominator']:g}, "
        f"r_f^2={result['r_f_squared']:g}, gamma={result['gamma']:.12g}, "
        f"gamma_ideal={result['gamma_ideal']:.12g}, "
        f"gamma/gamma_ideal={result['gamma_over_ideal']:.12g}, "
        f"gamma_bb/gamma_ideal={result['gamma_bb_over_ideal']:.12g}, "
        f"gamma_bb/gamma={result['gamma_bb_over_ideal'] / result['gamma_over_ideal']:.6g}, "
        f"e2e gamma/gamma_ideal={result['gamma_e2e_over_ideal']:.12g}, "
        f"e2e gamma_bb/gamma_ideal={result['gamma_bb_e2e_over_ideal']:.12g}, "
        f"frames={frame_count if frame_count is not None else 'unknown'}."
    )
    if using_existing_avpos:
        log("Reference comparison skipped because avpos.dat provided the means.")
    elif avpos_file.is_file():
        compare_to_avpos(
            avpos_file,
            monomer_count,
            frame_count,
            centered_mean,
            centered_m2,
        )
    else:
        log(f"Reference comparison skipped; file not found: {avpos_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute per-chain r_j^2 and corrected network gamma."
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=SNAPSHOT_FILE,
        help="BFM snapshot file (default: Snapshots1.bfm beside this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for generated files (default: snapshot directory).",
    )
    parser.add_argument(
        "--chain-length",
        type=int,
        default=CHAIN_LENGTH,
        help=f"Monomers per linear chain (default: {CHAIN_LENGTH}).",
    )
    parser.add_argument(
        "--functionality",
        type=int,
        help="Crosslink functionality; inferred from system counts if omitted.",
    )
    parser.add_argument(
        "--frame-count",
        type=int,
        help="Frame count for metadata when avpos.dat does not record it.",
    )
    parser.add_argument(
        "--avpos",
        type=Path,
        help="Average-position file (default: avpos.dat beside the snapshot).",
    )
    arguments = parser.parse_args()
    main(
        arguments.snapshot,
        arguments.output_dir,
        arguments.chain_length,
        arguments.functionality,
        arguments.frame_count,
        arguments.avpos,
    )