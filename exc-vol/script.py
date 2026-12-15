from datetime import datetime
import re
from pathlib import Path
from time import monotonic
from typing import Callable

import numpy as np


SNAPSHOT_FILE = Path(__file__).resolve().parent / "Snapshots1.bfm"
AVPOS_FILE = Path(__file__).with_name("avpos.dat")
AVPOS_OUTPUT_FILE = Path(__file__).with_name("avpos_from_snapshots.dat")
PROGRESS_INTERVAL_FRAMES = 100

HEADER_RE = re.compile(rb"^#?!\s*([^=]+?)\s*=\s*(.*?)\s*$")
BOND_RE = re.compile(rb"^\s*(\d+)\s+(\d+)\s*$")
VECTOR_RE = re.compile(rb"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+):(\d+)\s*$")
POSITION_PREFIX_RE = re.compile(rb"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)")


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


def compare_to_avpos(
    avpos_path: Path,
    monomer_count: int,
    frame_count: int,
    mean: np.ndarray,
    m2: np.ndarray,
) -> None:
    if not avpos_path.is_file():
        raise FileNotFoundError(f"Reference average-position file not found: {avpos_path}")

    reference = np.loadtxt(avpos_path, skiprows=1, ndmin=2)
    if reference.shape != (monomer_count, 7):
        raise ValueError(
            f"Expected {monomer_count:,} rows and 7 columns in {avpos_path}; "
            f"found {reference.shape}."
        )

    expected_ids = np.arange(1, monomer_count + 1)
    if not np.array_equal(reference[:, 0], expected_ids):
        raise ValueError(
            "avpos monomer IDs must be in order from 1 through "
            f"{monomer_count:,}."
        )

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


def main() -> None:
    log("Starting snapshot-to-avpos analysis.")
    (
        header,
        metadata,
        bonds,
        centered_mean,
        centered_m2,
        monomer_count,
        frame_count,
        bond_section_count,
    ) = read_bfm_file(SNAPSHOT_FILE)

    print(f"\nHeader from {SNAPSHOT_FILE.name}:")
    print("\n".join(header))
    bonds_per_section = len(bonds) // bond_section_count
    log(
        f"Validated {len(bonds):,} bond rows across {bond_section_count} "
        f"identical sections ({bonds_per_section:,} rows each)."
    )
    log(f"Metadata: {metadata}")
    write_avpos_output(
        AVPOS_OUTPUT_FILE,
        monomer_count,
        frame_count,
        centered_mean,
        centered_m2,
    )
    if AVPOS_FILE.is_file():
        compare_to_avpos(
            AVPOS_FILE,
            monomer_count,
            frame_count,
            centered_mean,
            centered_m2,
        )
    else:
        log(
            f"Reference comparison skipped; file not found: {AVPOS_FILE}"
        )


if __name__ == "__main__":
    main()
