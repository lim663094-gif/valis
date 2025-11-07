"""Register two `.qptiff` whole-slide images using VALIS.

This script expects that the two slides are located in the same directory and
uses VALIS' default rigid + non-rigid workflow to align them. The aligned slides
are written to an output directory as OME-TIFF files.  The VALIS registrar is
also pickled to disk and can be reused to warp additional data, and an optional
transform export can summarize the rigid matrices and non-rigid displacement
fields for each slide.

Example
-------
    python register_two_qptiff.py /path/to/slide_a.qptiff /path/to/slide_b.qptiff \
        --results ./valis_results --crop overlap --transform-output ./transforms
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from valis import registration


def _validate_slide_paths(slide_paths: Iterable[Path]) -> list[Path]:
    """Return validated slide paths ensuring they share the same parent."""
    resolved_paths = [path.expanduser().resolve() for path in slide_paths]

    if len(resolved_paths) != 2:
        msg = "Exactly two slide paths must be provided."
        raise ValueError(msg)

    first_parent = resolved_paths[0].parent

    for path in resolved_paths:
        if not path.exists():
            msg = f"Slide not found: {path}"
            raise FileNotFoundError(msg)
        if path.suffix.lower() != ".qptiff":
            msg = f"Expected a .qptiff file, got: {path}"
            raise ValueError(msg)
        if path.parent != first_parent:
            msg = "Both slides must be located in the same directory."
            raise ValueError(msg)

    return resolved_paths


def _export_transform_data(registrar: registration.Valis, transform_dir: Path) -> Path:
    """Persist rigid matrices and non-rigid displacement fields for each slide.

    Parameters
    ----------
    registrar:
        Completed :class:`valis.registration.Valis` object containing the
        registration results.
    transform_dir:
        Directory where transform outputs should be stored.

    Returns
    -------
    Path
        Path to the JSON summary describing all saved transforms.
    """

    transform_dir.mkdir(parents=True, exist_ok=True)

    registrar_pickle = getattr(registrar, "reg_f", None)
    summary_csv = Path(registrar.data_dir) / f"{registrar.name}_summary.csv"

    summary = {
        "registrar_pickle": str(Path(registrar_pickle).resolve()) if registrar_pickle else None,
        "summary_csv": str(summary_csv.resolve()),
        "slides": {},
    }

    for slide_name, slide_obj in registrar.slide_dict.items():
        slide_info: dict[str, object] = {
            "stack_index": slide_obj.stack_idx,
            "is_reference": slide_obj.stack_idx == registrar.reference_img_idx,
            "rigid_transform": slide_obj.M.tolist() if slide_obj.M is not None else None,
        }

        displacement_info: dict[str, object] | None = None
        if slide_obj.stored_dxdy:
            bk_path, fwd_path = slide_obj.get_displacement_f()
            displacement_info = {
                "backward": str(Path(bk_path).resolve()),
                "forward": str(Path(fwd_path).resolve()),
                "stored_by_valis": True,
            }
        else:
            bk_dxdy = getattr(slide_obj, "_bk_dxdy_np", None)
            fwd_dxdy = getattr(slide_obj, "_fwd_dxdy_np", None)
            if bk_dxdy is None or fwd_dxdy is None:
                bk_dxdy = slide_obj.bk_dxdy
                fwd_dxdy = slide_obj.fwd_dxdy

            if bk_dxdy is not None and fwd_dxdy is not None:
                bk_path = transform_dir / f"{slide_name}_bk_dxdy.npz"
                fwd_path = transform_dir / f"{slide_name}_fwd_dxdy.npz"
                np.savez_compressed(bk_path, data=np.asarray(bk_dxdy))
                np.savez_compressed(fwd_path, data=np.asarray(fwd_dxdy))
                displacement_info = {
                    "backward": str(bk_path.resolve()),
                    "forward": str(fwd_path.resolve()),
                    "stored_by_valis": False,
                }

        if displacement_info is not None:
            slide_info["non_rigid_displacements"] = displacement_info

        summary["slides"][slide_name] = slide_info

    summary_path = transform_dir / "transforms.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "slides",
        metavar="SLIDE",
        nargs=2,
        type=Path,
        help="Paths to the two .qptiff slides that should be registered.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("./valis_qptiff_registration"),
        help="Directory where intermediate registration outputs should be written.",
    )
    parser.add_argument(
        "--registered-output",
        type=Path,
        default=None,
        help=(
            "Destination directory for the warped OME-TIFF slides. Defaults to "
            "'<results>/registered_slides'."
        ),
    )
    parser.add_argument(
        "--crop",
        choices=("overlap", "reference", "full"),
        default="overlap",
        help="Cropping strategy to use when saving the registered slides.",
    )
    parser.add_argument(
        "--max-processed-image-dim",
        type=int,
        default=2048,
        help=(
            "Maximum width/height (in pixels) of the processed images used for "
            "registration. Increase for finer alignment at the cost of memory."
        ),
    )
    parser.add_argument(
        "--imgs-ordered",
        action="store_true",
        help="Set if the input slides are already in the correct serial order.",
    )
    parser.add_argument(
        "--transform-output",
        type=Path,
        default=None,
        help=(
            "Directory where rigid/non-rigid transforms should be exported. "
            "A summary JSON file is always written here; displacement fields are "
            "saved as NPZ files when VALIS does not already store them as TIFFs."
        ),
    )

    args = parser.parse_args()

    slide_paths = _validate_slide_paths(args.slides)
    slide_src_dir = slide_paths[0].parent

    results_dst_dir = args.results.expanduser().resolve()
    results_dst_dir.mkdir(parents=True, exist_ok=True)

    registered_slide_dst_dir = (
        args.registered_output.expanduser().resolve()
        if args.registered_output is not None
        else results_dst_dir / "registered_slides"
    )
    registered_slide_dst_dir.mkdir(parents=True, exist_ok=True)

    registrar = registration.Valis(
        slide_src_dir=str(slide_src_dir),
        results_dst_dir=str(results_dst_dir),
        max_processed_image_dim_px=args.max_processed_image_dim,
        imgs_ordered=args.imgs_ordered,
    )

    try:
        rigid_registrar, non_rigid_registrar, error_df = registrar.register()

        if rigid_registrar is None:
            msg = "Registration failed. Check the console output for details."
            raise RuntimeError(msg)

        print("Rigid registrar:", type(rigid_registrar).__name__)
        print("Non-rigid registrar:", type(non_rigid_registrar).__name__)
        print("Registration error summary:\n", error_df)

        registrar.warp_and_save_slides(
            str(registered_slide_dst_dir),
            crop=args.crop,
        )

        if args.transform_output is not None:
            transform_dir = args.transform_output.expanduser().resolve()
            summary_path = _export_transform_data(registrar, transform_dir)
            print(f"Transform summary written to: {summary_path}")
    finally:
        registration.kill_jvm()


if __name__ == "__main__":
    main()
