import matplotlib

from _scripts.run_clique_study import run_hierarchy_study
from _scripts.run_examples import run_example
from _scripts.run_tightness_study import (
    plot_accuracy_study_all,
    plot_success_study_all,
    run_tightness_study,
)
from _scripts.run_time_study import run_time_study

DEBUG = True
OVERWRITE = True
HEADLESS = True
RESULTS_DIR = "_results_sparsity"

if __name__ == "__main__":
    from argparse import ArgumentParser, BooleanOptionalAction

    parser = ArgumentParser(
        "Run experiments; use --no-overwrite to reuse existing study results."
    )
    parser.add_argument(
        "-w",
        "--overwrite",
        action=BooleanOptionalAction,
        default=OVERWRITE,
        help="regenerate results (enabled by default; use --no-overwrite to reuse results)",
    )
    parser.add_argument(
        "-d",
        "--directory",
        default=RESULTS_DIR,
        help="results directory",
    )
    parser.add_argument(
        "-g",
        "--debug",
        action="store_true",
        default=DEBUG,
        help="run in debug mode",
    )
    parser.add_argument(
        "--range-only",
        action=BooleanOptionalAction,
        default=True,
        help="include range-only experiments (default: enabled)",
    )
    parser.add_argument(
        "--matrix-weighted",
        action=BooleanOptionalAction,
        default=True,
        help="include matrix-weighted experiments (default: enabled)",
    )
    args = parser.parse_args()
    if not args.range_only and not args.matrix_weighted:
        parser.error("at least one of --range-only or --matrix-weighted must be enabled")

    debug = args.debug
    results_dir = args.directory
    overwrite = args.overwrite
    include_range_only = args.range_only
    include_matrix_weighted = args.matrix_weighted

    debug_run_passed = False
    try:
        print("========== running examples ===========")
        n_landmarks = 3 if debug else 8
        if include_range_only:
            run_example(results_dir, "exampleRO", n_landmarks=n_landmarks)
        if include_matrix_weighted:
            run_example(results_dir, "exampleMW", n_landmarks=n_landmarks)

        print("========== running tightness study ===========")
        run_tightness_study(
            results_dir,
            overwrite=overwrite,
            debug=debug,
            include_range_only=include_range_only,
            include_matrix_weighted=include_matrix_weighted,
        )
        print("========== plotting accuracy study ===========")
        plot_accuracy_study_all(
            results_dir,
            debug=debug,
            include_range_only=include_range_only,
            include_matrix_weighted=include_matrix_weighted,
        )

        print("========== running timing study ===========")
        run_time_study(
            results_dir,
            overwrite=overwrite,
            debug=debug,
            include_range_only=include_range_only,
            include_matrix_weighted=include_matrix_weighted,
        )
        print("done")
        debug_run_passed = True
    finally:
        if debug:
            status = (
                "PASSED: all debug stages and plot generation completed"
                if debug_run_passed
                else "FAILED: see the error above"
            )
            print(f"DEBUG RUN {status}")
