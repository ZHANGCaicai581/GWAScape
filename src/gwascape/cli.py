"""Small public CLI; numerical work remains in the research implementation."""
import argparse
import json
import sys

from . import __version__


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Retain the original public invocation.
    if argv and argv[0] == "--config":
        argv.insert(0, "run")
    if argv and argv[0] == "figures":
        from gwas2spatial_v2.visualization import main as figures_main
        figures_main(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="gwascape", description="Map trait-associated expression across spatial scales."
    )
    parser.add_argument("--version", action="version", version=f"GWAScape {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [("run", "Analyze one section"), ("check", "Check inputs without fitting or writing results")]:
        cmd = sub.add_parser(command, help=help_text)
        cmd.add_argument("--config", required=True, help="Path to a YAML configuration")
    sub.add_parser("figures", help="Plot a completed analysis (see figures --help)")
    demo = sub.add_parser("demo", help="Generate and run a small synthetic example")
    demo.add_argument("--output", default="gwascape-demo", help="New or empty directory")
    demo.add_argument("--prepare-only", action="store_true", help="Write inputs and config only")
    demo.add_argument("--no-figures", action="store_true", help="Run analysis without plots")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            from .validation import check_inputs
            print(json.dumps(check_inputs(args.config), indent=2))
        elif args.command == "run":
            from . import run
            run(args.config)
        elif args.command == "demo":
            from .demo import make_demo
            path = make_demo(args.output)
            print(f"Synthetic inputs: {path}", flush=True)
            if not args.prepare_only:
                from . import run
                run(path)
                if not args.no_figures:
                    from gwas2spatial_v2.visualization import run_figure_pipeline
                    run_figure_pipeline(path.parent / "results" / "toy")
                print(f"Demo results: {path.parent / 'results' / 'toy'}")
            print("The 99-control demo checks execution; it is not a scientific benchmark.")
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"gwascape: {exc}\n")


if __name__ == "__main__":
    main()
