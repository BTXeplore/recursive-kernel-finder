"""Repository launcher. Run python -m rkf from a checkout. No installation required."""
from pathlib import Path
import sys


if __name__ == "__main__":
    # Keep the wire encoding stable on Windows even when a pipe defaults to GBK.
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    # The original modules import one another relative to KernelFinder. Keep this
    # process-local and preserve the caller's cwd for every user-supplied path.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "outputs" / "KernelFinder"))
    if sys.argv[1:2] == ["finder"]:
        import finder
        sys.argv[:2] = ["python -m rkf finder"]
        try:
            finder.main()
        except (ValueError, OSError) as exc:
            sys.exit(str(exc))
    else:
        from cerebellum.cli import main
        raise SystemExit(main(sys.argv[1:] or ["guide"], prog="python -m rkf"))
