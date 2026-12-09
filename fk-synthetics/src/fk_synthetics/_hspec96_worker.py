"""
Child-process entry point for HSpec96.run_hspec(isolated=True).

    CPS_ARGV="hspec96 [flags]" python -m fk_synthetics._hspec96_worker

Runs in the working directory (hspec96.dat there) in its own interpreter,
so a Fortran STOP never reaches the calling process.
"""
import sys


def main() -> int:
    from fk_synthetics import _hspec96
    _hspec96.hspec96_main()
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
