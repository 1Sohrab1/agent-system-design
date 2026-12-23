"""Allow running the CLI with ``python -m study_agent``."""

from study_agent.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
