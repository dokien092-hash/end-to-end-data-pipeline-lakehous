from __future__ import annotations

# Streamlit entrypoint.
# Keeping this file at `serving/dashboard.py` matches how docker-compose and `start.sh` run the UI.

from pages.dashboard import main


if __name__ == "__main__":
    main()

