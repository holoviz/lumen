"""
Import the demo's dashboards (dashboards/*.yaml) into dashboards.db, the store
``lumen serve --flowdash`` and ``serve.py`` read in this folder. A dashboard
already there, and maybe edited since, is left alone; ``--reset`` replaces it.

    python seed.py [--owner ana] [--reset]
"""
import argparse

from pathlib import Path

from panel_flowdash import DashboardModel, DashboardStore, Permission
from panel_flowdash.agent import dashboard_from_yaml

HERE = Path(__file__).parent

# Analysts edit every demo dashboard and everyone else may view them, except the
# weather and fleet dashboard, which reads data only analysts may see.
SHARING = {
    "weather-and-fleet": Permission.from_spec(allow_groups=["analysts"], allow_edit_groups=["analysts"]),
}
DEFAULT_SHARING = Permission.from_spec(allow_edit_groups=["analysts"])


def seed(store: DashboardStore, owner: str, reset: bool = False) -> list[str]:
    imported = []
    for path in sorted((HERE / "dashboards").glob("*.yaml")):
        dashboard_id = path.stem
        existing = store.find_by_id_or_title(dashboard_id)
        # The lookup falls back to titles; only a dashboard with this id is the demo's.
        if existing is not None and existing.dashboard_id == dashboard_id:
            if not reset:
                continue
            store.delete_dashboard(existing.user_id, existing.dashboard_id)
        data = dashboard_from_yaml(path.read_text(encoding="utf-8"))
        model = DashboardModel.from_dict({**data, "dashboard_id": dashboard_id, "user_id": owner})
        model.permission = SHARING.get(dashboard_id, DEFAULT_SHARING)
        store.save_dashboard(model)
        imported.append(dashboard_id)
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--owner", default="ana", help="Who owns the dashboards: the user who signs in, or your account without sign-in.")
    parser.add_argument("--db", default=str(HERE / "dashboards.db"))
    parser.add_argument("--reset", action="store_true", help="Replace dashboards already in the store.")
    args = parser.parse_args()
    for dashboard_id in seed(DashboardStore(args.db), args.owner, args.reset):
        print(f"Imported {dashboard_id}")  # noqa: T201


if __name__ == "__main__":
    main()
