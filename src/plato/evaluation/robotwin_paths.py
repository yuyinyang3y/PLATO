"""Set the RoboTwin import path before environment registration."""

from __future__ import annotations

import os
import sys


def prepare_robotwin_import_context(robotwin_path: str) -> None:
    """Put the RoboTwin checkout on ``sys.path`` and chdir for asset lookup.

    Inserts ``<robotwin_path>`` and ``<robotwin_path>/policy`` onto ``sys.path``
    so the vanilla ``envs`` package imports. If the current working directory has
    no ``assets/objects/objaverse/list.json`` but the RoboTwin tree does, chdir
    into the tree so RoboTwin's relative asset paths resolve.
    """
    robotwin_path = os.path.abspath(robotwin_path)
    for part in ("description/utils", "envs/curobo/src"):
        sys.path.insert(0, os.path.join(robotwin_path, part))
    policy_path = os.path.join(robotwin_path, "policy")
    if robotwin_path not in sys.path:
        sys.path.insert(0, robotwin_path)
    if os.path.isdir(policy_path) and policy_path not in sys.path:
        sys.path.insert(0, policy_path)

    cwd_assets = os.path.join(
        os.getcwd(), "assets", "objects", "objaverse", "list.json"
    )
    robotwin_assets = os.path.join(
        robotwin_path, "assets", "objects", "objaverse", "list.json"
    )
    if not os.path.exists(cwd_assets) and os.path.exists(robotwin_assets):
        os.chdir(robotwin_path)
