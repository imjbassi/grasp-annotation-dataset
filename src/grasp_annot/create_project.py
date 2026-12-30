"""Provision a Labelbox project + ontology for grasp annotation.

Idempotent-ish: if an ontology or project with the configured name already
exists it is reused instead of duplicated, so re-running is safe.

Usage
-----
    python -m grasp_annot.create_project
"""

from __future__ import annotations

import sys

from .config import Settings
from .ontology import build_ontology


def _find_existing_ontology(client, name: str):
    for onto in client.get_ontologies(name):
        if onto.name == name:
            return onto
    return None


def _find_existing_project(client, name: str):
    """Return the accessible project called ``name``, or None.

    We filter client-side instead of importing the SDK's ``Project`` query
    expression so this helper (and the offline tests around it) does not need
    the Labelbox package installed; ``client.get_projects()`` with no ``where``
    is supported by the pinned 6.x SDK.
    """
    for proj in client.get_projects():
        if getattr(proj, "name", None) == name:
            return proj
    return None


def create_project(settings: Settings, client=None) -> dict:
    """Create (or reuse) the ontology and project. Returns their ids.

    ``client`` can be injected by tests; in normal use a Labelbox client is
    created from ``settings.api_key``. The SDK is imported lazily only when
    something actually has to be created, so the reuse path is testable
    offline.
    """
    if client is None:
        import labelbox as lb

        client = lb.Client(api_key=settings.api_key)

    ontology = _find_existing_ontology(client, settings.ontology_name)
    if ontology is None:
        import labelbox as lb

        ontology = client.create_ontology(
            name=settings.ontology_name,
            normalized=build_ontology().asdict(),
            media_type=lb.MediaType.Image,
        )
        print(f"[create] ontology '{ontology.name}' ({ontology.uid})")
    else:
        print(f"[reuse]  ontology '{ontology.name}' ({ontology.uid})")

    project = _find_existing_project(client, settings.project_name)
    if project is None:
        import labelbox as lb

        project = client.create_project(
            name=settings.project_name,
            media_type=lb.MediaType.Image,
            description=(
                "Robot manipulation grasp annotation: grasp events (bbox), "
                "object contacts (keypoint), and per-frame failure modes."
            ),
        )
        project.connect_ontology(ontology)
        print(f"[create] project  '{project.name}' ({project.uid})")
    else:
        print(f"[reuse]  project  '{project.name}' ({project.uid})")

    print("\nOpen it in the app:")
    print(f"  https://app.labelbox.com/projects/{project.uid}")
    return {"project_id": project.uid, "ontology_id": ontology.uid}


def main() -> int:
    settings = Settings.from_env()
    create_project(settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
