# Licensing

This repository is dual-licensed by content type.

| Content | Paths | License |
|---------|-------|---------|
| Code | `src/`, `scripts/`, `tests/`, `Makefile` | MIT, see [LICENSE](LICENSE) |
| Documentation, annotator guide, and demo media | `README.md`, `config/schema.md`, `.env.example`, `assets/grasp_sim.gif`, `assets/grasp_sim.mp4` | CC BY 4.0, see [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0) |
| Downloaded dataset content | BridgeData V2, Open X-Embodiment `jaco_play` | Not redistributed here; under their own licenses |

Copyright (c) 2026 Jaiveer Bassi for the first two rows.

No labelled frames or exported COCO file are committed. Files under `data/`
(including downloaded datasets, extracted frames, and generated exports) are
git-ignored; the downloaded datasets remain under their original terms. The
checksum files under `scripts/` are part of the code tooling (MIT), while the
digests they contain describe third-party downloads.
