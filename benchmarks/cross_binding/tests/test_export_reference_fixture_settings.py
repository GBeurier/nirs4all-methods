import gzip
import json
from hashlib import sha256

from benchmarks.cross_binding.export_reference_fixture_settings import export


def test_settings_are_joined_by_fixture_and_measured_reference(tmp_path):
    campaign = tmp_path / "campaign.json.gz"
    scope = {
        "method": "test.pls",
        "scenario": "wide",
        "fixture_sha256": "a" * 64,
        "runs": [
            {"implementation": "example.PLS (double precision)", "role": "reference"}
        ],
    }
    campaign.write_bytes(gzip.compress(json.dumps({"scopes": [scope]}).encode()))

    def route(name, digest, operator, params):
        recipe = {
            "pipeline": [
                {"id": "folds", "operator": "split", "params": {"seed": 1}},
                {"id": "learner", "operator": operator, "params": params},
            ]
        }
        source = json.dumps(recipe).encode()
        checksum = sha256(source).hexdigest()
        path = f"{checksum}.json"
        (tmp_path / path).write_bytes(source)
        return {
            "route": name,
            "recipe": {"path": path, "sha256": checksum},
            "dataset": {"sha256": digest},
        }

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scenarios": [
                    {
                        **scope,
                        "routes": [
                            route(
                                "methods",
                                "a" * 64,
                                "n4m.PLS",
                                {"components": 4, "fold_ids": [1, 0]},
                            ),
                            route(
                                "reference",
                                "a" * 64,
                                "example.PLS",
                                {"n_components": 4, "scale": False},
                            ),
                            route(
                                "reference",
                                "a" * 64,
                                "another.PLS",
                                {"n_components": 8},
                            ),
                            route(
                                "reference",
                                "b" * 64,
                                "example.PLS",
                                {"n_components": 9},
                            ),
                        ],
                    }
                ]
            }
        )
    )

    assert export(campaign, [manifest]) == {
        "test.pls": {
            "wide": {
                "fixture_sha256": "a" * 64,
                "native": {"components": 4},
                "reference": {
                    "example.PLS (double precision)": {
                        "n_components": 4,
                        "scale": False,
                    }
                },
            }
        },
    }
