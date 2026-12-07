"""Command line: t2p synth | train | evaluate | serve | openapi."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _synth(a: argparse.Namespace) -> None:
    from t2p.synth import SynthConfig, generate
    from t2p.synth.photos import write_demo_photos

    ds = generate(SynthConfig(n_subjects=a.subjects, days=a.days, seed=a.seed, start=a.start))
    ds.save(a.out)
    photos = write_demo_photos(Path(a.out) / "photos", n=a.photos, seed=a.seed)
    print(
        f"Wrote {len(ds.subjects)} subjects, {len(ds.cgm)} CGM readings, {len(ds.meals)} "
        f"logged meals and {len(photos)} demo photos to {a.out}"
    )


def _train(a: argparse.Namespace) -> None:
    from t2p.data import load_canonical
    from t2p.ml.pipeline import TrainConfig, format_report, train

    cfg = TrainConfig(name=a.name)
    if a.config:
        import yaml

        raw = yaml.safe_load(Path(a.config).read_text()) or {}
        if "candidates" in raw:
            raw["candidates"] = tuple(raw["candidates"])
        cfg = TrainConfig(**{**{"name": a.name}, **raw})
    res = train(load_canonical(a.data), a.models, cfg)
    print(format_report(res))
    print(f"\nSaved and activated: {res['artifact']}")


def _evaluate(a: argparse.Namespace) -> None:
    from t2p.ml.pipeline import format_report
    from t2p.ml.registry import load_model

    m = load_model(a.models, a.name)
    print(f"{m.name} {m.version} ({m.model.kind})\n")
    print(format_report(m.metrics))


def _serve(a: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("t2p.api.app:app", factory=True, host=a.host, port=a.port, reload=a.reload)


def _openapi(a: argparse.Namespace) -> None:
    from t2p.api.app import create_app

    spec = create_app().openapi()
    text = json.dumps(spec, indent=2)
    if a.out == "-":
        sys.stdout.write(text + "\n")
    else:
        Path(a.out).write_text(text + "\n")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="t2p", description="Type2predict (educational only)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate synthetic canonical data + demo photos")
    s.add_argument("--subjects", type=int, default=20)
    s.add_argument("--days", type=int, default=28)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--start", default="2026-01-05")
    s.add_argument("--photos", type=int, default=12)
    s.add_argument("--out", default="data/synthetic")
    s.set_defaults(func=_synth)

    t = sub.add_parser("train", help="train, calibrate, evaluate and register a model")
    t.add_argument("--data", default="data/synthetic")
    t.add_argument("--models", default="models")
    t.add_argument("--name", default="phase1")
    t.add_argument("--config", default=None, help="YAML overriding TrainConfig fields")
    t.set_defaults(func=_train)

    e = sub.add_parser("evaluate", help="print the stored evaluation report of a model")
    e.add_argument("--models", default="models")
    e.add_argument("--name", default=None, help="model name (default: active)")
    e.set_defaults(func=_evaluate)

    v = sub.add_parser("serve", help="run the API")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--reload", action="store_true")
    v.set_defaults(func=_serve)

    o = sub.add_parser("openapi", help="write the OpenAPI spec")
    o.add_argument("--out", default="web/openapi.json")
    o.set_defaults(func=_openapi)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
