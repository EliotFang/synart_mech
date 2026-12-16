"""Connect prepared inputs or source SMILES to the existing neural predictor.

No neural weights, features, or atom correspondences are invented here. Physics
imports and calculations occur only when the caller requests SMILES preparation
or the built-in new-state backend. Existing NPZ prediction stays available.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys


def builtin_physics_spec(cache_dir, config_path=None):
    """Return subprocess argv and cache identity for the bundled CPU backend.

    Queries xTB identity but does not calculate a molecule. Cache identity binds
    feature settings, software, and bridge implementation. All paths are derived
    at runtime; the worker does not depend on the current working directory.
    """
    from .preprocessing import read_preprocess_config, _output_lock, _json_atomic
    from .legacy_physics_backend import load_backend

    resolved = read_preprocess_config(config_path, workers=1)
    features, _chemistry, root = load_backend(resolved["backend_root"])
    values = dict(resolved["features"])
    if values.get("failure_policy") != "error":
        raise ValueError("Built-in search requires failure_policy='error'; masked quantum failures cannot guide new states")
    executable, software = features._software_identity(features.FeatureConfig(**values))
    if executable is None:
        raise ValueError("Built-in physics requires an available xTB executable")
    values["xtb_executable"] = str(executable)
    identity = {
        "version": "synart_mech_integrated_physics_v1",
        "method": "GFN2-xTB single point; native ESP; compact MO",
        "conformer_policy": "ETKDGv3 per component; no geometry optimization",
        "features": values,
        "software": software,
        "backend_source_sha256": resolved["backend_source_sha256"],
        "bridge_sha256": hashlib.sha256(Path(__file__).with_name("legacy_physics_backend.py").read_bytes()).hexdigest(),
    }
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, allow_nan=False)
    directory = Path(cache_dir).expanduser().resolve()
    configuration_dir = directory / "settings"
    configuration_dir.mkdir(parents=True, exist_ok=True)
    filename = hashlib.sha256(encoded.encode("utf-8")).hexdigest() + ".json"
    settings_path = configuration_dir / filename
    # The OS releases this lock on process death. Atomic replacement prevents
    # another prediction process from reading a half-written settings file.
    with _output_lock(configuration_dir / ".settings.lock"):
        if settings_path.exists():
            if json.loads(settings_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("Physics cache settings are inconsistent; preserve the file and inspect the cache")
        else:
            _json_atomic(settings_path, identity)
    command = [sys.executable, str(Path(__file__).with_name("physics_worker.py").resolve()),
               "--backend-root", str(root), "--state", "{input}", "--output", "{output}",
               "--config", str(settings_path), "--cache-dir", str(directory / "raw")]
    return command, identity


def predict_input(checkpoint, *, source=None, source_smiles=None,
                  preprocess_config=None, source_cache_dir=".cache/source",
                  builtin_physics=False, feature_command=None, physics_settings=None,
                  cache_dir=".cache/physics", temperature_kelvin=None, device="cpu",
                  **search_options):
    """Prepare a source if requested, then load weights and generate candidates.

    Exactly one of source NPZ and source SMILES is required. Reaction products
    are not accepted as an inference input. Physics preparation precedes model
    loading so an idle CUDA model does not occupy memory during the initial xTB
    calculation. The neural architecture and checkpoint loading are unchanged.
    """
    if (source is None) == (source_smiles is None):
        raise ValueError("Provide exactly one of source or source_smiles")
    if temperature_kelvin is not None:
        if isinstance(temperature_kelvin, bool) or not math.isfinite(temperature_kelvin) or temperature_kelvin <= 0:
            raise ValueError("temperature_kelvin must be a positive finite Kelvin value")
    if builtin_physics and (feature_command is not None or physics_settings is not None):
        raise ValueError("Choose built-in physics or an external command/settings pair, not both")
    if (feature_command is None) != (physics_settings is None):
        raise ValueError("An external physics backend requires both command and settings")
    if feature_command is not None and (not isinstance(feature_command, list) or not feature_command
                                        or not all(isinstance(part, str) and part for part in feature_command)):
        raise ValueError("feature_command must be a nonempty JSON argv list")
    if physics_settings is not None and not isinstance(physics_settings, dict):
        raise ValueError("physics_settings must be a JSON object")
    prepared = source_smiles is not None
    if prepared:
        from .preprocessing import prepare_source
        source = prepare_source(source_smiles, source_cache_dir, config_path=preprocess_config)
    elif preprocess_config is not None and not builtin_physics:
        raise ValueError("preprocess_config is only used with source_smiles or builtin_physics")
    if builtin_physics:
        feature_command, physics_settings = builtin_physics_spec(cache_dir, preprocess_config)

    from .data import load_state
    # Load and validate the prepared input before allocating a model on CUDA.
    record = {"source": load_state(source), "condition": {
        "temperature_kelvin": temperature_kelvin or 0,
        "temperature_mask": temperature_kelvin is not None}}
    from .learning import load_model
    from .inference import predict
    model, saved = load_model(checkpoint, device)
    supervision = saved.get("supervision", {})

    def saw_both(name):
        counts = supervision.get(name, {})
        return all(counts.get(str(label), 0) > 0 for label in (0, 1))

    result = predict(model, record, cache_dir=cache_dir, feature_command=feature_command,
                     physics_settings=physics_settings,
                     enable_stop=saw_both("stop_labels_seen"),
                     enable_feasibility=saw_both("feasibility_labels_seen"), **search_options)
    if prepared:
        result["input_preparation"] = {
            "source_npz": str(Path(source).resolve()),
            "input_kind": "source_smiles", "target_used": False,
            "atom_mapping": "source-local identities, not inferred reaction correspondence"}
    return result
