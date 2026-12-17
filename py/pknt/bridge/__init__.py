"""Platonic semantic coordinate bridges (PCA, orthogonal Procrustes, R2/R3 calibration)."""

from pknt.bridge.procrustes import (
    PlatonicBridge,
    R2OrthonormalityReport,
    R3CalibrationReport,
    fit_platonic_bridge,
    prepare_active_dark_memory_probe,
    project_bridge_fixed,
    run_r3_interventional_swap_calibration,
    verify_r2_orthonormality,
)

__all__ = [
    "PlatonicBridge",
    "R2OrthonormalityReport",
    "R3CalibrationReport",
    "fit_platonic_bridge",
    "prepare_active_dark_memory_probe",
    "project_bridge_fixed",
    "run_r3_interventional_swap_calibration",
    "verify_r2_orthonormality",
]
