"""Torch-free Pydantic v2 Oracle Transcript Contract (OTC v0.1).

Strictly isolates untrusted SAELens exploration from `param-decomp` VPD runs and ZK circuits.
"""

from __future__ import annotations

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Hex32 = Annotated[str, Field(pattern=r"^0x[0-9a-f]{64}$")]
UnitFP = Annotated[int, Field(ge=0, le=10000)]  # Scaled by 10_000


class StagedShardPin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_ref: str = Field(pattern=r"^[a-z0-9_\-]+_rowshuf0$")
    parquet_merkle_root: Hex32
    row_shuffle_json_hash: Hex32
    tokenizer_rev_hash: Hex32
    row_width: Annotated[int, Field(ge=16, le=131072)]
    has_doc_ids: bool
    eos_token_id: int
    bos_policy: Literal["none", "prepend_explicit"]
    num_rows: Annotated[int, Field(ge=1)]


class OracleRefutationRound(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    round_index: Annotated[int, Field(ge=0)]
    sae_release_tag: str = Field(min_length=1)  # Off-circuit provenance only; never enters ZK
    target_hook_name: str = Field(min_length=1)
    target_latent_ids: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    mined_shard: StagedShardPin
    delta_latent_spike_rate_fp: UnitFP
    complement_latent_spike_rate_fp: UnitFP
    carried_pgd_source_hash: Hex32 | None = None


class OracleTranscriptContract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["otc/0.1"] = "otc/0.1"
    target_model_commit: Hex32
    concept_registry_id: str = Field(min_length=1)
    target_attention_impl: Literal["flash", "xla"]
    ci_attention_impl: Literal["flash", "xla"]
    ci_attention_mask: Literal["bidirectional", "causal"]
    base_corpus_shard: StagedShardPin
    converged_focus_shard: StagedShardPin
    calibration_probe_shard: StagedShardPin
    max_delta_frobenius_ratio_fp: UnitFP
    max_delta_logit_shift_fp: Annotated[int, Field(ge=0)]
    max_delta_activation_ratio_fp: UnitFP
    pgd_audit_ladder_steps: tuple[int, ...] = (20, 40, 80, 160)
    rounds: list[OracleRefutationRound] = Field(min_length=1)

    @model_validator(mode="after")
    def verify_monotonic_rounds(self) -> OracleTranscriptContract:
        expected = list(range(len(self.rounds)))
        actual = [r.round_index for r in self.rounds]
        if actual != expected:
            raise ValueError(f"Non-contiguous CEGAR rounds: {actual}")
        return self
