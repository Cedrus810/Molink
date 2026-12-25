"""Plugin chassis: declaration-driven admission (ADR-004).

Public surface:
    parse_declaration(dict) -> PluginDoc | ObservablePluginDoc (ADR-006)
    admit_plugin(decl, system_doc, positions, param_values, ...) -> AdmissionReport
    evaluate_with_plugins(system_doc, positions, plugins, ...) -> PluginEvaluation
"""

from hamiltonianir.plugins.admission import (
    AdmissionReport,
    admit_force_provider,
    admit_plugin,
    parse_declaration,
    tolerance_policy_id,
)
from hamiltonianir.plugins.buffer_contracts import check_buffer_contracts
from hamiltonianir.plugins.evaluation import (
    PluginEvaluation,
    evaluate_with_plugins,
)
from hamiltonianir.plugins.registry import (
    RegistryCheck,
    check,
    register,
    retire,
)
from hamiltonianir.plugins.replacements import check_replacement
from hamiltonianir.plugins.schema import (
    FORCE_PROVIDER_SCHEMA_VERSION,
    ForceProviderDoc,
    OBSERVABLE_SCHEMA_VERSION,
    PLUGIN_SCHEMA_VERSION,
    ObservablePluginDoc,
    PluginDoc,
)

__all__ = [
    "FORCE_PROVIDER_SCHEMA_VERSION",
    "ForceProviderDoc",
    "admit_force_provider",
    "tolerance_policy_id",
    "OBSERVABLE_SCHEMA_VERSION",
    "ObservablePluginDoc",
    "PLUGIN_SCHEMA_VERSION",
    "AdmissionReport",
    "PluginDoc",
    "PluginEvaluation",
    "RegistryCheck",
    "admit_plugin",
    "check",
    "check_buffer_contracts",
    "check_replacement",
    "evaluate_with_plugins",
    "parse_declaration",
    "register",
    "retire",
]
