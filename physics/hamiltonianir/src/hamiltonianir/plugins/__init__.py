"""Plugin chassis: declaration-driven admission (ADR-004).

Public surface:
    parse_declaration(dict) -> PluginDoc | ObservablePluginDoc (ADR-006)
    admit_plugin(decl, system_doc, positions, param_values, ...) -> AdmissionReport
    evaluate_with_plugins(system_doc, positions, plugins, ...) -> PluginEvaluation
"""

from hamiltonianir.plugins.admission import (
    AdmissionReport,
    admit_plugin,
    parse_declaration,
)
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
from hamiltonianir.plugins.schema import (
    OBSERVABLE_SCHEMA_VERSION,
    PLUGIN_SCHEMA_VERSION,
    ObservablePluginDoc,
    PluginDoc,
)

__all__ = [
    "OBSERVABLE_SCHEMA_VERSION",
    "ObservablePluginDoc",
    "PLUGIN_SCHEMA_VERSION",
    "AdmissionReport",
    "PluginDoc",
    "PluginEvaluation",
    "RegistryCheck",
    "admit_plugin",
    "check",
    "evaluate_with_plugins",
    "parse_declaration",
    "register",
    "retire",
]
