"""Modular deployment phases and components."""
from kaggle.deploy_notebook.modules.environment import (
    check_gpu_topology,
    stage_runtime_and_libraries,
)
from kaggle.deploy_notebook.modules.gpu_allocator import (
    check_resource_admission,
    estimate_kv_cache_mib,
)
from kaggle.deploy_notebook.modules.metadata import generate_kernel_metadata
from kaggle.deploy_notebook.modules.model_resolver import (
    find_model_weights,
    resolve_vision_projector,
)
from kaggle.deploy_notebook.modules.server_runner import (
    build_native_server_command,
    verify_server_readiness,
)

__all__ = [
    "check_gpu_topology",
    "stage_runtime_and_libraries",
    "find_model_weights",
    "resolve_vision_projector",
    "estimate_kv_cache_mib",
    "check_resource_admission",
    "build_native_server_command",
    "verify_server_readiness",
    "generate_kernel_metadata",
]
