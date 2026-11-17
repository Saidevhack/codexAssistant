"""
Deploy Notebook Package.

Clean top-level entry points:
- deployer.py: Main deployment wizard, bundler & Kaggle push CLI
- modules/: Modular phases (environment, model_resolver, gpu_allocator, server_runner, auth_gateway)
"""
from kaggle.deploy_notebook.deployer import (
    bundle_worker_script,
    push_worker_to_kaggle,
    run_deployment_wizard,
)
from kaggle.deploy_notebook.modules import (
    check_gpu_topology,
    stage_runtime_and_libraries,
    find_model_weights,
    resolve_vision_projector,
    estimate_kv_cache_mib,
    check_resource_admission,
    build_native_server_command,
    verify_server_readiness,
    generate_kernel_metadata,
)

__all__ = [
    "bundle_worker_script",
    "push_worker_to_kaggle",
    "run_deployment_wizard",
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
