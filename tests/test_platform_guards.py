"""Backend selection contracts, without GPU operations or process groups."""
from unittest.mock import patch

import pytest

from synart_mech.runtime import resolve_distributed_backend


@pytest.mark.parametrize("device,backend", [("cpu", "gloo"), ("cuda", "nccl")])
def test_linux_defaults(device, backend):
    with patch("synart_mech.runtime.platform.system", return_value="Linux"), \
            patch("torch.distributed.is_available", return_value=True), \
            patch(f"torch.distributed.is_{backend}_available", return_value=True):
        assert resolve_distributed_backend(device) == backend


def test_native_windows_cuda_ddp_fails_clearly():
    with patch("synart_mech.runtime.platform.system", return_value="Windows"), \
            pytest.raises(RuntimeError, match="Native Windows CUDA multi-GPU"):
        resolve_distributed_backend("cuda")


def test_windows_cpu_can_use_gloo():
    with patch("synart_mech.runtime.platform.system", return_value="Windows"), \
            patch("torch.distributed.is_available", return_value=True), \
            patch("torch.distributed.is_gloo_available", return_value=True):
        assert resolve_distributed_backend("cpu") == "gloo"


def test_unavailable_backend_fails_before_group_creation():
    with patch("synart_mech.runtime.platform.system", return_value="Linux"), \
            patch("torch.distributed.is_available", return_value=True), \
            patch("torch.distributed.is_nccl_available", return_value=False), \
            pytest.raises(RuntimeError, match="requested nccl backend"):
        resolve_distributed_backend("cuda")


def test_missing_distributed_fails_clearly():
    with patch("torch.distributed.is_available", return_value=False), \
            pytest.raises(RuntimeError, match="does not provide torch.distributed"):
        resolve_distributed_backend("cpu")
