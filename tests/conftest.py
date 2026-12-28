import pytest


@pytest.fixture(autouse=True, scope="session")
def _cap_torch_threads():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
