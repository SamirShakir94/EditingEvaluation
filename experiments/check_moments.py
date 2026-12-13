"""Check accelerated solves against both original formulas on small inputs."""
from run import ROOT
import torch
from fastedit.util.fixed_moments import adjusted_keys
from fastedit.methods.memit import MEMITHyperParams
from fastedit.methods.pmet import PMETHyperParams

for name, cls in (("MEMIT", MEMITHyperParams), ("PMET", PMETHyperParams)):
    hp = cls.from_hparams(str(ROOT / f"hparams/{name}/mistral-7b.yaml"))
    assert hp.layers == list(range(4, 9))
    print(name, hp.mom2_update_weight)
torch.manual_seed(592)
a = torch.randn(128, 256, dtype=torch.double)
cov = (a @ a.T).float()
for n in (1, 3, 1):
    k = torch.randn(128, n, dtype=torch.double)
    r = torch.randn(80, n, dtype=torch.double)
    lhs = 15000 * cov.double() + k @ k.T
    got = adjusted_keys(4, cov, 15000, k)
    torch.testing.assert_close(got, torch.linalg.solve(lhs, k), atol=1e-15, rtol=1e-10)
    torch.testing.assert_close(r @ got.T, r @ k.T @ torch.inverse(lhs), atol=1e-15, rtol=1e-10)
print("PASS")
