"""核對公式：cosines_wfirst 是否等於 cos(A(w_l⊙z), t_r)。只用亂數，不需要資料、GPU 或 configs/paths.yaml。
用法：python validate_weight_order.py

run_wfirst.py 匯入時需要未公開的程式，因此這裡直接從原始碼取出這一個函式。"""
import ast
from pathlib import Path

import torch


def load_function():
    source = (Path(__file__).resolve().parent / "run_wfirst.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "cosines_wfirst")
    space = {"torch": torch, "original_cosines": None}
    exec(compile(ast.Module([node], []), "run_wfirst.py", "exec"), space)
    return space["cosines_wfirst"]


def validate(name, got, wanted):
    gap = float((got - wanted).abs().max())
    assert torch.isfinite(got).all() and gap < 1e-5, f"{name}: 最大差異 {gap}"
    print(f"{name}: 最大差異 {gap:.1e}")


if __name__ == "__main__":
    f, g = load_function(), torch.Generator().manual_seed(0)
    findings, sentences, dims, patches = 6, 30, 256, 200
    owner = torch.arange(sentences) % findings
    z = torch.randn(patches, dims, generator=g)
    text = torch.nn.functional.normalize(torch.randn(sentences, dims, generator=g), dim=-1)
    A, w = torch.eye(dims) + 0.05 * torch.randn(dims, dims, generator=g), torch.exp(0.5 * torch.randn(findings, dims, generator=g))
    direct = torch.stack([torch.nn.functional.cosine_similarity((w[l] * z) @ A.t(), t[None], dim=-1) for l, t in zip(owner, text)], 1)
    validate("等於逐句照定義計算", f(z, text, owner, A, w), direct)
    validate("w = 1 時等於只有投影", f(z, text, owner, A, torch.ones(findings, dims)), torch.nn.functional.normalize(z @ A.t(), dim=-1) @ text.t())
    validate("w 乘上任意正數不變", f(z, text, owner, A, 9 * w), direct)
    print("全部通過")
