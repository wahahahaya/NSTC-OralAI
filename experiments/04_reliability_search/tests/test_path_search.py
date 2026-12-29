"""把邊可靠度放進束搜尋：以選擇機率全部相同的假代理檢查排序與錯誤引用的判定。"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from core.algorithms.rollout import beam_search
from core.datasets.icews import add_inverse
from core.env_gpu import GpuEnv
from engines.evaluator import TrueAnswers, evaluate, summary

CARIES, FILLING, LESION, NORMAL, OTHER = range(5)
CFG = dict(path_length=3, max_action_num=20, beam_size=50)
# 每列是一條邊：起始狀態、關係、後續狀態、日期
EDGES = np.array([
    [CARIES, 0, FILLING, 10],       # 0：充填
    [FILLING, 1, LESION, 20],       # 1：路徑 a 的第二條邊
    [CARIES, 0, OTHER, 11],         # 2
    [OTHER, 1, NORMAL, 21],         # 3：路徑 b 的第二條邊
])


class Reasoner:
    hx = cx = None

    def reset_hiddenx(self):
        self.hx = self.cx = None

    def set_hiddenx(self, hx, cx):
        self.hx, self.cx = hx, cx


class EqualAgent:
    """每個可走的動作機率都相同，排序因此只由可靠度決定。"""

    def __init__(self, pad):
        self.pad, self.reasoner = pad, Reasoner()

    def eval(self):
        return self

    def __call__(self, src, rel, time, here, now, actions, past_e, past_r):
        n = len(actions)
        self.reasoner.hx = self.reasoner.cx = torch.zeros(n, 1)
        valid = actions[:, :, 0] != self.pad
        log_prob = torch.where(valid, -torch.log(valid.sum(1, keepdim=True).float()), torch.tensor(-1e9))
        return None, None, log_prob, None, None


def search(rho=None, strength=0.0):
    env = GpuEnv(EDGES, 5, 2, "cpu")
    agent = EqualAgent(env.rPAD)
    src, rel, time = torch.tensor([CARIES]), torch.tensor([0]), torch.tensor([30])
    log_rho = None if rho is None else torch.tensor(rho).log()
    return beam_search(agent, env, CFG, src, rel, time, log_rho=log_rho, strength=strength)


def score_of(result, edges):
    entities, score, used = result
    for k in range(score.shape[1]):
        if [int(f) for f in used[0, k] if f >= 0] == edges:
            return float(score[0, k])
    raise AssertionError(f"沒有找到路徑 {edges}")


def test_weight_zero_or_all_ones_changes_nothing():
    plain = search()
    for other in (search([0.95, 0.90, 0.95, 0.30], 0.0), search([1.0] * 4, 8.0)):
        assert torch.allclose(plain[1], other[1]) and torch.equal(plain[2], other[2])


def test_path_a_ranks_before_path_b_when_probabilities_are_equal():
    """計畫書圖 13：0.95 × 0.90 對 0.95 × 0.30。"""
    plain = search()
    assert score_of(plain, [0, 1]) == pytest.approx(score_of(plain, [2, 3]))
    scored = search([0.95, 0.90, 0.95, 0.30], 1.0)
    assert score_of(scored, [0, 1]) > score_of(scored, [2, 3])


def test_score_adds_weight_times_log_of_the_product():
    """計畫書的 Score = Σ log π + β log ρ_path，ρ_path 為各邊可靠度的乘積。"""
    rho, beta = [0.95, 0.90, 0.95, 0.30], 2.0
    plain, scored = search(), search(rho, beta)
    for path in ([0, 1], [2, 3]):
        product = np.prod([rho[e] for e in path])
        assert score_of(scored, path) - score_of(plain, path) == pytest.approx(beta * np.log(product), abs=1e-5)


def test_edges_on_or_after_the_query_day_are_never_used():
    """查詢日為 30：同一天或之後的邊屬於未來，不可引用。"""
    future = np.vstack([EDGES, [CARIES, 0, NORMAL, 30], [FILLING, 1, NORMAL, 31]])
    env = GpuEnv(future, 5, 2, "cpu")
    _, score, used = beam_search(EqualAgent(env.rPAD), env, CFG, torch.tensor([CARIES]), torch.tensor([0]), torch.tensor([30]))
    cited = {int(f) for k in range(score.shape[1]) if score[0, k] > -1e8 for f in used[0, k] if f >= 0}
    assert cited == {0, 1, 2, 3}


def test_edges_are_followed_in_time_order():
    late = EDGES.copy()
    late[1, 3] = 5                                                      # 早於充填，不能接在後面
    env = GpuEnv(late, 5, 2, "cpu")
    _, score, used = beam_search(EqualAgent(env.rPAD), env, CFG, torch.tensor([CARIES]), torch.tensor([0]), torch.tensor([30]))
    paths = [[int(f) for f in used[0, k] if f >= 0] for k in range(score.shape[1]) if score[0, k] > -1e8]
    assert [0, 1] not in paths and [2, 3] in paths


def run_evaluate(damaged, **options):
    env = GpuEnv(EDGES, 5, 2, "cpu")
    question = np.array([[CARIES, 0, LESION, 30]])
    truth = TrueAnswers(add_inverse(question, 2), 5, 2, "cpu")
    return evaluate(EqualAgent(env.rPAD), env, CFG, torch.tensor(question), truth, torch.tensor(damaged), **options)


def test_wrong_citation_is_one_damaged_edge_on_the_first_path():
    rho = torch.tensor([0.95, 0.90, 0.02, 0.02]).log()                  # 使首條路徑為 0 -> 1
    options = dict(log_rho=rho, strength=8.0)
    first = beam_search(EqualAgent(5), GpuEnv(EDGES, 5, 2, "cpu"), CFG, torch.tensor([CARIES]), torch.tensor([0]), torch.tensor([30]), **options)[2][0, 0]
    on_path = [int(f) for f in first if f >= 0]
    off_path = [e for e in range(4) if e not in on_path]
    flag = lambda e: [i == e for i in range(4)]
    for e in on_path:
        assert run_evaluate(flag(e), **options)["bad"].tolist() == [True]
    for e in off_path:
        assert run_evaluate(flag(e), **options)["bad"].tolist() == [False]


def test_other_correct_answers_do_not_lower_the_rank():
    env = GpuEnv(EDGES, 5, 2, "cpu")
    question = np.array([[CARIES, 0, LESION, 30]])
    options = dict(log_rho=torch.tensor([0.9, 0.5, 0.95, 0.95]).log(), strength=8.0)
    rank = lambda answers: int(evaluate(EqualAgent(env.rPAD), env, CFG, torch.tensor(question), TrueAnswers(add_inverse(np.array(answers), 2), 5, 2, "cpu"),
                                        torch.zeros(4, dtype=torch.bool), **options)["rank"][0])
    alone = rank([[CARIES, 0, LESION, 30]])
    both = rank([[CARIES, 0, LESION, 30], [CARIES, 0, NORMAL, 30]])    # NORMAL 分數較高，但同樣正確
    assert both == alone - 1


def test_summary_values_are_finite_and_in_range():
    out = summary(run_evaluate([False] * 4))
    assert all(np.isfinite(v) and 0 <= v <= 1 for v in out.values())
