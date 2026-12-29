"""Export one conditional ONNX graph for the sanma policy's batch-one mobile interface."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import onnx
import torch
from arena import Engine
from evaluate_selfplay import digest
from onnx import helper as oh
from strike import START
from torch import nn
from train import C, Export
from train_pressure import gate as pressure_gate
from watch_net import WatchNet


class Capture(nn.Module):
    """Expose the score vectors at which an inactive correction is an identity."""

    uses_kan_flag = True
    stable_live_sum = True

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.watch_only = isinstance(policy, WatchNet)
        watch = policy if self.watch_only else policy.base
        assert isinstance(watch, WatchNet)
        south = watch.base
        pressure = south.base.base
        self.stages = (pressure.base, pressure, south, watch)
        self.values = {}
        self.hooks = [module.register_forward_hook(self.remember) for module in self.stages]

    def remember(self, module, args, value):
        # Dama also scores the hypothetical post-declaration discard. Only
        # the first call to the unadjusted policy is the actual situation.
        self.values.setdefault(module, value)

    def forward(self, x, mask, kan):
        self.values.clear()
        scores = self.policy(x, mask, kan)
        values = [self.values[module] for module in self.stages]
        if not self.watch_only:
            values.append(scores)

        def row(i):
            return x[:, C(i), :1]

        # These are necessary conditions. The original, more restrictive
        # predicates in each branch remain in the graph unchanged.
        p = pressure_gate(x, mask, kan)
        near = (
            (row(630) + row(631) > 0) & (kan == 0) & (row(637) + row(646) == 0) & ~mask[:, 38:].any(1, True)
        )
        south = x[:, C(23), 28:29]
        s = near & ((south > 0) | mask[:, 37:38])
        w = near & ~mask[:, 37:38] & (south * row(13) == 0)
        w = w & ((x[:, C(571)] + x[:, C(591)]).amax(1, True) == 0)
        w = w & (mask[:, :37].float().sum(1, True) > 1)
        guards = [p, s, w]
        if getattr(self.policy, "yakuhai", False):
            guards.append(mask[:, 39:40] & mask[:, 43:44] & (kan == 0))
        elif not self.watch_only:
            guards.append(w & (row(631) > 0) & (row(629) == 0) & (row(520) * 255 >= 64))
        return (*values, *(g.reshape(()) for g in guards))


def conditional(m):
    # Find the work needed for each successive score vector. Shared
    # dependencies stay in the parent scope, so a later branch never reads
    # the private output of a skipped branch.
    g = m.graph
    n = (len(g.output) + 1) // 2
    scores = list(g.output[:n])
    guards = list(g.output[n:])
    byname = {name: i for i, node in enumerate(g.node) for name in node.output}

    def cone(roots, available):
        indices = set()
        todo = list(roots)
        while todo:
            name = todo.pop()
            if name not in byname or name in available:
                continue
            i = byname[name]
            if i not in indices:
                indices.add(i)
                todo.extend(g.node[i].input)
        return indices

    def nodes(ix):
        return [g.node[i] for i in sorted(ix)]

    outer = []
    have = set()

    def include(ix):
        outer.extend(nodes(ix))
        for node in nodes(ix):
            have.update(node.output)

    include(cone([g.name for g in guards] + [scores[0].name], have))
    for index, guard in enumerate(guards, 1):
        cur = scores[index]
        before = scores[index - 1]
        assert cur.name not in have
        needed = cone([cur.name], have)
        later = cone([v.name for v in scores[index + 1 :]], have | {cur.name})
        include(needed & later)
        body = nodes(needed - later)
        assert body[-1].output[0] == cur.name
        label = "refine_" + str(index)
        yes = label + "_active"
        no = label + "_bypass"
        body[-1].output[0] = yes

        def graph(expr, name):
            return oh.make_graph(
                expr, name, [], [oh.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 44])]
            )

        branch = oh.make_node(
            "If",
            [guard.name],
            [cur.name],
            name=label,
            then_branch=graph(body, yes),
            else_branch=graph([oh.make_node("Identity", [before.name], [no])], no),
        )
        outer.append(branch)
        have.add(cur.name)
    del g.node[:]
    g.node.extend(outer)
    del g.output[:]
    g.output.append(scores[-1])
    onnx.checker.check_model(m, full_check=True)
    return m


def export(policy, path):
    module = Capture(policy.eval())
    depth = 4 if module.watch_only else 5
    outputs = (
        [f"before_{i}" for i in range(depth - 1)] + ["scores"] + [f"guard_{i}" for i in range(depth - 1)]
    )
    data = BytesIO()
    try:
        torch.onnx.export(
            Export(module),
            (torch.zeros(1, 780, 34), torch.ones(1, 44, dtype=torch.bool)),
            data,
            input_names=["obs", "mask"],
            output_names=outputs,
            opset_version=17,
            dynamo=False,
        )
    finally:
        for hook in module.hooks:
            hook.remove()
    m = conditional(onnx.load_from_string(data.getvalue()))
    onnx.save_model(m, path)


def verify(dense, mobile):
    first, second = [Engine(p, "candidate", True).session for p in (dense, mobile)]
    assert len(second.get_outputs()) == 1 and second.get_outputs()[0].name == "scores"
    rng = np.random.default_rng(65499)
    for i in range(64):
        obs = rng.random((1, 780, 34), dtype=np.float32)
        # Also cover combinations that rarely occur in randomly sampled masks.
        obs[0, [13, 23, 571, 591, 625, 626, 629, 630, 631, 637, 638, 646]] = 0
        obs[0, 630 + i % 2] = 1
        obs[0, 520] = 0.67
        if i & 2:
            obs[0, 625] = 1
        if i & 4:
            obs[0, 23, 28] = 1
        if i & 8:
            obs[0, 626] = 1
        if i % 13 == 0:
            obs[0, 638] = 1
        mask = rng.random((1, 44)) > 0.5
        mask[0, 37:] = False
        if i & 16:
            mask[0, 37] = True
        if i & 32:
            mask[0, 38 + i % 6] = True
        feeds = {"obs": obs, "mask": mask}
        a, b = (session.run(None, feeds)[0] for session in (first, second))
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)
        assert a.shape == b.shape == (1, 44) and a.argmax() == b.argmax()


def export_parent(root):
    from shape_net import init

    net = init(root / "pool").base
    dest = root / "run" / (START + ".onnx")
    dest.parent.mkdir(exist_ok=True)
    export(net, dest)
    dense = root / "pool" / dest.name
    verify(dense, dest)
    proof = {"dense": digest(dense), "mobile": digest(dest)}
    dest.with_suffix(".json").write_text(json.dumps(proof, indent=2) + "\n")
    print(proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    export_parent(p.parse_args().root.resolve())
