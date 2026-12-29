"""Sanma additional win samples, exported action masking and simulation policy."""

import unittest
from unittest.mock import Mock

import numpy as np
from arena import Engine
from evaluate_joint import BASE, HEAD
from win_games import events, meld, tile


class WinTest(unittest.TestCase):
    def test_south_one_and_double_ron_follow_recorded_seats(self):
        hands = " ".join(f'hai{i}="{",".join(map(str, range(36 + 13 * i, 49 + 13 * i)))}"' for i in range(3))
        xml = f"""<mjloggm><INIT seed="4,1,0,2,3,120" oya="0" ten="300,400,350,0" {hands}/>
          <T88/><D88/><AGARI who="1" fromWho="0"/><AGARI who="2" fromWho="0"/></mjloggm>"""
        game = list(events(xml))
        self.assertEqual((game[0]["bakaze"], game[0]["kyoku"], game[0]["oya"]), ("S", 1, 0))
        self.assertEqual(game[0]["scores"], [30000, 40000, 35000])
        self.assertTrue(game[2]["tsumogiri"])
        self.assertEqual(game[1]["pai"], "5sr")
        self.assertEqual([e["actor"] for e in game if e["type"] == "hora"], [1, 2])
        with self.assertRaises(ValueError):
            list(events(xml.replace('oya="0"', 'oya="1"')))

    def test_north_and_red_tile_identity(self):
        self.assertEqual(meld(1, (120 << 8) | 32, None), {"type": "nukidora", "actor": 1, "pai": "N"})
        self.assertEqual(tile(52), "5pr")
        self.assertEqual(tile(53), "5p")
        with self.assertRaises(ValueError):
            tile(4)

    def test_arena_uses_the_candidate_decision_in_both_directions(self):
        engine = Engine(HEAD, "candidate", learned_agari=True)
        obs = np.zeros((780, 34), dtype=np.float32)
        allowed = np.zeros(44, dtype=bool)
        allowed[[41, 43]] = True
        values = np.zeros((1, 44), dtype=np.float32)
        values[0, 43] = 1
        values[0, 0] = 500  # not legal when facing another player's discard
        engine.session = Mock()
        engine.session.run.return_value = [values]
        self.assertEqual(engine.react_batch([obs], [allowed], None)[0], [43])
        allowed[43] = False
        allowed[1] = True
        values[0, 1] = 1
        self.assertEqual(engine.react_batch([obs], [allowed], None)[0], [1])
        values[0, 41] = 2
        self.assertEqual(engine.react_batch([obs], [allowed], None)[0], [41])
        self.assertEqual(engine.offers, {"ron": 1, "tsumo": 2, "declined_ron": 1, "declined_tsumo": 1})

    def test_no_other_scores_change_in_the_packaged_weights(self):
        base = Engine(BASE, "baseline").session
        new = Engine(HEAD, "candidate").session
        rng = np.random.default_rng(6155)
        for can_win in (True, False):
            for _ in range(10):
                obs = rng.random((1, 780, 34), dtype=np.float32)
                mask = rng.random((1, 44)) > 0.5
                mask[0, 41] = can_win
                kwargs = {"obs": obs, "mask": mask}
                old = base.run(None, kwargs)[0]
                scores = new.run(None, kwargs)[0]
                if can_win:
                    old[0, 41] = scores[0, 41]
                np.testing.assert_array_equal(old, scores)
                self.assertTrue(np.isfinite(scores[mask]).all())
