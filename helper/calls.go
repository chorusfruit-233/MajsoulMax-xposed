package main

import (
	"slices"
	"strings"

	"github.com/EndlessCheng/mahjong-helper/util/model"
)

// Simulate only exact pairs offered by the game. The claimed tile was
// already exposed. Copy all mutable slices used by the simulation.
func (r *round) tryCall(choice string) (round, string) {
	left, right, ok := strings.Cut(choice, "|")
	if !ok || len(r.p.Melds) >= 4 {
		return round{}, ""
	}
	a, ra := tile(left)
	b, rb := tile(right)
	called, red := tile(r.offered)
	if min(a, b, called) < 0 {
		return round{}, ""
	}
	m := model.Meld{Tiles: []int{a, b, called}, SelfTiles: []int{a, b}, CalledTile: called, ContainRedFive: ra || rb || red, RedFiveFromOthers: red}
	slices.Sort(m.Tiles)
	chi := a != b
	if !validMeld(m.Tiles, chi) || (chi && (r.players != 4 || r.me != (r.offeredBy+1)%4)) {
		return round{}, ""
	}
	sim := *r
	sim.nextSeat = (r.me + 1) % r.players
	p := *r.p
	sim.p = &p
	p.HandTiles34 = slices.Clone(p.HandTiles34)
	p.NumRedFives = slices.Clone(p.NumRedFives)
	p.DiscardTiles = slices.Clone(p.DiscardTiles)
	if !sim.remove(a, ra, false) || !sim.remove(b, rb, false) {
		return round{}, ""
	}
	if red {
		p.NumRedFives[called/9]++
	}
	sim.forbidden = [34]bool{}
	sim.forbidden[called] = true
	name := "碰 " + tileName(called, red)
	m.MeldType = model.MeldTypePon
	if chi {
		m.MeldType = model.MeldTypeChi
		name = "用" + tileName(a, ra) + tileName(b, rb) + "吃"
		// Kuikae also excludes swapping opposite ends of a sequence.
		if called == m.Tiles[0] && called%9 < 6 {
			sim.forbidden[called+3] = true
		}
		if called == m.Tiles[2] && called%9 >= 3 {
			sim.forbidden[called-3] = true
		}
	}
	p.Melds = append(slices.Clip(p.Melds), m)
	return sim, name
}

func (r *round) callHint(current int, d danger) string {
	if current == 0 {
		return "已听牌 · 留意鸣牌后役种"
	}
	var best candidate
	var name string
	valid := false
	seen := make(map[string]bool)
	for _, choice := range r.calls {
		if seen[choice] {
			continue
		}
		seen[choice] = true
		sim, label := r.tryCall(choice)
		if label == "" {
			continue
		}
		valid = true
		risk := d
		options := sim.candidates(&risk, new([14]candidate))
		if len(options) == 0 || risk.fold {
			continue
		}
		c := options[0]
		if c.shanten >= current || !c.viable() || c.furiten {
			continue
		}
		if name == "" || c.shanten < best.shanten || c.shanten == best.shanten && c.score > best.score {
			best, name = c, label
		}
	}
	if name != "" {
		return name + " → 打 " + tileName(best.discard, best.red) + " · " + shantenName(best.shanten)
	}
	if valid {
		return "建议跳过 · 留意役种与进张"
	}
	return ""
}
